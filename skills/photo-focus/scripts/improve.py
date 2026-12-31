"""Improve photos. A person whom the camera missed gets the focus back. Behind a sharp one, the background softens."""

import argparse
import contextlib
import os
import sys
import threading
from pathlib import Path


@contextlib.contextmanager
def quiet():
    """Hide what the libraries for the GPU say about this device when they start."""
    sys.stderr.flush()
    shown, nowhere = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 2)
    try:
        yield
    finally:
        sys.stderr.flush()
        os.dup2(shown, 2)
        os.close(shown)
        os.close(nowhere)


with quiet():
    import device
    import focus
    import models
    import refocus
    import restore
    from defocus import USRNet
    from optics import Review
    from subject import face_core


ANDROID = "ANDROID_ROOT" in os.environ or Path("/system/build.prop").exists()
METHODS = {refocus: (models.REFOCUS, USRNet), focus: (models.FOCUS, restore.Restormer)}


def vulkan():
    """Whether Vulkan has to provide the GPU: PyTorch finds none, but the optional package and a driver do."""
    if device.best() != "cpu":
        return False
    try:
        import vulkan_restore
        vulkan_restore.backend(USRNet)
    except (ImportError, OSError, RuntimeError, ValueError):
        return False
    return True


@contextlib.contextmanager
def alive():
    """Show every minute that a long edit is still running."""
    done = threading.Event()

    def count():
        minutes = 1
        while not done.wait(60):
            print(f"Still working ({minutes} min)", flush=True)
            minutes += 1

    thread = threading.Thread(target=count, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def missed(path, args):
    """Whether the largest face is blurred: little fine detail compared with the coarse detail."""
    rgb = focus.read_photo(path)
    try:
        box = refocus.find_face(rgb, args)
    except Review:
        return False
    coarse, fine = restore.face_bands(rgb, face_core(box, rgb.shape))
    return coarse < 1 or fine < 0.2 * coarse


def main():
    parser = argparse.ArgumentParser(prog="photo-focus", description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+", metavar="photo", help="The original, which stays unchanged")
    args = parser.parse_args()
    args.models, args.low_memory, args.review_dir, args.mask, args.box = models.DEFAULT, ANDROID, None, None, None
    with quiet():
        args.vulkan = vulkan()
    loaders = {method: focus.setup(parser, args, *needs) for method, needs in METHODS.items()}

    def run(method, path):
        args.restorer = loaders[method]
        options = {"ending": "_v2"} if method is refocus else {}
        try:
            return method.render(path, args, **options)
        except RuntimeError as exc:
            if not args.vulkan:
                raise
            print(f"The GPU failed, so the CPU takes over: {exc}", flush=True)
            args.vulkan = False
            loaders.update((other, device.Loader(network)) for other, (_, network) in METHODS.items())
            return run(method, path)

    def improve(path):
        causes = []
        blurred = missed(path, args)
        if not os.access(path.parent, os.W_OK):  # Better now than after minutes of work.
            raise PermissionError(f"The new photo cannot be saved in {path.parent}.")
        for method in (refocus, focus) if blurred else (focus,):
            print(f"{path.name}: " + ("Bringing the person back into focus" if method is refocus else
                                      "Softening the background") + ". This can take several minutes.", flush=True)
            try:
                saved, _, check = run(method, path)
                return saved, "", check
            except Review as exc:
                causes.append(exc.cause)
        raise Review(" ".join(causes))

    try:
        with alive():
            return focus.each(args.photos, improve)
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())
