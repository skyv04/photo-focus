"""Explicit, photo-independent setup. The renderers only call verify()."""

import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path


DEFAULT = Path.home() / ".cache" / "photo-focus" / "v1"
MODELS = {
    "subject.onnx": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
        "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        224005088,
        "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
    ),
    "depth.onnx": (
        "https://huggingface.co/onnx-community/depth-anything-v2-small/"
        "resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx",
        99060839,
        "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
    ),
    "faces.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "26cc381e4d2594bb9f47a26eb8fd96c94a13660d/"
        "models/face_detection_yunet/face_detection_yunet_2026may.onnx",
        229738,
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    ),
    "defocus.pth": (
        "https://github.com/swz30/Restormer/releases/download/v1.0/"
        "single_image_defocus_deblurring.pth",
        104700429,
        "7dce451f33f8f5e0faf7c4e3996e5dcc1bd425ecd1ada99b0f9750e490fd4c9e",
    ),
    "usrnet.pth": (
        "https://github.com/cszn/KAIR/releases/download/v1.0/usrnet.pth",
        68073829,
        "2b8c32777fc56bde7fe81f47e60b83c109606c8559aaaafecf306a2108a2082b",
    ),
}
FOCUS = ("subject.onnx", "depth.onnx", "faces.onnx", "defocus.pth")
REFOCUS = ("depth.onnx", "faces.onnx", "usrnet.pth")


def check_file(path, name):
    _, size, digest = MODELS[name]
    if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing or invalid {name}. Check the model directory and setup.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}; not loading it.")


def verify(directory, names=tuple(MODELS)):
    for name in names:
        check_file(directory / name, name)


class HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ValueError("Refusing an insecure redirect.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    client = urllib.request.build_opener(HTTPSRedirect)
    for name, (url, size, _) in MODELS.items():
        target = directory / name
        if target.exists() or target.is_symlink():
            check_file(target, name)
            continue
        print(f"Downloading {name}...", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            partial = Path(tmp) / name
            with client.open(url, timeout=90) as response, partial.open("xb") as out:
                while chunk := response.read(1024 * 1024):
                    if out.tell() + len(chunk) > size:
                        raise ValueError(f"Unexpected download size for {name}.")
                    out.write(chunk)
            check_file(partial, name)
            os.replace(partial, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEFAULT)
    parser.add_argument("--fetch", action="store_true", help="Download missing models")
    args = parser.parse_args()
    try:
        if args.fetch:
            fetch(args.models)
        verify(args.models)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Setup failed: {exc}\n")
    print("All local models verified.")
