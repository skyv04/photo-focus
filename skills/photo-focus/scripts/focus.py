"""Photo Focus: edit a full-resolution photo locally without replacing any file."""

import argparse
import io
import os
import struct
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort
import PIL
import pillow_heif
import torch
from PIL import ExifTags, Image, ImageCms, ImageOps

import device
import models
import optics
import restore
import subject
from optics import Review, blur, gray


SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
# LittleCMS inserts the current time, which would change otherwise identical files.
_profile = SRGB.tobytes()
PROFILE = _profile[:24] + struct.pack(">6H", 2000, 1, 1, 0, 0, 0) + _profile[36:]
# EXIF data that an edit keeps. Location, serial numbers, owner, thumbnail and maker notes stay out.
CAMERA = "ImageDescription Make Model XResolution YResolution ResolutionUnit DateTime Artist Copyright".split()
EXPOSURE = """ExposureTime FNumber ExposureProgram ISOSpeedRatings SensitivityType RecommendedExposureIndex ExifVersion
    DateTimeOriginal DateTimeDigitized OffsetTime OffsetTimeOriginal OffsetTimeDigitized SubsecTime SubsecTimeOriginal
    SubsecTimeDigitized ShutterSpeedValue ApertureValue BrightnessValue ExposureBiasValue MaxApertureValue
    SubjectDistance MeteringMode LightSource Flash FocalLength ExposureMode WhiteBalance DigitalZoomRatio
    FocalLengthIn35mmFilm SceneCaptureType LensSpecification LensMake LensModel""".split()


def check_runtime():
    installed = {
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "opencv-python-headless": cv.__version__,
        "Pillow": PIL.__version__,
        "pillow-heif": pillow_heif.__version__,
        "torch": torch.__version__.split("+")[0],
    }
    requirements = Path(__file__).resolve().parents[1] / "requirements.txt"
    for line in requirements.read_text(encoding="utf-8").splitlines():
        name, version = line.split("==")
        if name == "opencv-python-headless":
            version = version.rsplit(".", 1)[0]
        if installed[name] != version:
            raise ValueError(f"Expected {line}; use the skill's pinned environment.")


def single_photo(source):
    if source.format == "MPO" and source.n_frames == 2:
        # Some cameras record a dependent JPEG preview as a second MP entry.
        primary, preview = (entry["Attribute"] for entry in source.mpinfo[0xB002])
        return (primary["MPType"] == "Baseline MP Primary Image"
                and primary["DependentParentImageFlag"]
                and preview["DependentChildImageFlag"]
                and preview["MPType"].startswith("Large Thumbnail ("))
    return (source.format in {"JPEG", "PNG", "HEIF", "TIFF", "WEBP"}
            and getattr(source, "n_frames", 1) == 1)


def read_photo(path):
    with Image.open(path) as source:
        if not single_photo(source):
            raise ValueError("Use a single-frame JPEG, PNG, HEIC, TIFF or WebP photo.")
        w, h = source.size
        if min(w, h) < 160 or w * h > 64_000_000 or max(w, h) > 6 * min(w, h):
            raise ValueError("Use a photo at least 160 px on each side, up to 64 MP and 6:1.")
        image = ImageOps.exif_transpose(source)
        if image.has_transparency_data:
            if image.convert("RGBA").getchannel("A").getextrema() != (255, 255):
                raise ValueError("Use an opaque input photo.")
            image = image.convert("RGB")
        if image.mode not in ("RGB", "CMYK", "L", "P"):
            raise ValueError("Convert the source to a standard 8-bit SDR photo first.")
        profile = image.info.get("icc_profile")
        if image.mode == "P":
            image = image.convert("RGB")
        if profile:
            image = ImageCms.profileToProfile(image, io.BytesIO(profile), SRGB, outputMode="RGB")
        else:
            image = image.convert("RGB")
        return np.asarray(image)


def read_mask(path, shape):
    with Image.open(path) as image:
        if (image.format != "PNG" or image.mode not in ("1", "L") or getattr(image, "n_frames", 1) != 1
                or image.size != shape[:2][::-1] or image.has_transparency_data):
            raise ValueError("Use an opaque grayscale PNG matching the displayed photo dimensions.")
        return np.asarray(image.convert("L"))


def details(path, shape):
    """Date, camera and exposure of the source as EXIF data for its edit."""
    exif = Image.Exif()
    try:
        with Image.open(path) as source:
            found = source.getexif()
            taken = found.get_ifd(ExifTags.IFD.Exif)
        for name in CAMERA:
            value = found.get(ExifTags.Base[name])
            if value is not None:
                exif[ExifTags.Base[name]] = value.encode("latin-1") if isinstance(value, str) else value
        kept = {ExifTags.Base[name]: taken[ExifTags.Base[name]] for name in EXPOSURE if ExifTags.Base[name] in taken}
        if exif or kept:
            kept |= {ExifTags.Base.ColorSpace: 1, ExifTags.Base.ExifImageWidth: shape[1],
                     ExifTags.Base.ExifImageHeight: shape[0]}
            exif[ExifTags.IFD.Exif] = kept
        data = exif.tobytes() if exif else b""
        if len(data) > 65_000:  # More does not fit into a JPEG file.
            raise ValueError("too long")
        return data
    except Exception as exc:  # A finished edit must not fail because of damaged details.
        print(f"The new photo has no date and camera details: {exc}", flush=True)
        return b""


def encode(rgb, png=False, exif=b""):
    stream = io.BytesIO()
    image = Image.fromarray(rgb)
    if png:
        image.save(stream, "PNG", icc_profile=PROFILE, exif=exif)
    else:
        image.save(stream, "JPEG", quality=98, subsampling=0, optimize=True, icc_profile=PROFILE, exif=exif)
    return stream.getvalue()


def save_new(path, data):
    number = 1
    while True:
        target = path if number == 1 else path.with_stem(f"{path.stem}_{number}")
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            break
        except FileExistsError:
            number += 1
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data)
    except OSError:
        target.unlink(missing_ok=True)
        raise
    return target


def export(path, rgb):
    """PNG stays lossless. Everything else becomes JPEG."""
    suffix = path.suffix if path.suffix.lower() in {".jpg", ".jpeg", ".png"} else ".jpg"
    return suffix, encode(rgb, suffix.lower() == ".png", details(path, rgb.shape))


def decode(encoded, shape):
    with Image.open(io.BytesIO(encoded)) as final:
        if final.size != shape[:2][::-1] or final.info.get("icc_profile") != PROFILE:
            raise Review("Export dimensions or color profile changed.")
        return np.asarray(final)


def detail(y, region=None):
    band = blur(y, 0.8) - blur(y, 2.7)
    count = y.size if region is None else cv.countNonZero(region)
    if count < 64:
        raise Review("Too little area to measure the result.")
    return cv.norm(band, cv.NORM_L2, region) / np.sqrt(count)


def quality(rgb, table, encoded, mask, faces, face_amounts):
    decoded = decode(encoded, rgb.shape)
    # Use the exposure-only image as the baseline so grading cannot masquerade as focus.
    before, after = gray(cv.LUT(rgb, table)), gray(decoded)
    kernel = np.ones((11, 11), np.uint8)
    core = cv.erode((mask >= 250).astype(np.uint8), kernel)
    away = cv.erode((mask <= 5).astype(np.uint8), kernel)
    fg = detail(before, core), detail(after, core)
    bg = detail(before, away), detail(after, away)
    if fg[1] < 0.94 * fg[0] - 0.1 or fg[1] > 3 * fg[0] + 0.5:
        raise Review("Foreground detail changed outside the natural range.")
    if bg[1] > 0.91 * bg[0] + 0.19:
        raise Review("No reliable reduction in background detail.")
    if (after[core > 0] >= 254).mean() > (before[core > 0] >= 254).mean() + 0.002:
        raise Review("The edit introduced clipped highlights.")
    for box, amount in zip(faces, face_amounts):
        region = subject.face_core(box, mask.shape)
        old, new = detail(before[region]), detail(after[region])
        if new < old * (1.07 if amount > 0.5 else 0.94) or new > 3 * old + 0.5:
            raise Review("Facial detail could not be preserved or recovered reliably.")
        if amount > 0.5:
            # Native noise and unrelated sharp objects cannot stand in for visible facial detail.
            source = detail(optics.fit(gray(rgb[region]), 100))
            baseline = detail(optics.fit(before[region], 100))
            restored = detail(optics.fit(after[region], 100))
            if restored < 1.07 * max(source, baseline):
                raise Review("No reliable improvement at face scale.", "If the camera missed focus, try refocus.py.")
    return decoded, f"faces {len(faces)}, foreground {fg[0]:.2f}->{fg[1]:.2f}, background {bg[0]:.2f}->{bg[1]:.2f}"


def proof(rgb, result, faces):
    columns = []
    for pic in (rgb, result):
        small = optics.fit(pic, 1080)
        width = small.shape[1]
        count = min(len(faces), 6)
        if count:
            # A fixed 256 px center crop can show only the nose of a close portrait.
            extent = max(max(box[2:]) for box in faces[:count])
            side = min(max(256, extent), width // count, *pic.shape[:2])
            strip = np.full((side, width, 3), 28, np.uint8)
            for i, (x, y, w, h) in enumerate(faces[:count]):
                left = min(max(x + (w - side) // 2, 0), pic.shape[1] - side)
                top = min(max(y + (h - side) // 2, 0), pic.shape[0] - side)
                start = (width - count * side) // 2 + i * side
                strip[:, start:start + side] = pic[top:top + side, left:left + side]
            small = np.vstack((small, strip))
        columns.append(small)
    return encode(np.hstack(columns))


def render(path, args):
    """Save the edited photo. Return its path, a report, and what to check in it."""
    rgb = read_photo(path)
    manual = read_mask(args.mask, rgb.shape) if args.mask else None
    mask, depth, faces, disagreement = subject.select(rgb, args.models, manual, args.low_memory)
    if args.review_dir:
        args.review_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        stream = io.BytesIO()
        Image.fromarray(mask).save(stream, "PNG")
        saved = save_new(args.review_dir / f"{path.stem}_mask.png", stream.getvalue())
        print(f"Mask: {saved}", flush=True)
    subject.validate(rgb, mask, faces, disagreement)
    if args.low_memory and args.review_dir and manual is None:
        raise Review("Check the depth-based mask, then re-run the original with --mask.")
    near, room = optics.curves(rgb)
    foreground, amounts, review_only = restore.foreground(
        rgb, mask, faces, near, args.models / "defocus.pth", restorer=args.restorer,
        compact=args.low_memory or args.vulkan, preview=bool(args.review_dir))
    background = optics.background(rgb, mask, depth, room)
    result = optics.composite(foreground, background, mask)
    suffix, data = export(path, result)
    del result, background, foreground
    decoded, report = quality(rgb, near, data, mask, faces, amounts)
    if args.review_dir:
        saved = save_new(args.review_dir / f"{path.stem}_review.jpg", proof(rgb, decoded, faces))
        print(f"Comparison: {saved}")
    if review_only:
        raise Review("A face lacks reliable fine detail.", "The comparison is a preview only.")
    rough = args.low_memory and manual is None
    return (save_new(path.with_name(path.stem + "_v2" + suffix), data), report,
            "Look at hair, hands and edges before using it. The outline is an estimate." if rough else "")


def setup(parser, args, names, network):
    """Check the pinned setup. Return a loader for the restoration network."""
    vulkan = None
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    pillow_heif.register_heif_opener()
    try:
        check_runtime()
        models.verify(args.models, names)
        if args.vulkan:
            import vulkan_restore
            vulkan = vulkan_restore.backend(network)
    except ImportError as exc:
        parser.exit(1, f"Vulkan needs the package from requirements-vulkan.txt: {exc}\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Setup failed: {exc}\n")
    return device.Loader(network, vulkan)


def each(photos, edit):
    """Edit one photo after another and name the results. Return the exit status."""
    status = 0
    for path in photos:
        try:
            saved, report, check = edit(path)
            print(f"Saved: {saved}" + f" ({report})" * bool(report), flush=True)
            if check:
                print(check, flush=True)
        except Review as exc:
            print(f"REVIEW {path}: {exc} No new photo saved.", file=sys.stderr)
            status = status or 2
        except MemoryError:
            print(f"ERROR {path}: Not enough memory to edit this photo. No new photo saved.", file=sys.stderr)
            status = 1
        except (OSError, ValueError, RuntimeError, ImageCms.PyCMSError, cv.error) as exc:
            print(f"ERROR {path}: {exc}", file=sys.stderr)
            status = 1
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--models", type=Path, default=models.DEFAULT)
    parser.add_argument("--low-memory", action="store_true",
                        help="Skip segmentation: draft a depth mask with --review-dir or edit with --mask")
    parser.add_argument("--vulkan", action="store_true",
                        help="Use a hardware Vulkan GPU for Restormer via NCNN, not for segmentation")
    parser.add_argument("--mask", type=Path, help="One full-size grayscale PNG, white protects")
    parser.add_argument("--review-dir", type=Path, help="Save a private mask and comparison (may be preview only)")
    args = parser.parse_args()
    if args.mask and len(args.photos) != 1:
        parser.error("A custom mask applies to exactly one photo.")
    if args.low_memory and not (args.mask or args.review_dir):
        parser.error("Use --low-memory with --review-dir for a draft or --mask for an edit.")
    args.restorer = setup(parser, args, models.FOCUS, restore.Restormer)
    return each(args.photos, lambda path: render(path, args))


if __name__ == "__main__":
    sys.exit(main())
