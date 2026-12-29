# Photo Focus

Keep the foreground sharp, soften the background and balance exposure in
**landscape, portrait and square photos**. No camera Portrait mode required.
Use a photo with a distinct foreground subject, such as a family or group
in front of a busy background.

Photo Focus runs locally as a Copilot skill or a standalone Python tool.
The same renderer handles every edit, regardless of the assistant you use.
Photos stay on your device and the original is never overwritten.

## Setup

Extract the [latest release](https://github.com/skyv04/photo-focus/releases/latest)
or clone this repository. Keep the folder in a stable location. On macOS or
Linux, run these commands from the folder containing `skills/` using native
Python 3.12 (arm64 on Apple silicon):

```sh
ROOT="$PWD/skills/photo-focus"
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
python3.12 -m venv "$HOME/.cache/photo-focus/venv-v1"
"$PY" -m pip install --only-binary=:all: -r "$ROOT/requirements.txt"
"$PY" "$ROOT/scripts/models.py" --fetch
```

Setup downloads about 408 MiB of model data in addition to Python packages.
`models.py` without `--fetch` only verifies the local files. To use another
model directory pass `--models /absolute/path` to both scripts. A missing or
changed weight stops processing; never disable the digest checks.

To make the skill available to Copilot CLI across projects, register the
**directory** from the checkout root with `copilot skill add "$PWD/skills"`.
Run `copilot skill list` to check discovery. In a new session try
`/photo-focus "/photos/group.heic"`. A single SKILL.md URL does not include the scripts. Other
assistants can use the same [skill instructions](skills/photo-focus/SKILL.md)
or invoke Python directly.

## Edit offline

```sh
"$PY" "$ROOT/scripts/focus.py" "/photos/landscape.JPG" "/photos/group.heic"
"$PY" "$ROOT/scripts/focus.py" --review-dir "$HOME/.cache/photo-focus/proofs" "/photos/group.heic"
"$PY" "$ROOT/scripts/focus.py" --mask "/photos/corrected.png" "/photos/group.heic"
```

Use opaque, single-frame SDR JPEG, PNG, HEIC, TIFF or WebP photos, at least
160 pixels per side, up to 64 MP and 6:1. Output is full display resolution,
orientation-corrected sRGB, without source EXIF or GPS. PNG stays lossless;
other inputs export as quality-98, 4:4:4 JPEG. `photo.JPG` becomes
`photo_v2.JPG`; occupied names get a numeric suffix. Optional proof files
contain personal imagery: store them only in a private local directory.

`REVIEW` means no final image was saved for that input. Check the mask if a
person is missing, or try a sharper original if detail has been lost. A custom
mask must be a grayscale PNG at the displayed photo dimensions: white protects
the foreground, black marks the background, and gray blends the edges.

Exit code 0 means all inputs passed, 2 means review is needed, and 1 indicates
an input, setup or processing error. In a batch, read the per-photo results.
The printed foreground and background figures measure native-scale luminance
detail before and after editing against an exposure-only baseline.

## What stays consistent

Two segmentation passes, relative depth and a separate face check protect
the foreground. A measured focus map limits multiscale restoration to soft
areas. The lens filter excludes subject colors before convolution. Exposure
curves adapt to the scene; the renderer checks face detail, background
softness, clipping and export dimensions before writing.

Use the same original, mask, pinned versions and hardware for repeatable
results. Apple silicon uses Metal for restoration when available; other hosts
use CPU, which can be much slower. Floating-point results can vary across
devices. Automatic masks are estimates, not hand-traced outlines. Severe
defocus or clipping can destroy information that no filter can recover.

## License and model sources

Photo Focus code is [MIT licensed](LICENSE). The release does not include
model weights or Python dependencies. They remain subject to their own terms.
Setup downloads the weights from the providers and verifies the pinned sizes
and SHA-256 digests in [models.py](skills/photo-focus/scripts/models.py).
Review the upstream terms before using or redistributing models:

- [BiRefNet General Lite](https://github.com/ZhengPeng7/BiRefNet) via [rembg](https://github.com/danielgatis/rembg) (MIT).
- [Depth Anything V2 Small ONNX](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d) (Apache-2.0).
- [YuNet](https://github.com/opencv/opencv_zoo/tree/26cc381e4d2594bb9f47a26eb8fd96c94a13660d/models/face_detection_yunet) by Shiqi Yu (MIT).
- [Restormer](https://github.com/swz30/Restormer) single-image defocus model by Syed Waqas Zamir and contributors (MIT).
