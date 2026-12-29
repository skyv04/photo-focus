# Photo Focus

Keep the foreground sharp, soften the background and balance exposure in
**landscape, portrait and square photos**. No camera Portrait mode required.
Use a photo with a distinct foreground subject, such as a family or group
in front of a busy background.

Photo Focus runs locally as a Copilot skill or a standalone Python tool.
The same renderer handles every edit, regardless of the assistant you use.
Photos stay on your device and the original is never overwritten.

## Setup

[macOS](#macos) | [Linux](#linux) | [Windows](#windows) | [Copilot CLI](#copilot-cli)

Install **Python 3.12**. Extract the [latest ZIP](https://github.com/skyv04/photo-focus/releases/latest)
or clone this repository. Open a terminal in the folder containing `skills/`.
Keep the whole folder, not just `SKILL.md`.

Run the setup block for your platform once. It downloads the Python packages
and about 408 MiB of models. To edit, replace the last quoted argument in
your platform's edit command with the full path to your photo.

### macOS

**Tested on Apple silicon.** Use Terminal on macOS 14 or later with native
arm64 Python. The pinned PyTorch version does not provide an Intel Mac build.

**One-time setup**

```sh
python3.12 -m venv "$HOME/.cache/photo-focus/venv-v1"
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
"$PY" -m pip install --only-binary=:all: -r skills/photo-focus/requirements.txt
"$PY" skills/photo-focus/scripts/models.py --fetch
```

**Edit a photo**

```sh
"$HOME/.cache/photo-focus/venv-v1/bin/python" skills/photo-focus/scripts/focus.py "$HOME/Pictures/group.jpg"
```

### Linux

**Not yet tested on Linux.** The pinned packages have builds for x86-64 and
ARM64 with glibc 2.28 or later. Use Bash and make sure Python's `venv` module
is installed. Restoration runs on the CPU.

**One-time setup**

```bash
python3.12 -m venv "$HOME/.cache/photo-focus/venv-v1"
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
"$PY" -m pip install --only-binary=:all: -r skills/photo-focus/requirements.txt
"$PY" skills/photo-focus/scripts/models.py --fetch
```

**Edit a photo**

```bash
"$HOME/.cache/photo-focus/venv-v1/bin/python" skills/photo-focus/scripts/focus.py "$HOME/Pictures/group.jpg"
```

### Windows

**Not yet tested on Windows.** Use **PowerShell** with x64 Python 3.12 and
the `py` launcher. Restoration runs on the CPU. You do not need to activate
the environment or change PowerShell's execution policy.

**One-time setup**

```powershell
py -3.12 -m venv "$HOME\.cache\photo-focus\venv-v1"
$PY = "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe"
& $PY -m pip install --only-binary=:all: -r .\skills\photo-focus\requirements.txt
& $PY .\skills\photo-focus\scripts\models.py --fetch
```

**Edit a photo**

```powershell
& "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe" .\skills\photo-focus\scripts\focus.py "$HOME\Pictures\group.jpg"
```

## Copilot CLI

Optional. After setup, register the `skills` directory once from the same
folder. Run `copilot skill list` to confirm `photo-focus` is enabled, then
start a new Copilot session and give it the full path to your photo.

| Platform | Run once in your terminal | Example in Copilot |
| --- | --- | --- |
| macOS | `copilot skill add "$PWD/skills"` | `/photo-focus "/Users/you/Pictures/group.jpg"` |
| Linux | `copilot skill add "$PWD/skills"` | `/photo-focus "/home/you/Pictures/group.jpg"` |
| Windows (PowerShell) | `copilot skill add "$PWD\skills"` | `/photo-focus "C:\Users\you\Pictures\group.jpg"` |

Keep the registered folder in place. Other assistants can use the same
[skill instructions](skills/photo-focus/SKILL.md) or invoke Python directly.

## Edit offline

The Python commands edit photos offline. To edit a batch, pass multiple
quoted photo paths. For more control, add an option before the photo path:

- `--review-dir "PRIVATE_FOLDER"` saves a full-size mask and side-by-side proof.
- `--mask "MASK.png"` uses a corrected mask for **one** original photo.

Run `models.py` without `--fetch` to verify the local models. For a different
model directory, pass `--models "MODEL_FOLDER"` to both scripts. A missing or
changed weight stops processing; never disable the digest checks.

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
