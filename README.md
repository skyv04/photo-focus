# Photo Focus

Keep the foreground sharp, soften the background and balance exposure in
**landscape, portrait and square photos**. No camera Portrait mode required.
Use a photo with a distinct foreground subject, such as a family or group
in front of a busy background.

If the camera missed focus and a person came out blurred, a second command
can [rescue the photo](#rescue-a-missed-focus).

Photo Focus runs locally as a Copilot skill or a standalone Python tool.
The same code handles every edit, regardless of the assistant you use.
Photos stay on your device and the original is never overwritten.

## Setup

[macOS](#macos) | [Linux](#linux) | [Android (Termux)](#android-termux) | [Windows](#windows) | [GPU](#use-the-gpu) | [Update](#update) | [Copilot CLI](#copilot-cli) | [Rescue a missed focus](#rescue-a-missed-focus)

On Android, start with [Debian in Termux](#android-termux) below. On desktop,
install **Python 3.12** and clone this repository or extract the
[latest ZIP](https://github.com/skyv04/photo-focus/releases/latest). ZIP v1.0.1
does not contain the rescue command yet. Run commands from the folder
containing `skills/`. Keep the whole folder, not just `SKILL.md`.

Run the setup block for your platform once. It downloads the Python packages
and about 473 MiB of models. To edit, replace the example photo path with
the full path to your photo.

### macOS

**Tested on Apple silicon**, except for the new
[rescue command](#rescue-a-missed-focus). Use Terminal on macOS 14 or later with
native arm64 Python. The pinned PyTorch version does not provide an Intel Mac
build. Restoration [uses the GPU](#use-the-gpu) without further setup.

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

**Not yet tested on desktop Linux.** The pinned packages have builds for x86-64 and
ARM64 with glibc 2.28 or later. Use Bash and make sure Python's `venv` module
is installed. Restoration uses an NVIDIA GPU without further setup. Other GPUs
need [one more package](#use-the-gpu).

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

### Android (Termux)

**Tested on ARM64 in Debian 12 under `proot-distro`.** The wheels need
glibc, so use Debian's Python 3.11, not native Termux Python. The Termux
requirements select CPU-only PyTorch instead of downloading several GB of
NVIDIA libraries. They also install NCNN for optional Vulkan restoration.

**One-time setup**

In **Termux**, run `termux-setup-storage` once and grant access if you want
to edit photos under `/sdcard`. With `proot-distro` 5, skip the first two
lines if you already have Debian 12:

```sh
pkg install proot-distro
proot-distro install debian:12
proot-distro login debian
```

In **Debian**, install prerequisites as root:

```sh
apt update && apt install ca-certificates git libgfortran5 libgomp1 python3.11-venv
```

As your usual Debian user, open your existing checkout or clone it under
`$HOME` with `git clone https://github.com/skyv04/photo-focus && cd photo-focus`.
Keep the checkout and virtual environment off `/sdcard`. Use `"$PY"` as
shown, not a bare `python -m pip` that can change shared packages.

```bash
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
/usr/bin/python3.11 -m venv "$HOME/.cache/photo-focus/venv-v1" &&
  "$PY" -m pip --require-virtualenv install --only-binary=:all: --no-cache-dir \
    -r skills/photo-focus/requirements-termux.txt &&
  "$PY" skills/photo-focus/scripts/models.py --fetch
```

**Edit a photo**

Use `--low-memory` and one photo at a time. The default segmentation model
can exhaust memory and cause Android to stop Termux even for small photos.
First, use the smaller depth model to draft a mask in a private folder:

```bash
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
PHOTO="/sdcard/DCIM/Camera/group.jpg"
REVIEW="$HOME/.cache/photo-focus/review"
"$PY" skills/photo-focus/scripts/focus.py --low-memory --review-dir "$REVIEW" "$PHOTO"
```

`REVIEW` (exit code 2) is expected. This step does not save an edit.
Inspect the PNG shown after `Mask:` and correct it if needed. White protects
the subject, black marks the background. Use that exact mask path with the
**original** photo in the same shell:

```bash
"$PY" skills/photo-focus/scripts/focus.py --low-memory --mask "$REVIEW/group_mask.png" "$PHOTO"
```

**Optional Adreno GPU restoration**

If `vulkaninfo --summary` inside Debian lists a hardware GPU (tested on
Adreno 840 with Turnip), add `--vulkan` to the **edit**, not the mask draft.
For an existing environment, first repeat the `"$PY" -m pip` step above
to install the new pin. The Python packages do not install a Vulkan driver.

```bash
"$PY" skills/photo-focus/scripts/focus.py --low-memory --vulkan \
  --mask "$REVIEW/group_mask.png" --review-dir "$REVIEW" "$PHOTO"
```

When restoration is needed, NCNN runs the Restormer convolutions on the GPU
using the same verified weights. Attention matrix products, depth, segmentation,
face detection and compositing still use the CPU. The flag rejects software
Vulkan; omit it for CPU restoration. It does not make the full segmentation
model safe on a phone. An ONNX Runtime warning about `/sys/class/drm` does
not require changing permissions.

Edit one photo at a time and let the phone cool down in between. During
development the phone restarted once while a GPU job was running. The cause
is unknown.

### Windows

**Not yet tested on Windows.** Use **PowerShell** with x64 Python 3.12 and
the `py` launcher. You do not need to activate the environment or change
PowerShell's execution policy. Restoration runs on the CPU unless you
[add GPU support](#use-the-gpu).

**One-time setup**

```powershell
py -3.12 -m venv "$HOME\.cache\photo-focus\venv-v1"
$PY = "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe"
& $PY -m pip install --only-binary=:all: -r .\skills\photo-focus\requirements.txt
& $PY .\skills\photo-focus\scripts\models.py --fetch
```

PyTorch and ONNX Runtime need Microsoft's C++ runtime, which many PCs already
have. If a command ends with `DLL load failed`, install the latest x64
[Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)
and try again.

**Edit a photo**

```powershell
& "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe" .\skills\photo-focus\scripts\focus.py "$HOME\Pictures\group.jpg"
```

### Use the GPU

The restoration networks of both commands can run on a GPU. That matters most
for the [rescue](#rescue-a-missed-focus), which runs its network many times.

| Platform | Without a flag | With `--vulkan` |
| --- | --- | --- |
| macOS | Apple GPU (Metal) | Not needed |
| Linux | NVIDIA GPU (CUDA) with a current driver, otherwise CPU | AMD, Intel or NVIDIA GPU |
| Windows | CPU | AMD, Intel or NVIDIA GPU |
| Debian in Termux | CPU | [Adreno GPU](#android-termux) |

On Linux and Windows, `--vulkan` needs one more package in the same
environment, and a graphics driver with Vulkan support. The Termux setup
already includes the package.

**Linux**

```bash
"$HOME/.cache/photo-focus/venv-v1/bin/python" -m pip install --only-binary=:all: -r skills/photo-focus/requirements-vulkan.txt
```

**Windows (PowerShell)**

```powershell
& "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe" -m pip install --only-binary=:all: -r .\skills\photo-focus\requirements-vulkan.txt
```

Then add `--vulkan` before the photo path.

When restoration starts, a line such as `USRNet: Metal on Apple M2.` or
`Restormer: CPU.` tells you where it runs. For every photo, the GPU first has to
give the same result as the CPU for a small test pattern. If Metal or CUDA fails
this test or runs out of memory, the CPU takes over and the command says so.
`--vulkan` stops with an error instead. Depth, face detection, segmentation and
compositing always use the CPU.

Tested so far: `--vulkan` on an Adreno GPU, and v1.0.1 of `focus.py` with Metal
on Apple silicon. The other combinations are new.

### Update

In a cloned folder, get the new version and the model for missed focus. The
packages from `requirements.txt` have not changed since v1.0.1.

**macOS or Linux** (including Debian in Termux)

```sh
git pull
"$HOME/.cache/photo-focus/venv-v1/bin/python" skills/photo-focus/scripts/models.py --fetch
```

**Windows (PowerShell)**

```powershell
git pull
& "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe" .\skills\photo-focus\scripts\models.py --fetch
```

## Rescue a missed focus

Use `refocus.py` when the camera focused in front of or behind a person, so
that person is blurred and small highlights have spread into disks. It
sharpens the person, leaves the background as it was and saves a copy. You
do not need a mask.

**macOS or Linux**

```sh
"$HOME/.cache/photo-focus/venv-v1/bin/python" skills/photo-focus/scripts/refocus.py "$HOME/Pictures/portrait.jpg"
```

**Debian in Termux** (omit `--vulkan` without a [hardware GPU](#android-termux))

```bash
"$HOME/.cache/photo-focus/venv-v1/bin/python" skills/photo-focus/scripts/refocus.py --low-memory --vulkan "/sdcard/DCIM/Camera/portrait.jpg"
```

**Windows (PowerShell)**

```powershell
& "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe" .\skills\photo-focus\scripts\refocus.py "$HOME\Pictures\portrait.jpg"
```

`portrait.jpg` becomes `portrait_refocus.jpg`. Add `--review-dir "PRIVATE_FOLDER"`
for a side-by-side comparison. The command restores one person: the largest
face, or the one you mark with `--box X Y WIDTH HEIGHT` in photo pixels.

### How it works

Blur from a missed focus is not random. Every point of light turned into the
same small disk, and the photo itself shows how large that disk is.

1. **Measure the lens.** Such a disk erases detail of one exact size, and
   less of the slightly finer detail. The place of that gap gives the size of
   the blur, how it differs between red, green and blue, and even the
   brightness curve that the camera applied. A reflection in an eye is a
   point of light, so its disk shows the size directly.
2. **Follow the depth.** Parts of a person that are nearer or farther away
   are blurred by different amounts. A depth estimate shows where, and the
   gap shows by how much.
3. **Undo the blur.** The brightness curve comes off first, because a lens
   blurs light, not pixel values. The solver then finds the picture that
   turns into your photo when blurred the same way. It hardly relies on the
   background, which has a different blur. After a rough first try, it also
   relies less on places that the measured blur does not explain.
4. **Check the result.** It is blurred again and compared with your photo. If
   places on the head do not match, the command lists them and adds `_check`
   to the file name. It does the same for the whole face if the blur is wider
   than an eighth of it. Look at these places before you use the photo.

A small network removes noise between the steps. It was trained on photos of
all kinds, not on faces in particular, so it does not put in someone else's
features.

### What to expect

Eyes, nose, lips, teeth and ears become recognizable again. The result is not
the photo that correct focus would have given. Hair, lashes and skin stay
smooth, beards turn into soft shadows or dark strokes, teeth can merge, and
irises can look darker, bluish or pale.

The command prints how wide the blur is compared with the face:

| Blur, as a share of the face width | What happens |
| --- | --- |
| Below about 3% | Refused as only slightly soft. Use `focus.py` instead. |
| 5% to 6% | Can work very well, but can also be refused. |
| 7% to 11% | Most reliable. |
| Above 12.5% | Eyes and mouth can come out wrong. The name always gets `_check`. |

Compare every result with the original before you use it, even without
`_check`. Look for small dark or light marks beside very bright spots, along
the outline and in gaps between hair and neck, dark bars beside strong shine
on skin, and patterns in white clothes beside the head.

Use the original camera file. Heavy grain, a very small photo or something in
front of the face makes a refusal more likely.

**Test with known answers.** The finished version ran once on six people it
had never seen: sharp NASA portraits with a simulated lens blur. It accepted
all six. On average the results were 43% closer to the sharp photo than the
blurred versions. Four faces look natural, though one has pale, unclear eyes.
In the other two the blur was 14% and 15% of the face width. One mouth was
distorted, one pair of eyes stayed dark smudges, and the check pointed to
neither. The rule for blur above 12.5% was added after this test because of
that. Four more photos with a blur of 7% to 11%, of people from earlier tests,
came out natural too, two of them with dark or discolored eyes. Of two with
less blur, one (5%) came out very well and the other (6%) was refused.

**Real photos.** So far it has improved one real photo, which was also used
to develop it. It refused five others from Wikimedia Commons. Two were only
slightly soft and one was far too blurred. In the fourth, binoculars covered
the face. In the fifth, one eye came out damaged and the check caught it. How
well it works with other cameras and lenses is still open.

**Time and memory.** On an Android phone with `--vulkan`, a photo took 1 to 8
minutes. Without it, expect about five times as long. Keep about 3 GB of
memory free. On desktop computers, including Macs, the command is not yet
tested. If a photo takes long there, [use the GPU](#use-the-gpu).

`REVIEW` means the photo was refused and gives the reason. This happens with
camera shake, movement, blur added in an editor, or a face that is only
slightly soft. Use `focus.py` for those that are only slightly soft.

## Copilot CLI

Optional. After setup, register the `skills` directory once from the same
folder. Run `copilot skill list` to confirm `photo-focus` is enabled, then
start a new Copilot session and give it the full path to your photo.

| Platform | Run once in your terminal | Example in Copilot |
| --- | --- | --- |
| macOS | `copilot skill add "$PWD/skills"` | `/photo-focus "/Users/you/Pictures/group.jpg"` |
| Linux | `copilot skill add "$PWD/skills"` | `/photo-focus "/home/you/Pictures/group.jpg"` |
| Termux (inside Debian) | `copilot skill add "$PWD/skills"` | `/photo-focus "/sdcard/DCIM/Camera/group.jpg"` |
| Windows (PowerShell) | `copilot skill add "$PWD\skills"` | `/photo-focus "C:\Users\you\Pictures\group.jpg"` |

Keep the registered folder in place. Other assistants can use the same
[skill instructions](skills/photo-focus/SKILL.md) or invoke Python directly.

## Edit offline

The Python commands edit photos offline. To edit a batch, pass multiple
quoted photo paths. For more control, add an option before the photo path:

- `--review-dir "PRIVATE_FOLDER"` saves a full-size mask and side-by-side proof for an edit.
- `--mask "MASK.png"` uses a corrected mask for **one** original photo.
- `--low-memory` skips automatic segmentation and limits restoration memory. [Draft a mask or use a reviewed one](#android-termux).
- `--vulkan` runs restoration on a [Vulkan GPU](#use-the-gpu).

These options are for `focus.py`. [`refocus.py`](#rescue-a-missed-focus) needs
no mask, and its `--low-memory` only limits the depth model.

Run `models.py` without `--fetch` to verify the local models. For a different
model directory, pass `--models "MODEL_FOLDER"` to every script. A missing or
changed weight stops processing; never disable the digest checks.

Use opaque, single-frame SDR JPEG, PNG, HEIC, TIFF or WebP photos, at least
160 pixels per side, up to 64 MP and 6:1. A camera JPEG with a second frame
marked as a dependent thumbnail uses only the primary photo.
Output is full display resolution, orientation-corrected sRGB, without
source EXIF or GPS. PNG stays lossless;
other inputs export as quality-98, 4:4:4 JPEG. `photo.JPG` becomes
`photo_v2.JPG`; occupied names get a numeric suffix. Optional proof files
contain personal imagery: store them only in a private local directory.

`REVIEW` means no final image was saved for that input. Check the mask if a
person is missing. If a face has too little reliable fine detail, `--review-dir`
can give a private comparison only, with the original on the left. Inspect the
native crops; a sharper-looking edge is not proof of recovered detail. If the
camera missed focus, [rescue the original](#rescue-a-missed-focus) instead.

A custom mask must be a grayscale PNG at the displayed photo dimensions:
white protects the foreground, black marks the background, and gray blends
the edges.

Exit code 0 means all inputs passed, 2 means review is needed, and 1 indicates
an input, setup or processing error. A result named `_refocus_check` also
counts as passed. In a batch, read the per-photo results.
The printed foreground and background figures measure native-scale luminance
detail before and after editing against an exposure-only baseline.

## What stays consistent

Automatic selection uses two segmentation passes. Both automatic and masked
edits use relative depth and a separate face check to protect the foreground.
A measured focus map limits multiscale restoration to soft areas. Large
faces receive a whole-face check at a common scale, separately from native
texture. The lens filter excludes subject colors before convolution. Exposure
curves adapt to the scene; the renderer checks face detail, background
softness, clipping and export dimensions before writing.

Use the same original, mask, pinned versions and hardware for repeatable
results. In `focus.py`, `--low-memory` and `--vulkan` use smaller restoration
tiles of at most 256 pixels per side. Floating-point results can vary slightly
across devices, but a GPU is only used if it [agrees with the CPU](#use-the-gpu).
Automatic masks are estimates, not hand-traced outlines. Severe defocus or
clipping can destroy detail that neither command can recover.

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
- [USRNet](https://github.com/cszn/USRNet) by Kai Zhang, Luc Van Gool and Radu Timofte, with weights from [KAIR](https://github.com/cszn/KAIR) (MIT).
