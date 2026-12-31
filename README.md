# Photo Focus

Fix the focus and exposure of a photo with one command:

```sh
./photo-focus "photo.jpg"
```

It looks at the largest face and picks the method itself:

| Your photo | What it does |
| --- | --- |
| The camera missed focus and the person is blurred | Brings that person [back into focus](#rescue-a-missed-focus) and leaves the background as it was |
| The people are sharp or slightly soft | Sharpens soft faces, softens the background and balances exposure |

You get one new file next to the original, here `photo_v2.jpg`. It has the
same size, date and camera details. The original is never overwritten.

Landscape, portrait and square photos work, without the camera's Portrait
mode. Use a photo with a distinct foreground subject, such as a family or
group in front of a busy background.

Photo Focus runs locally as a Copilot skill or a standalone Python tool.
The same code handles every edit, regardless of the assistant you use.
Photos stay on your device.

## Setup

[macOS](#macos) | [Linux](#linux) | [Android (Termux)](#android-termux) | [Windows](#windows) | [GPU](#use-the-gpu) | [Update](#update) | [Copilot CLI](#copilot-cli) | [Rescue a missed focus](#rescue-a-missed-focus) | [More control](#more-control)

On Android, start with [Debian in Termux](#android-termux) below. On desktop,
install **Python 3.12** and clone this repository with Git. The
[latest ZIP](https://github.com/skyv04/photo-focus/releases/latest), v1.0.1, does
not contain this command and the rescue yet. Run commands from the folder
containing `skills/`. Keep the whole folder, not just `SKILL.md`.

Run the setup block for your platform once. It downloads the Python packages
and about 473 MiB of models. To improve a photo, replace the example path
with the full path to yours, or list several.

### macOS

**Tested on Apple silicon with v1.0.1.** The command `photo-focus` and the
[rescue](#rescue-a-missed-focus) are newer and not tested there yet. Use Terminal
on macOS 14 or later with native arm64 Python. The pinned PyTorch version does
not provide an Intel Mac build. The [GPU](#use-the-gpu) needs no further setup.

**One-time setup**

```sh
python3.12 -m venv "$HOME/.cache/photo-focus/venv-v1"
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
"$PY" -m pip install --only-binary=:all: -r skills/photo-focus/requirements.txt
"$PY" skills/photo-focus/scripts/models.py --fetch
```

**Improve a photo**

```sh
./photo-focus "$HOME/Pictures/group.jpg"
```

### Linux

**Not yet tested on desktop Linux.** The pinned packages have builds for x86-64
and ARM64 with glibc 2.28 or later. Use Bash and make sure Python's `venv`
module is installed. An NVIDIA GPU needs no further setup. Other GPUs need
[one more package](#use-the-gpu).

**One-time setup**

```bash
python3.12 -m venv "$HOME/.cache/photo-focus/venv-v1"
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
"$PY" -m pip install --only-binary=:all: -r skills/photo-focus/requirements.txt
"$PY" skills/photo-focus/scripts/models.py --fetch
```

**Improve a photo**

```bash
./photo-focus "$HOME/Pictures/group.jpg"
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

**Improve a photo**

```bash
./photo-focus "/sdcard/DCIM/Camera/group.jpg"
```

Edit one photo at a time and let the phone cool down in between. During
development the phone restarted once while a GPU job was running. The cause
is unknown.

On a phone the command leaves out the large segmentation model, which can
exhaust memory and make Android stop Termux even for small photos. When it
softens the background, a smaller depth model finds the people instead, and
the colors in the photo decide where exactly the edge runs. That outline is an
estimate, so look at hair, hands and edges. You can
[correct it](#correct-the-outline).

**Optional Adreno GPU**

If `vulkaninfo --summary` inside Debian lists a hardware GPU (tested on
Adreno 840 with Turnip), the command uses it without a flag. For an existing
environment, first repeat the `"$PY" -m pip` step above to install the new pin.
The Python packages do not install a Vulkan driver. A warning from another
tool about `/sys/class/drm` does not require changing permissions.

### Windows

**Not yet tested on Windows.** Use **PowerShell** with x64 Python 3.12 and
the `py` launcher. You do not need to activate the environment or change
PowerShell's execution policy. Everything runs on the CPU unless you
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

**Improve a photo**

```powershell
.\photo-focus.cmd "$HOME\Pictures\group.jpg"
```

### Use the GPU

The command uses a GPU by itself wherever one is set up. That matters most for
the [rescue](#rescue-a-missed-focus), which runs its network many times.

| Platform | GPU | What it needs |
| --- | --- | --- |
| macOS | Apple (Metal) | Nothing |
| Linux | NVIDIA (CUDA) | A current driver |
| Linux | AMD or Intel (Vulkan) | A Vulkan driver and one more package |
| Windows | AMD, Intel or NVIDIA (Vulkan) | A Vulkan driver and one more package |
| Debian in Termux | [Adreno](#android-termux) (Vulkan) | A Vulkan driver. The package is included. |

On Linux and Windows, install the package for Vulkan into the same environment:

**Linux**

```bash
"$HOME/.cache/photo-focus/venv-v1/bin/python" -m pip install --only-binary=:all: -r skills/photo-focus/requirements-vulkan.txt
```

**Windows (PowerShell)**

```powershell
& "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe" -m pip install --only-binary=:all: -r .\skills\photo-focus\requirements-vulkan.txt
```

A line such as `USRNet: Metal on Apple M2.` or `Restormer: CPU.` tells you where
the restoration network runs. For every photo, the GPU first has to give the
same result as the CPU for a small test pattern. If it fails this test or runs
out of memory, the CPU takes over and the command says so. Depth, face
detection, segmentation and compositing always use the CPU.

Tested so far: Vulkan on an Adreno GPU, and v1.0.1 with Metal on Apple silicon.
The other combinations are new.

### Use it from any folder

On macOS and Linux, link the command into a folder on your `PATH`, for example:

```sh
ln -s "$PWD/photo-focus" "$HOME/.local/bin/photo-focus"
```

Then `photo-focus "photo.jpg"` works everywhere.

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

If the camera focused in front of or behind a person, that person is blurred
and small highlights have spread into disks. The command then sharpens the
person and leaves the background as it was. It restores one person, the one
with the largest face.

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
4. **Keep skin smooth.** No lens blurs exactly like the measured disk. The small
   difference can leave false lines on skin that look like wrinkles, and the
   photo cannot show that they are false. So the solver works out a second
   picture without them. Skin comes from that one, and eyes, brows, nostrils,
   mouth and clear edges come from the first.
5. **Check the result.** It is blurred again and compared with your photo. If
   places on the head do not match, the command lists them. It does the same
   for the whole face if the blur is wider than an eighth of it. Look at these
   places before you use the photo.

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
| Below about 3% | Too little for a rescue. The photo gets the other edit. |
| 5% to 6% | Can work very well, but can also be refused. |
| 7% to 11% | Most reliable. |
| Above 12.5% | Eyes and mouth can come out wrong. The command always says so. |

Compare every result with the original before you use it, even without such a
note. Look for small dark or light marks beside very bright spots, along
the outline and in gaps between hair and neck, dark bars beside strong shine
on skin, and patterns in white clothes beside the head.

Use the original camera file. Heavy grain, a very small photo or something in
front of the face makes a refusal more likely.

**Test with known answers.** Before step 4 was added, the tool ran once on six
people it had never seen: sharp NASA portraits with a simulated lens blur. It
accepted all six. On average the results were 43% closer to the sharp photo
than the blurred versions. Four faces look natural, though one has pale,
unclear eyes. In the other two the blur was 14% and 15% of the face width. One
mouth was distorted, one pair of eyes stayed dark smudges, and the check
pointed to neither. The rule for blur above 12.5% was added after this test
because of that. Four more photos with a blur of 7% to 11%, of people from
earlier tests, came out natural too, two of them with dark or discolored eyes.
Of two with less blur, one (5%) came out very well and the other (6%) was
refused.

Step 4 was then compared on twelve photos with simulated blur. It removed the
false lines from the skin or made them much weaker. In return, the faces are
on average 2% less close to the sharp photo, and 5% at most.

**Real photos.** So far it has improved one real photo, which was also used
to develop it. It refused five others from Wikimedia Commons. Two were only
slightly soft and one was far too blurred. In the fourth, binoculars covered
the face. In the fifth, one eye came out damaged and the check caught it. How
well it works with other cameras and lenses is still open.

**Time and memory.** On a phone with an Adreno 840, the rescue of a 30-megapixel
photo took about 4 minutes with the GPU and up to half an hour without. The
other edit took 1 to 11 minutes with the GPU, longest for very large faces.
Keep about 3 GB of memory free. On desktop computers, including Macs, the
rescue is not yet tested. If a photo takes long there, [use the GPU](#use-the-gpu).

The rescue refuses photos with camera shake, movement, blur added in an editor
or a face that is only slightly soft. The photo then gets the other edit, or
none if that one refuses too.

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

## Files and messages

Use opaque, single-frame SDR JPEG, PNG, HEIC, TIFF or WebP photos, at least
160 pixels per side, up to 64 MP and 6:1. A camera JPEG with a second frame
marked as a dependent thumbnail uses only the primary photo.

The result has the full display resolution in sRGB, with the orientation
applied. PNG stays lossless; other inputs export as quality-98, 4:4:4 JPEG.
`photo.JPG` becomes `photo_v2.JPG`; occupied names get a numeric suffix. Date,
camera, lens, exposure, caption and copyright stay in the file. Location,
serial numbers, owner and the camera maker's private notes are left out.

| Message | Meaning | Exit code |
| --- | --- | --- |
| `Saved:` | The path of the new photo. A line below it says what to check, if anything. | 0 |
| `REVIEW` | No new photo, because the result would not have been reliable. The reason follows. | 2 |
| `ERROR` | No new photo, because of a problem with the file or its folder. | 1 |
| `Setup failed` | Something is missing or damaged. Repeat the one-time setup. | 1 |

With several photos, read the message for each one. The exit code is 1 if any
of them had an error, otherwise 2 if any was refused.

Everything runs offline. Run `models.py` without `--fetch` to verify the local
models. A missing or changed weight stops processing; never disable the digest
checks.

## More control

Two scripts do the work behind the command. Run them directly to choose the
method yourself, to compare the result with the original, to pick another
person or to correct the outline of the people.

| Script | Method | New photo |
| --- | --- | --- |
| `focus.py` | Sharpens soft faces, softens the background and balances exposure | `photo_v2.jpg` |
| `refocus.py` | [Rescues](#rescue-a-missed-focus) one person from a missed focus | `photo_refocus.jpg`, or `photo_refocus_check.jpg` if there are places to look at |

**macOS or Linux** (including Debian in Termux)

```sh
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
"$PY" skills/photo-focus/scripts/refocus.py "$HOME/Pictures/portrait.jpg"
```

**Windows (PowerShell)**

```powershell
$PY = "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe"
& $PY .\skills\photo-focus\scripts\refocus.py "$HOME\Pictures\portrait.jpg"
```

Add options before the photo path:

- `--review-dir "PRIVATE_FOLDER"` also saves a side-by-side comparison with
  close-ups, and with `focus.py` the outline as a mask. These files contain
  personal imagery: store them only in a private local directory.
- `--box X Y WIDTH HEIGHT` makes `refocus.py` restore the face at this place,
  in photo pixels.
- `--mask "MASK.png"` makes `focus.py` use a
  [corrected outline](#correct-the-outline) for **one** original photo.
- `--vulkan` runs restoration on a [Vulkan GPU](#use-the-gpu). Without this
  option these scripts never use one. It rejects software Vulkan and stops
  with an error if the GPU fails.
- `--low-memory` limits memory use, for example on a phone. `focus.py` then
  needs a mask or drafts one.
- `--models "MODEL_FOLDER"` uses another folder for the models. Pass it to
  every script.

### Correct the outline

If hair, a hand or a person is missing from the outline, let `focus.py` save it
as a mask, correct it in any image editor and use it for a second edit:

```bash
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
PHOTO="/sdcard/DCIM/Camera/group.jpg"
REVIEW="$HOME/.cache/photo-focus/review"
"$PY" skills/photo-focus/scripts/focus.py --low-memory --review-dir "$REVIEW" "$PHOTO"
```

With `--low-memory`, this step only drafts the mask, so `REVIEW` (exit code 2)
is expected. Leave the option out on a desktop computer. Correct the PNG shown
after `Mask:`. White protects the subject, black marks the background, and gray
blends the edges. It has to stay a grayscale PNG with the displayed dimensions
of the photo. Then edit the **original** photo with it in the same shell:

```bash
"$PY" skills/photo-focus/scripts/focus.py --low-memory --mask "$REVIEW/group_mask.png" "$PHOTO"
```

If a face has too little reliable fine detail, `--review-dir` can give a private
comparison only, with the original on the left. Inspect the native crops; a
sharper-looking edge is not proof of recovered detail.

## What stays consistent

Automatic selection uses two segmentation passes. On a phone it uses a depth
model instead and moves the outline to the edges of colors. Both automatic and
masked edits use relative depth and a separate face check to protect the
foreground. A measured focus map limits multiscale restoration to soft areas.
Large faces receive a whole-face check at a common scale, separately from
native texture. The lens filter excludes subject colors before convolution.
Exposure curves adapt to the scene; the renderer checks face detail,
background softness, clipping and export dimensions before writing.

Use the same original, mask, pinned versions and hardware for repeatable
results. In `focus.py`, `--low-memory` and `--vulkan` use smaller restoration
tiles of at most 256 pixels per side. Floating-point results can vary slightly
across devices, but a GPU is only used if it [agrees with the CPU](#use-the-gpu).
Automatic masks are estimates, not hand-traced outlines. Severe defocus or
clipping can destroy detail that nothing here can recover.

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
