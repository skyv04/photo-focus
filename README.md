# Photo Focus

Fix the focus and exposure of a photo with one command:

```sh
photo-focus "photo.jpg"
```

[Install](#install) shows how to set it up on a Mac, a Windows or Linux PC or an
Android phone, and the exact command for each.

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

## Install

Pick your device. Each guide starts from zero and ends with the exact command
for it.

| Your device | What you need | Download | Tested |
| --- | --- | --- | --- |
| [Mac](#macos) | Apple chip (M1 or newer), macOS 14 or newer | 0.7 GB | Only the older v1.0.1, without the rescue |
| [Windows PC](#windows) | 64-bit Intel or AMD processor | 0.7 GB | Not yet |
| [Linux PC](#linux) | Ubuntu 24.04 to 26.10, Debian 12 or 13, or Fedora | 0.8 GB | Only the setup and parts of the edit, on an emulated PC |
| [Android phone](#android-termux) | 64-bit ARM processor, 3 GB of free memory | 0.8 GB, plus Debian | Yes, with an Adreno 840 |

You also need about 2 GB of free storage. Get the code with Git as shown. The ZIP
on the Releases page is v1.0.1, without this command and the rescue.

More: [Use the GPU](#use-the-gpu) | [Shorter command](#shorter-command) | [Update](#update) | [If something goes wrong](#if-something-goes-wrong) | [Copilot CLI](#copilot-cli) | [More control](#more-control)

### macOS

Open **Terminal** and copy each block into it as a whole. On macOS 14, read the
[note below](#macos-14) first.

**1. Install Git and Python** with Homebrew. If you do not have it yet, first install
it from [brew.sh](https://brew.sh) and follow the "Next steps" that it prints.

```sh
brew install git python@3.12
```

**2. Download Photo Focus** into your home folder:

```sh
cd ~ && git clone https://github.com/skyv04/photo-focus
```

**3. One-time setup.** It worked if the last line is `All local models verified.`

```sh
cd ~/photo-focus
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
python3.12 -m venv "$HOME/.cache/photo-focus/venv-v1" &&
  "$PY" -m pip install --only-binary=:all: -r skills/photo-focus/requirements.txt &&
  "$PY" skills/photo-focus/scripts/models.py --fetch
```

**4. Improve a photo.** This works from any folder:

```sh
~/photo-focus/photo-focus "$HOME/Pictures/group.jpg"
```

Instead of typing the path, you can drag the photo from Finder into the Terminal
window. If macOS asks whether Terminal may open the folder, allow it.

#### macOS 14

Homebrew has no ready-made packages for macOS 14, so three steps differ:

- **Step 1:** Install Python 3.14 from [python.org](https://www.python.org/downloads/macos/).
  Then open the folder Python 3.14 in Applications and double-click
  `Install Certificates.command`.
- **Step 2:** macOS offers to install Git. Accept, wait until it is done and repeat
  the step.
- **Step 3:** Write `python3.14` instead of `python3.12`.

### Windows

Open **PowerShell** and copy each block into it as a whole. You do not need to
change its execution policy.

**1. Install Git and Python:**

```powershell
winget install -e --id Git.Git; winget install -e --id Python.Python.3.12
```

If PowerShell asks whether you agree to the terms, type `Y` and press Enter. Allow
the installers if Windows asks. Then close PowerShell and open it again, so that it
finds both.

**2. Download Photo Focus** into your user folder:

```powershell
cd "$env:USERPROFILE"
git clone https://github.com/skyv04/photo-focus
```

**3. One-time setup.** It worked if the last line is `All local models verified.`

```powershell
cd "$env:USERPROFILE\photo-focus"
$PY = "$env:USERPROFILE\.cache\photo-focus\venv-v1\Scripts\python.exe"
py -3.12 -m venv "$env:USERPROFILE\.cache\photo-focus\venv-v1"
& $PY -m pip install --only-binary=:all: -r skills\photo-focus\requirements.txt
& $PY skills\photo-focus\scripts\models.py --fetch
```

**4. Improve a photo.** This works from any folder:

```powershell
& "$env:USERPROFILE\photo-focus\photo-focus.cmd" "$env:USERPROFILE\Pictures\group.jpg"
```

To get the path of your photo, hold Shift, right-click the photo in Explorer and
choose **Copy as path**. The quotation marks are already included.

**5. Optional: use the graphics card.** Everything works without this step, but a
[rescue](#rescue-a-missed-focus) can take long on the processor alone.

```powershell
& "$env:USERPROFILE\.cache\photo-focus\venv-v1\Scripts\python.exe" -m pip install --only-binary=:all: -r "$env:USERPROFILE\photo-focus\skills\photo-focus\requirements-vulkan.txt"
```

### Linux

Open a terminal and copy each block into it as a whole.

**1. Install Git and Python.** On Ubuntu or Debian:

```bash
sudo apt update && sudo apt install git python3-venv
```

With an ARM processor, also add `libgfortran5 libgomp1` at the end of the line.

On Fedora:

```bash
sudo dnf install git python3.12
```

Any other distribution works too if it has glibc 2.28 or newer and Python 3.11, 3.12,
3.13 or 3.14 with the `venv` module.

**2. Download Photo Focus** into your home folder:

```bash
cd ~ && git clone https://github.com/skyv04/photo-focus
```

**3. One-time setup.** On Fedora, write `python3.12` instead of `python3`. It worked
if the last line is `All local models verified.`

```bash
cd ~/photo-focus
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
python3 -m venv "$HOME/.cache/photo-focus/venv-v1" &&
  "$PY" -m pip install --only-binary=:all: -r skills/photo-focus/requirements-termux.txt &&
  "$PY" skills/photo-focus/scripts/models.py --fetch
```

This is the short package list that phones use as well. With an NVIDIA graphics card
you can write `requirements.txt` instead of `requirements-termux.txt` to use CUDA. That
downloads about 3 GB more.

**4. Improve a photo.** This works from any folder:

```bash
~/photo-focus/photo-focus "$HOME/Pictures/group.jpg"
```

### Android (Termux)

Photo Focus runs in Debian inside [Termux](https://f-droid.org/packages/com.termux/),
because its packages do not support Termux's own Python. Copy each block as a whole.

**1. Install Debian.** Open Termux and allow access to your photos:

```sh
termux-setup-storage
```

Then install Debian 12 and open it. If Termux asks a question, press Enter:

```sh
pkg upgrade && pkg install proot-distro &&
  proot-distro install debian:12 &&
  proot-distro login debian
```

From then on, `proot-distro login debian` is enough to open Debian.

**2. Install Git and Python** in Debian. After step 1 you are there as root:

```sh
apt update && apt install ca-certificates git libgfortran5 libgomp1 python3.11-venv
```

If you have your own user in Debian, switch to it for the next steps.

**3. Download Photo Focus** into your home folder in Debian, not to `/sdcard`:

```bash
cd ~ && git clone https://github.com/skyv04/photo-focus
```

**4. One-time setup.** It worked if the last line is `All local models verified.`

```bash
cd ~/photo-focus
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
/usr/bin/python3.11 -m venv "$HOME/.cache/photo-focus/venv-v1" &&
  "$PY" -m pip --require-virtualenv install --only-binary=:all: --no-cache-dir \
    -r skills/photo-focus/requirements-termux.txt &&
  "$PY" skills/photo-focus/scripts/models.py --fetch
```

**5. Improve a photo.** This works from any folder in Debian:

```bash
~/photo-focus/photo-focus "/sdcard/DCIM/Camera/group.jpg"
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

**Optional: Adreno GPU.** If `vulkaninfo --summary` inside Debian lists a hardware
GPU (tested on Adreno 840 with Turnip), the command uses it by itself. The steps
above do not install a Vulkan driver. A warning from another tool about
`/sys/class/drm` does not require changing permissions.

### Use the GPU

The command uses a GPU by itself wherever one is set up. That matters most for
the [rescue](#rescue-a-missed-focus), which runs its network many times.

| Device | GPU | What it needs |
| --- | --- | --- |
| Mac | Apple (Metal) | Nothing |
| Windows PC | AMD, Intel or NVIDIA (Vulkan) | Step 5 of the [guide](#windows) and a current driver |
| Linux PC | AMD, Intel or NVIDIA (Vulkan) | A Vulkan driver, such as `mesa-vulkan-drivers` for AMD and Intel |
| Linux PC | NVIDIA (CUDA) | `requirements.txt` in step 3 of the [guide](#linux) and a current driver |
| Android | Adreno (Vulkan) | A Vulkan driver in [Debian](#android-termux) |

A line such as `USRNet: Metal on Apple M2.` or `Restormer: CPU.` tells you where
the restoration network runs. For every photo, the GPU first has to give the
same result as the CPU for a small test pattern. If it fails this test or runs
out of memory, the CPU takes over and the command says so. Depth, face
detection, segmentation and compositing always use the CPU.

Tested so far: Vulkan on an Adreno GPU, and v1.0.1 with Metal on Apple silicon.
The other combinations are new.

### Shorter command

On a Mac, a Linux PC or an Android phone, you can shorten the command to
`photo-focus "photo.jpg"`. Run this once and open a new terminal:

**macOS**

```sh
echo 'alias photo-focus="~/photo-focus/photo-focus"' >> ~/.zshrc
```

**Linux or Debian in Termux**

```bash
echo 'alias photo-focus="~/photo-focus/photo-focus"' >> ~/.bashrc
```

### Update

This gets the new version and any model that is still missing. You do not have to
delete anything or clone again. If Photo Focus is in another folder, open that one
in the first line.

**macOS or Linux** (including Debian in Termux)

```sh
cd ~/photo-focus
git pull &&
  "$HOME/.cache/photo-focus/venv-v1/bin/python" skills/photo-focus/scripts/models.py --fetch
```

**Windows (PowerShell)**

```powershell
cd "$env:USERPROFILE\photo-focus"
git pull
& "$env:USERPROFILE\.cache\photo-focus\venv-v1\Scripts\python.exe" skills\photo-focus\scripts\models.py --fetch
```

### If something goes wrong

| What you see | What to do |
| --- | --- |
| `Photo Focus is not set up yet` | Do the one-time setup from your guide. |
| `destination path 'photo-focus' already exists` | It is already downloaded. Type `cd ~/photo-focus`, then `git pull`, and continue with the next step. |
| `Setup failed` | Repeat the one-time setup. It only downloads what is missing. If it names a damaged file, first delete that file in the folder `.cache/photo-focus/v1` in your home folder. |
| `git`, `py`, `brew` or `python3.12` is not found | Close the terminal and open it again after step 1. |
| `winget` is not recognized (Windows) | Install or update [App Installer](https://learn.microsoft.com/windows/package-manager/winget/) from the Microsoft Store. |
| `DLL load failed` (Windows) | Install the latest x64 [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist). |
| `ensurepip is not available` (Linux) | `python3-venv` is missing. Repeat step 1. |
| `CERTIFICATE_VERIFY_FAILED` (Mac) | Run `Install Certificates.command` from the Python folder in Applications. |
| `No matching distribution found` | This Python does not fit. You need a 64-bit Python 3.11, 3.12, 3.13 or 3.14, and on a Mac one for Apple chips. |
| `No module named 'cv2'` | A script was started with another Python. Use the command from your guide. |
| `Killed`, or Termux closes (Android) | Too little free memory. Close other apps and try again with one photo. |

To start over, delete the folder `.cache/photo-focus/venv-v1` in your home folder and
repeat the one-time setup. The models stay.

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

Optional. First [install](#install) Photo Focus. Then register its `skills` folder
once. Run `copilot skill list` to confirm `photo-focus` is enabled, start a new
Copilot session and give it the full path to your photo.

| Device | Run once in your terminal | Example in Copilot |
| --- | --- | --- |
| Mac | `copilot skill add "$HOME/photo-focus/skills"` | `/photo-focus "/Users/you/Pictures/group.jpg"` |
| Windows PC (PowerShell) | `copilot skill add "$env:USERPROFILE\photo-focus\skills"` | `/photo-focus "C:\Users\you\Pictures\group.jpg"` |
| Linux PC | `copilot skill add "$HOME/photo-focus/skills"` | `/photo-focus "/home/you/Pictures/group.jpg"` |
| Android (inside Debian) | `copilot skill add "$HOME/photo-focus/skills"` | `/photo-focus "/sdcard/DCIM/Camera/group.jpg"` |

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
cd ~/photo-focus
PY="$HOME/.cache/photo-focus/venv-v1/bin/python"
"$PY" skills/photo-focus/scripts/refocus.py "$HOME/Pictures/portrait.jpg"
```

**Windows (PowerShell)**

```powershell
cd "$env:USERPROFILE\photo-focus"
$PY = "$env:USERPROFILE\.cache\photo-focus\venv-v1\Scripts\python.exe"
& $PY skills\photo-focus\scripts\refocus.py "$env:USERPROFILE\Pictures\portrait.jpg"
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
cd ~/photo-focus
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
