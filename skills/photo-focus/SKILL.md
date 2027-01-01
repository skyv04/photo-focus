---
name: photo-focus
description: Improve focus and exposure in landscape, portrait or square photos with a distinct foreground, including family and group shots. Rescue a person who is blurred because the camera missed focus. Restore recoverable detail, blur only the background and reduce bright highlights. No camera Portrait mode needed.
---

Use the bundled scripts, not a generated image, a prompt, or a different filter.
Start from the requested original photo each time. Keep people, expression,
clothes, framing, and location unchanged. Do not upload any photo, mask, or proof.

## Choose the script

- **Default:** `improve.py`. It measures the largest face and picks the method
  itself: a person whom the camera missed gets the focus back, otherwise the
  background softens. It needs no options, uses a GPU if one is set up and saves
  one new photo next to the original. See [Edit](#edit).
- **The user asks for one of the two, or `improve.py` picked the wrong one:**
  `refocus.py` rescues a missed focus. Typical signs are reflections in the eyes
  that have become disks, soft outlines, and something nearer or farther that is
  sharp. `focus.py` softens the background. See [More control](#more-control).
- **Both:** rescue the person first. Continue with `focus.py` on the result only
  if the user also wants a softer background.
- **Camera shake or movement:** nothing here removes it. Say so.

## Run

Set `ROOT` to the absolute folder containing this SKILL.md, not the current
project. Use the existing pinned environment for your shell:

- macOS or Linux (including Debian in Termux): `PY="$HOME/.cache/photo-focus/venv-v1/bin/python"`
- Windows PowerShell: `$PY = "$env:USERPROFILE\.cache\photo-focus\venv-v1\Scripts\python.exe"`

### One-time setup

Skip this step if already installed. Only when package and public model
downloads are permitted, use the block for your platform. Each needs a 64-bit
Python 3.11, 3.12, 3.13 or 3.14, and macOS an Apple chip.

**Debian 12 in Termux (ARM64)**

Run inside Debian, not native Termux. Use Debian's `python3.11-venv`,
`libgfortran5` and `libgomp1` with the Termux requirements (CPU PyTorch
and NCNN for optional Vulkan restoration). Do not fall
back to the generic Linux install or install into the system Python.

```sh
/usr/bin/python3.11 -m venv "$HOME/.cache/photo-focus/venv-v1" &&
  "$PY" -m pip --require-virtualenv install --only-binary=:all: --no-cache-dir \
    -r "$ROOT/requirements-termux.txt" &&
  "$PY" "$ROOT/scripts/models.py" --fetch
```

**macOS**

```sh
python3.12 -m venv "$HOME/.cache/photo-focus/venv-v1" &&
  "$PY" -m pip install --only-binary=:all: -r "$ROOT/requirements.txt" &&
  "$PY" "$ROOT/scripts/models.py" --fetch
```

**Other Linux**

```sh
python3 -m venv "$HOME/.cache/photo-focus/venv-v1" &&
  "$PY" -m pip install --only-binary=:all: -r "$ROOT/requirements-termux.txt" &&
  "$PY" "$ROOT/scripts/models.py" --fetch
```

If `python3` is newer than 3.14, as on Fedora 45, use `python3.12`. Only if the user
wants CUDA on an NVIDIA GPU, use `requirements.txt`, which downloads about 3 GB more.

**Windows PowerShell**

```powershell
py -3.12 -m venv "$env:USERPROFILE\.cache\photo-focus\venv-v1"
& $PY -m pip install --only-binary=:all: -r "$ROOT\requirements.txt"
& $PY "$ROOT\scripts\models.py" --fetch
```

If a command ends with `DLL load failed`, the PC lacks a current Microsoft
Visual C++ Redistributable (x64). Ask the user to install it.

### GPU

`improve.py` uses a GPU by itself if the system has a driver for it: Metal on
macOS, CUDA or Vulkan on Linux, and Vulkan in Termux. Only Windows needs one more
package. Install it into the same environment, only when package downloads are
permitted:

```powershell
& $PY -m pip install --only-binary=:all: -r "$ROOT\requirements-vulkan.txt"
```

A line such as `USRNet: Metal on Apple M2.` or `Restormer: CPU.` says where
restoration runs. If the script reports that the CPU took over, the result is
still valid but takes longer. Tell the user. `focus.py` and `refocus.py` use
Vulkan only with `--vulkan` and stop with an error if it fails. Then run them again
without it, but not automatically on a phone.

### Edit

Pass one or more absolute paths to originals: camera files, not resized copies,
screenshots, past edits, masks or proofs. On Android, process one photo at a time
and do not automatically retry if Android stops Termux.

**macOS or Linux** (including Debian in Termux)

```sh
"$PY" "$ROOT/scripts/improve.py" "/absolute/path/photo.JPG"
```

**Windows PowerShell**

```powershell
& $PY "$ROOT\scripts\improve.py" "C:\Photos\photo.JPG"
```

A photo can take many minutes, above all on the CPU. The script prints a line
every minute while it works. Let it finish.

If it reports a missing model, run `models.py --fetch` once, when downloads
are permitted.

### More control

`focus.py` and `refocus.py` take these options before the photo path:

- `--review-dir "PRIVATE_FOLDER"` also saves a side-by-side comparison, with the
  source on the left and native crops of the faces, and for `focus.py` a full-size
  mask. Use a private directory outside any shared folder or checkout.
- `--box X Y WIDTH HEIGHT` (`refocus.py`): the face to rescue, in photo pixels,
  instead of the largest one.
- `--mask "MASK.png"` (`focus.py`): a corrected outline for one photo.
- `--low-memory` on Android, always. For `focus.py` it leaves out the large
  segmentation model, so the outline comes from estimated depth and color.
- `--vulkan` for a [Vulkan GPU](#gpu).

```sh
"$PY" "$ROOT/scripts/refocus.py" --review-dir "$HOME/.cache/photo-focus/review" "/absolute/path/portrait.jpg"
```

To correct the outline in Termux, first draft a mask in a private directory:

```sh
"$PY" "$ROOT/scripts/focus.py" --low-memory --review-dir "$HOME/.cache/photo-focus/review" "/sdcard/DCIM/Camera/group.jpg"
```

`REVIEW` (exit 2) is intentional for a draft. Inspect the PNG printed after
`Mask:` and correct it. Then pass its actual path with the original:

```sh
"$PY" "$ROOT/scripts/focus.py" --low-memory --mask "$HOME/.cache/photo-focus/review/group_mask.png" "/sdcard/DCIM/Camera/group.jpg"
```

### What a rescue can do

The script measures the blur of the lens in the photo and undoes it for one
person. It prints how wide the blur is compared with the face. It is most reliable
from 7% to 11%. With less blur it may refuse the photo, and above 12.5% eyes and
mouth can come out wrong. Most tests used simulated blur, so do not promise that a
photo can be rescued before you have seen the result.

## Quality and handoff

- Every script checks the encoded result before saving. `Saved:` gives the
  actual new path. `improve.py` and `focus.py` add `_v2` to the name and
  `refocus.py` adds `_refocus`, then `_2`, etc., without overwriting.
- Hand over only the new photo. Mention masks and comparisons only if the user
  asked for them.
- Compare it with the original at scene size and at 100% when possible.
  Check everyone, not just detected faces: eyes, skin texture, flyaway hair,
  glasses, shoulders, hands and gaps. Watch for double edges, halos, clipping,
  or a sharp patch of distant background. A higher detail score alone is not
  proof of a good edit. Never claim a visual review you did not perform.
- `REVIEW` means no final for that input. If selection is the issue, refine the
  grayscale mask locally at the displayed original dimensions. White protects
  all foreground, black marks background, gray is only for soft edges. Re-run
  the **original** with `--mask "MASK.png"` for that photo only.
  Never reuse masks from different poses or weaken a check to obtain a result.
- A comparison can be **preview only** when the face lacks reliable detail.
  Do not deliver it as a finished edit or try another mask to bypass that check.
- After a rescue, look at the eyes, teeth, hairline, shiny skin such as the
  forehead, jewelry, white clothes and the outline against the background for
  rings, dark bars, stripes or odd colors, and at skin for lines that make the
  person look older. Compare at the size at which the photo will be seen.
  `REVIEW` from a rescue means that the blur does not look like a missed focus
  or that the result failed a check. Do not work around it.
- "Zoom in and look for damage before using it" below `Saved:` marks a result
  that is not cleared yet: the measured blur does not explain every place on
  the head, or the blur is wider than an eighth of the face. The numbers are the
  middle and width of each place in photo pixels. Look at each one at 100%,
  next to the original. If one looks wrong, tell the user what and where, and
  let the user decide. `refocus.py` also adds `_check` to the name. Remove it if
  all places look right.
- With blur that wide, the first place is the whole face. Its eyes and mouth
  are no longer in the photo in enough detail, so they can come out distorted
  or as dark smudges while every number looks fine. Inspect them first.
- A result without such a note is no guarantee either. Say what still looks wrong,
  and that hair, lashes and skin stay smoother than in a photo in focus.
- If highlights are blown out or real detail is lost, say so. Do not invent
  eyelashes, replace faces, or promise an exact reconstruction. Report any
  withheld inputs separately from successful edits. Keep review files private.
