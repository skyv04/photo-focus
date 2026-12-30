---
name: photo-focus
description: Improve focus and exposure in landscape, portrait or square photos with a distinct foreground, including family and group shots. Rescue a person who is blurred because the camera missed focus. Restore recoverable detail, blur only the background and reduce bright highlights. No camera Portrait mode needed.
---

Use the bundled scripts, not a generated image, a prompt, or a different filter.
Start from the requested original photo each time. Keep people, expression,
clothes, framing, and location unchanged. Do not upload any photo, mask, or proof.

## Choose the command

- **The person is clearly blurred because the camera focused elsewhere:**
  `refocus.py`. Typical signs are reflections in the eyes that have become
  disks, soft outlines, and something nearer or farther that is sharp. See
  [Rescue a missed focus](#rescue-a-missed-focus).
- **The person is sharp or slightly soft, and the background distracts:**
  `focus.py`. See [Edit](#edit).
- **Both:** run `refocus.py` first. Continue with `focus.py` on its result only
  if the user also wants a softer background.
- **Camera shake or movement:** neither command removes it. Say so.

## Run

Set `ROOT` to the absolute folder containing this SKILL.md, not the current
project. Use the existing pinned environment for your shell:

- macOS or Linux (including Debian in Termux): `PY="$HOME/.cache/photo-focus/venv-v1/bin/python"`
- Windows PowerShell: `$PY = "$HOME\.cache\photo-focus\venv-v1\Scripts\python.exe"`

### One-time setup

Skip this step if already installed. Only when package and public model
downloads are permitted, use the block for your platform. Use Python 3.12
except on Debian 12 in Termux.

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

**macOS or other Linux**

```sh
python3.12 -m venv "$HOME/.cache/photo-focus/venv-v1"
"$PY" -m pip install --only-binary=:all: -r "$ROOT/requirements.txt"
"$PY" "$ROOT/scripts/models.py" --fetch
```

**Windows PowerShell**

```powershell
py -3.12 -m venv "$HOME\.cache\photo-focus\venv-v1"
& $PY -m pip install --only-binary=:all: -r "$ROOT\requirements.txt"
& $PY "$ROOT\scripts\models.py" --fetch
```

If a command ends with `DLL load failed`, the PC lacks a current Microsoft
Visual C++ Redistributable (x64). Ask the user to install it.

### GPU

macOS uses Metal and Linux uses an NVIDIA GPU without a flag. On Windows, and on
Linux with another GPU, both commands run on the CPU unless you add `--vulkan`.
That flag needs one more package. Install it into the same environment, only
when package downloads are permitted:

```sh
"$PY" -m pip install --only-binary=:all: -r "$ROOT/requirements-vulkan.txt"
```

```powershell
& $PY -m pip install --only-binary=:all: -r "$ROOT\requirements-vulkan.txt"
```

A line such as `USRNet: Metal on Apple M2.` or `Restormer: CPU.` says where
restoration runs. If the command reports that the CPU took over, the result is
still valid but takes longer. If a command with `--vulkan` ends with a Vulkan
error, run it again without the flag. Tell the user in both cases. On a phone,
follow the Termux steps below instead and do not retry automatically.

### Edit

Pass one or more absolute paths to originals. Do not include past edits,
thumbnails, masks or proofs in a folder batch. On Android, process one photo
at a time and do not automatically retry if Android stops Termux.

**Debian in Termux**

Use `--low-memory` to avoid loading the large segmentation model. If there
is no reviewed mask, draft one in a private directory first:

```sh
"$PY" "$ROOT/scripts/focus.py" --low-memory --review-dir "$HOME/.cache/photo-focus/review" "/sdcard/DCIM/Camera/group.jpg"
```

`REVIEW` (exit 2) is intentional for a draft. Inspect the PNG printed after
`Mask:` and correct it if needed. Only then pass its actual path with the original:

```sh
"$PY" "$ROOT/scripts/focus.py" --low-memory --mask "$HOME/.cache/photo-focus/review/group_mask.png" "/sdcard/DCIM/Camera/group.jpg"
```

If Debian already sees a hardware Vulkan device, add `--vulkan` to the
edit to offload Restormer convolutions to it. Keep `--low-memory`: the
ONNX models still run on the CPU. For a soft face, include `--review-dir`
on the edit too, and inspect the comparison before reporting a result.

**macOS or other Linux**

```sh
"$PY" "$ROOT/scripts/focus.py" "/absolute/path/photo.JPG"
```

**Windows PowerShell**

```powershell
& $PY "$ROOT\scripts\focus.py" "C:\Photos\photo.JPG"
```

For tricky edges or groups, add `--review-dir "PRIVATE_FOLDER"` for
a full-size mask and a side-by-side comparison. Use a private directory outside
any shared folder or checkout. The left image is the source; the right is the
edit. The strip shows native crops from up to six detected faces.

### Rescue a missed focus

This needs no mask. Pass the original camera file, not a resized copy, a
screenshot or an earlier edit. The command measures the blur of the lens in the
photo and undoes it for one person: the largest face, or the one marked with
`--box X Y WIDTH HEIGHT` in photo pixels.

**Debian in Termux**

```sh
"$PY" "$ROOT/scripts/refocus.py" --low-memory --review-dir "$HOME/.cache/photo-focus/review" "/sdcard/DCIM/Camera/portrait.jpg"
```

Add `--vulkan` if Debian sees a hardware Vulkan device.

**macOS or other Linux**

```sh
"$PY" "$ROOT/scripts/refocus.py" --review-dir "$HOME/.cache/photo-focus/review" "/absolute/path/portrait.jpg"
```

**Windows PowerShell**

```powershell
& $PY "$ROOT\scripts\refocus.py" --review-dir "$HOME\.cache\photo-focus\review" "C:\Photos\portrait.jpg"
```

On Windows, and on Linux without an NVIDIA GPU, add `--vulkan` if it is
[set up](#gpu). On the CPU a photo can take many minutes. Let it finish.

If it reports a missing model, run `models.py --fetch` once, when downloads
are permitted.

The command prints how wide the blur is compared with the face. It is most
reliable from 7% to 11%. With less blur it may refuse the photo, and above
12.5% eyes and mouth can come out wrong. Most tests used simulated blur, so do
not promise that a photo can be rescued before you have seen the result.

## Quality and handoff

- Both commands check the encoded result before saving. `Saved:` gives the
  actual new path. `focus.py` adds `_v2` to the name and `refocus.py` adds
  `_refocus`, then `_2`, etc., without overwriting.
- Check the local comparison at scene size and the edit at 100% when possible.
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
- After `refocus.py`, look at the eyes, teeth, hairline, shiny skin such as the
  forehead, jewelry, white clothes and the outline against the background for
  rings, dark bars, stripes or odd colors. Compare at the size at which the
  photo will be seen. `REVIEW` from this command means that the blur does not
  look like a missed focus or that the result failed a check. Do not work
  around it.
- A name with `_refocus_check` marks a result that is not cleared yet: the
  measured blur does not explain every place on the head, or the blur is wider
  than an eighth of the face. The command prints the middle and width of each
  place to look at in photo pixels. Look at each one at 100%, next to the
  original. If all of them look right, remove `_check` from the name. If not,
  tell the user what is wrong and where, and let the user decide.
- With blur that wide, the first place is the whole face. Its eyes and mouth
  are no longer in the photo in enough detail, so they can come out distorted
  or as dark smudges while every number looks fine. Inspect them first.
- A name without `_check` is no guarantee either. Say what still looks wrong,
  and that hair, lashes and skin stay smoother than in a photo in focus.
- If highlights are blown out or real detail is lost, say so. Do not invent
  eyelashes, replace faces, or promise an exact reconstruction. Report any
  withheld inputs separately from successful edits. Keep review files private.
