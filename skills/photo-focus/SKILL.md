---
name: photo-focus
description: Improve focus and exposure in landscape, portrait or square photos with a distinct foreground, including family and group shots. Restore recoverable detail, blur only the background and reduce bright highlights. No camera Portrait mode needed.
---

Use the bundled renderer, not a generated image, a prompt, or a different filter.
Start from the requested original photo each time. Keep people, expression,
clothes, framing, and location unchanged. Do not upload any photo, mask, or proof.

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

## Quality and handoff

- The renderer checks the encoded result before saving. `Saved:` gives the
  actual new path. It uses `_v2`, then `_v2_2`, etc., without overwriting.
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
- If highlights are blown out or real detail is lost, say so. Do not invent
  eyelashes, replace faces, or promise an exact reconstruction. Report any
  withheld inputs separately from successful edits. Keep review files private.
