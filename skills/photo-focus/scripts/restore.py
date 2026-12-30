"""Selective, multiscale single-image defocus correction. Never synthesize faces."""

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from optics import Review, blur, byte, fit, gray, smooth
from subject import face_core


class Restormer:
    """Inference for the single-image, with-bias Restormer checkpoint."""

    def __init__(self, path):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "mps" else torch.float32
        if self.device == "mps":
            torch.mps.set_per_process_memory_fraction(0.42)
        params = torch.load(path, map_location="cpu", weights_only=True)["params"]
        self.weights = {k: v.to(self.device, self.dtype) for k, v in params.items()}

    def conv(self, x, name):
        kernel = self.weights[name + ".weight"]
        groups = x.size(1) // kernel.size(1)
        return F.conv2d(x, kernel, padding=kernel.size(-1) // 2, groups=groups)

    def norm(self, x, name):
        w = self.weights[name + ".body.weight"]
        b = self.weights[name + ".body.bias"]
        return F.layer_norm(x.movedim(1, -1), (x.size(1),), w, b).movedim(-1, 1)

    def stage(self, x, name, count):
        for i in range(count):
            prefix = f"{name}.{i}."
            temp = self.weights[prefix + "attn.temperature"]
            qkv = self.conv(self.norm(x, prefix + "norm1"), prefix + "attn.qkv")
            qkv = self.conv(qkv, prefix + "attn.qkv_dwconv")
            q, k, v = qkv.reshape(3, len(temp), -1, x.size(2) * x.size(3)).unbind()
            scores = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(1, 2)
            attended = ((scores * temp).softmax(dim=-1) @ v).reshape(x.shape)
            x = x + self.conv(attended, prefix + "attn.project_out")
            del qkv, q, k, v, attended
            features = self.conv(self.norm(x, prefix + "norm2"), prefix + "ffn.project_in")
            a, b = self.conv(features, prefix + "ffn.dwconv").chunk(2, dim=1)
            x = x + self.conv(F.gelu(a) * b, prefix + "ffn.project_out")
            del features, a, b
        return x

    def down(self, x, name):
        return F.pixel_unshuffle(self.conv(x, name), 2), x

    def up(self, x, skip, name):
        return torch.cat((F.pixel_shuffle(self.conv(x, name), 2), skip), dim=1)

    def network(self, x):
        x = self.conv(x, "patch_embed.proj")
        skips = []
        for level, count in enumerate((4, 6, 6), 1):
            x = self.stage(x, f"encoder_level{level}", count)
            x, skip = self.down(x, f"down{level}_{level + 1}.body.0")
            skips.append(skip)
        x = self.stage(x, "latent", 8)
        for level in (3, 2, 1):
            x = self.up(x, skips.pop(), f"up{level + 1}_{level}.body.0")
            if level != 1:
                x = self.conv(x, f"reduce_chan_level{level}")
            x = self.stage(x, f"decoder_level{level}", 4 if level == 1 else 6)
        return self.conv(self.stage(x, "refinement", 4), "output")

    @torch.inference_mode()
    def predict(self, source):
        x = torch.from_numpy(source).movedim(-1, 0)[None].to(self.device, self.dtype)
        return self.network(x)[0].movedim(0, -1).float().cpu().numpy()

    def residual(self, patch, size, flip=False):
        source = patch[:, ::-1] if flip else patch
        source = cv.resize(source.astype(np.float32), (size, size), interpolation=cv.INTER_AREA)
        delta = gray(self.predict(source / 255) * 255)
        if not np.isfinite(delta).all():
            raise Review("Non-finite restoration result.")
        delta = cv.resize(delta, patch.shape[:2][::-1], interpolation=cv.INTER_CUBIC)
        return delta[:, ::-1] if flip else delta


def focus_map(rgb, mask, faces):
    y = gray(rgb)
    h, w = y.shape
    core = cv.erode(mask, np.ones((7, 7), np.uint8)) >= 250
    if not core.any():
        raise Review("The foreground has no certain interior.")
    mid = blur(y, 1.3)
    fine = (blur(y, 0.65) - mid) ** 2
    broad = (mid - blur(y, 2.7)) ** 2
    del mid, y

    def amount(high, low):
        ratio = np.sqrt(high / np.maximum(low, 0.01))
        return smooth(0.56, 0.33, ratio) * smooth(0.55, 1.65, np.sqrt(low))

    native_amounts, face_amounts = [], []
    review_only = False
    for box in faces:
        region = face_core(box, mask.shape)
        low, high = broad[region].mean(), fine[region].mean()
        # Judge lost detail at comparable face size, not at the camera's pixel pitch.
        crop = fit(gray(rgb[region]), 100)
        mid_band = blur(crop, 1.3)
        signal = np.mean((mid_band - blur(crop, 2.7)) ** 2)
        texture = np.mean((mid_band - blur(crop, 0.65)) ** 2)
        if signal < 1.0 or (signal < 2.25 and texture < 0.20 * signal):
            raise Review("A face is too blurred to restore reliably. If the camera missed focus, try refocus.py.")
        # Below one gray level RMS, native sensor noise can look sharper than the face.
        if texture < 1.0 and texture < 0.20 * signal:
            review_only = True
        native = float(amount(high, low))
        native_amounts.append(native)
        scaled = float(amount(texture, signal)) if max(box[2:]) > 512 else 0
        face_amounts.append(max(native, scaled))

    def local(values):
        grid = cv.resize(values, (w // 8, h // 8), interpolation=cv.INTER_AREA)
        return blur(grid, 6)

    # Compare frequency bands, rather than deciding that low-contrast skin is blurry.
    support = np.maximum(local(core.astype(np.float32)), 0.01)
    strength = amount(local(fine * core) / support, local(broad * core) / support)
    if (strength > 0.2).mean() < 0.01 and max(native_amounts, default=0) < 0.1:
        strength.fill(0)
    strength = cv.resize(strength, (w, h), interpolation=cv.INTER_LINEAR)
    for box, value in zip(faces, native_amounts):
        x, y, width, height = box
        rows = slice(max(y, 0), min(y + height, h))
        cols = slice(max(x, 0), min(x + width, w))
        dx = (np.arange(cols.start, cols.stop) - x) / width - 0.5
        dy = (np.arange(rows.start, rows.stop) - y) / height - 0.5
        weight = smooth(0.53, 0.32, np.hypot(dx, dy[:, None]))
        area = strength[rows, cols]
        area += weight * (value - area)
    strength[strength < 0.1] = 0
    return strength, face_amounts, review_only


def patch_at(image, x, y, side):
    h, w = image.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(w, x + side), min(h, y + side)
    dst = np.s_[y0:y1, x0:x1]
    src = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
    patch = cv.copyMakeBorder(image[dst], y0 - y, y + side - y1, x0 - x, x + side - x1,
                              cv.BORDER_REFLECT_101)
    return patch, dst, src


def tiles(model, image, active, side, pad, size):
    h, w = active.shape
    total = np.zeros_like(active)
    weights = np.zeros_like(active)
    stride = side - 2 * pad
    v = np.arange(side, dtype=np.float32)
    edge = smooth(13, 2 * pad - 14, np.minimum(v, side - 1 - v))
    window = edge[:, None] * edge
    for y in range(-pad, h - pad, stride):
        for x in range(-pad, w - pad, stride):
            patch, dst, src = patch_at(image, x, y, side)
            if not active[dst].any():
                continue
            delta = model.residual(patch, size, flip=side == size)
            total[dst] += delta[src] * window[src]
            weights[dst] += window[src]
    np.maximum(weights, 1e-6, out=weights)
    total /= weights
    return total


def recover_band(patch, correction):
    # Regularized inverse of mild Gaussian defocus. Only reinforce recorded
    # frequencies that agree with the lens correction, never smooth skin or noise.
    freq = np.fft.fftfreq(31)
    psf = np.exp(-2 * np.pi**2 * 1.8**2 * (freq[None, :] ** 2 + freq[:, None] ** 2))
    gain = np.maximum(0, 1.002 * psf / (psf**2 + 0.002) - 1)
    kernel = np.fft.fftshift(np.fft.ifft2(gain).real).astype(np.float32)
    y = gray(patch)
    band = cv.filter2D(y, -1, kernel)
    band -= blur(band, 1.55)
    signal = blur(np.abs(blur(y, 0.7) - blur(y, 2.7)), 1.8)
    restored = y + correction
    fine = blur(restored, 0.65) - blur(restored, 1.3)
    power = np.sqrt(blur(band**2, 2) * blur(fine**2, 2))
    agreement = blur(band * fine, 2) / np.maximum(0.1, power)
    weight = smooth(0.25, 0.78, agreement) * smooth(1, 4.8, signal) * smooth(30, 14, signal)
    weight *= smooth(9, 51, y) * smooth(240, 212, y)
    return 14 * np.tanh(band / 14) * weight


def optical_change(model, rgb, active, faces, compact):
    size = 192 if compact else 384
    delta = 0.51 * tiles(model, rgb, active, size * 4 // 3, 32 if compact else 48, size)
    delta += 0.49 * tiles(model, rgb, active, size, 28 if compact else 40, size)
    if faces:
        extra, weights = np.zeros_like(delta), np.zeros_like(delta)
        for x, y, w, h in faces:
            side = 256 if max(w, h) < 160 else 512
            patch, dst, src = patch_at(rgb, x + (w - side) // 2, y + (h - side) // 2, side)
            limit = 256 if compact else side
            face = sum(weight * model.residual(patch, scale * limit // 512)
                       for scale, weight in ((512, 0.41), (384, 0.37), (256, 0.22)))
            face += recover_band(patch, face)
            v = np.abs(np.arange(side, dtype=np.float32) / side - 0.5)
            taper = smooth(250 / 512, 182 / 512, np.maximum(v[:, None], v))[src]
            extra[dst] += (face[src] - delta[dst]) * taper
            weights[dst] += taper
        delta += 0.52 * extra / np.maximum(weights, 1)
        del extra, weights
    delta -= 0.90 * blur(delta, 20)
    return 36 * np.tanh(delta / 36) * active * 0.98


def large_face(model, rgb, box, amount, guard, delta):
    # A native tile can contain just one eye. Estimate a whole-face correction
    # instead, enlarging only the luminance residual, never the source pixels.
    x, y, w, h = box
    side = min(round(1.5 * max(w, h)), *rgb.shape[:2])
    left = min(max(x + (w - side) // 2, 0), rgb.shape[1] - side)
    top = min(max(y + (h - side) // 2, 0), rgb.shape[0] - side)
    region = np.s_[top:top + side, left:left + side]
    patch = fit(rgb[region], 256)
    a = model.residual(patch, 256)
    b = model.residual(patch, 224, flip=True)
    a -= 0.90 * blur(a, 20)
    b -= 0.90 * blur(b, 20)
    # Keep only shifts supported by both orientations and scales.
    change = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0)
    change = 36 * np.tanh(change / 36)
    pos = (np.arange(len(patch), dtype=np.float32) + 0.5) * side / len(patch)
    dx = (pos + left - x) / w - 0.5
    dy = (pos + top - y) / h - 0.5
    weight = smooth(0.67, 0.39, np.hypot(dx, dy[:, None]))
    change = cv.resize(change, (side, side), interpolation=cv.INTER_CUBIC)
    delta[region] += amount * cv.resize(weight, (side, side)) * (change * guard[region] - delta[region])


def offset(image, delta):
    out = np.empty_like(image)
    for start in range(0, len(image), 256):
        rows = slice(start, start + 256)
        patch = image[rows].astype(np.float32)
        shift = np.clip(delta[rows], -patch.min(axis=2), 255 - patch.max(axis=2))
        out[rows] = byte(patch + shift[..., None])
    return out


def facial_highlights(rgb, faces):
    pull = np.zeros(rgb.shape[:2], np.float32)
    for box in faces:
        y = gray(rgb[face_core(box, pull.shape)])
        mid, high = np.percentile(y, (50, 90))
        amount = smooth(181, 218, mid) * smooth(205, 237, high)
        if amount < 0.05:
            continue
        x, y, w, h = box
        cx, cy = x + w // 2, y + h // 2
        rows = slice(max(0, cy - h), min(len(rgb), cy + h))
        cols = slice(max(0, cx - w), min(rgb.shape[1], cx + w))
        rx = (np.arange(cols.start, cols.stop) - cx) / w
        ry = (np.arange(rows.start, rows.stop) - cy) / h
        falloff = smooth(1, 0.36, np.hypot(rx, ry[:, None]))
        pull[rows, cols] = np.maximum(pull[rows, cols], amount * falloff)
    return pull


def detail_shift(graded, guard, strength, pull):
    y = gray(graded)
    a, b, c = blur(y, 1.1), blur(y, 2.85), blur(y, 7.45)
    signal = blur(np.abs(a - b) + np.abs(b - c), 2.6)
    fine = (y - a) * 0.52 + (a - b) * 0.49
    detail = fine * (0.18 + 0.82 * smooth(0.75, 5, signal))
    detail += 0.24 * (b - c) + 0.081 * (c - blur(y, 24))
    del a, b, c, signal, fine
    limit = 7 + 5.5 * smooth(10, 62, y) * smooth(248, 185, y)
    bump = np.tanh(detail / limit) * limit * smooth(252, 224, y) * smooth(4, 20, y)
    bump *= guard * (0.18 + 0.82 * strength)
    bump -= 9 * pull * guard * smooth(132, 214, y)
    return bump


def foreground(rgb, mask, faces, table, model_path, restorer=Restormer, compact=False, preview=False):
    strength, face_amounts, review_only = focus_map(rgb, mask, faces)
    if review_only and not preview:
        raise Review("A face lacks reliable fine detail. Use --review-dir for a private comparison only.")
    dist = cv.distanceTransform((mask >= 250).astype(np.uint8), cv.DIST_L2, 5)
    guard = smooth(1, max(4, min(20, max(mask.shape) / 336)), dist)
    del dist
    pull = facial_highlights(rgb, faces)
    active = guard * strength
    small, large = [], []
    for box, amount in zip(faces, face_amounts):
        if amount < 0.1:
            continue
        if max(box[2:]) <= 512:
            small.append(box)
        else:
            large.append((box, amount))
    native = active.any()
    if native or large:
        model = restorer(model_path)
        delta = optical_change(model, rgb, active, small, compact) if native else active
        for box, amount in large:
            large_face(model, rgb, box, amount, guard, delta)
        del model
        rgb = offset(rgb, delta)
        del delta
    del active

    graded = cv.LUT(rgb, table)
    del rgb
    if not compact:
        return offset(graded, detail_shift(graded, guard, strength, pull)), face_amounts, review_only

    # Include the full radius of the widest Gaussian (4 * sigma) across strip seams.
    result = np.empty_like(graded)
    for start in range(0, len(graded), 512):
        end = min(start + 512, len(graded))
        rows = slice(max(0, start - 96), min(end + 96, len(graded)))
        bump = detail_shift(graded[rows], guard[rows], strength[rows], pull[rows])
        result[start:end] = offset(graded[start:end], bump[start - rows.start:end - rows.start])
    return result, face_amounts, review_only
