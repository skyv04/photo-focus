"""Undo a measured lens blur in real light. The network only removes noise; it never invents a face."""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F

from device import Network
from optics import Review


LOST = 0.05   # Overexposed colors only bound the light from below. Pull weakly from above.
DOUBT = 0.01  # Share of the light within reach that a slightly wrong lens puts in the wrong place.
DIM = 0.6
PATCH = 0.2   # Reach of a reflection's own light around its center, in blur radii.
STRIP = 1.5e5  # Pixels that the network cleans at once, limited by memory.
REACH = 64     # Rows that it needs to see beyond them.
# False patterns are as wide as the blur, so both depend on its radius. They were set at 11.4 pixels.
CALM = 0.25 / 11.4 ** 2  # Pull between neighboring pixels in the calm picture, for a radius of one pixel.
STEEP = 6 * 11.4  # Change over one radius, in 8-bit levels, at which it has faded to half. Above are edges.
# Transforms of different blur sizes run side by side. More threads inside each one hardly help.
THREADS = 4
WORKERS = ThreadPoolExecutor(THREADS, initializer=torch.set_num_threads, initargs=(1,))


def tensor(image):
    return torch.from_numpy(np.ascontiguousarray(image, np.float32))


def smooth(planes, sigma):
    return torch.stack([tensor(cv.GaussianBlur(p.numpy(), (0, 0), sigma)) for p in planes])


class Tone:
    """Convert shown pixels to real light and back. 0 is plain sRGB, 1 a contrasty camera style."""

    def __init__(self, amount):
        shown = np.linspace(0, 1, 4097)
        light = np.where(shown <= 0.04045, shown / 12.92, ((shown + 0.055) / 1.055) ** 2.4)
        # Cameras lift midtones and compress highlights: shown = 1.17 s^1.5 / (s^1.5 + 0.17).
        scene = (0.17 * light / (1.17 - light)) ** (2 / 3)
        light = (1 - amount) * light + amount * scene
        top = (shown[-1] - shown[-40]) / (light[-1] - light[-40])
        slope = np.convolve(np.pad(np.gradient(shown, light), 8, mode="edge"), np.ones(17) / 17, "valid")
        # Restored reflections exceed white. Continue the curve at its final slope.
        self.shown = np.append(shown, 1 + 9 * top)
        self.light = np.append(light, light[-1] + 9)
        self.slopes = np.append(slope, top)

    def decode(self, shown):
        return tensor(np.interp(np.asarray(shown), self.shown, self.light))

    def encode(self, light):
        return tensor(np.interp(np.asarray(light), self.light, self.shown))

    def slope(self, light):
        return tensor(np.interp(np.asarray(light), self.light, self.slopes))

    def display(self, light):
        """Planar light to an 8-bit range image with color last."""
        return (self.encode(light).clamp(0, 1) * 255).permute(1, 2, 0).numpy()

    def resize(self, rgb, size):
        """Resize real light, not shown values."""
        table = self.decode(np.arange(256) / 255).numpy()
        way = cv.INTER_AREA if size[0] <= rgb.shape[1] else cv.INTER_CUBIC
        return cv.resize(cv.LUT(rgb, table), size, interpolation=way)


class Lens:
    """A flat disk with a soft edge. Lenses focus colors differently, so each has its own radius."""

    def __init__(self, colors=(1.0, 1.0, 1.0), edge=0.095, oval=(0.0, 0.0)):
        self.colors, self.edge, self.oval = tuple(colors), edge, oval

    def kernels(self, radius, shift=(0.0, 0.0)):
        half = int(np.ceil(radius * max(self.colors) * (1.18 + np.hypot(*self.oval)) + 1 + max(np.abs(shift))))
        n, fine = 2 * half + 1, 7
        grid = (np.arange(n * fine) - (n * fine - 1) / 2) / fine
        x, y = np.meshgrid(grid - shift[0], grid - shift[1])
        angle = 2 * np.arctan2(y, x)
        r = np.hypot(x, y) / (radius * (1 + self.oval[0] * np.cos(angle) + self.oval[1] * np.sin(angle)))
        disks = np.stack([1 + np.tanh(2.2 * (c - r) / self.edge) for c in self.colors])
        disks[disks < 0.02] = 0
        disks = disks.reshape(3, n, fine, n, fine).mean((2, 4))
        return (disks / disks.sum((1, 2), keepdims=True)).astype(np.float32)


def fast_size(n):
    while True:
        rest = n
        for factor in (2, 3, 5):
            while rest % factor == 0:
                rest //= factor
        if rest == 1 and n % 2 == 0:
            return n
        n += 1


class Optics:
    """Blur with a radius that may differ at every pixel, blended from fixed sizes less than a pixel apart."""

    def __init__(self, lens, radii, step=0.8):
        radii = np.asarray(radii, np.float32)
        self.shape = h, w = radii.shape
        low, high = float(radii.min()), float(radii.max())
        self.pad = pad = int(np.ceil(1.3 * high)) + 4
        self.size = size = [fast_size(n + 2 * pad) for n in (h, w)]
        count = int(np.ceil((high - low) / step)) + 1 if high > 1.004 * low else 1
        levels = np.linspace(low, high, count) if count > 1 else [float(np.median(radii))]
        self.spectra = torch.stack([self.spectrum(k) for r in levels for k in lens.kernels(r)])
        self.spectra = self.spectra.reshape(count, 3, *self.spectra.shape[-2:])
        self.power = (self.spectra.abs() ** 2).mean(0)
        self.weights = None
        if count > 1:
            place = self.place(radii, cv.BORDER_REPLICATE)[0]
            position = (place - low) / (high - low) * (count - 1)
            self.weights = torch.stack([(1 - (position - i).abs()).clamp(0, 1) for i in range(count)])

    def spectrum(self, kernel):
        plane = np.zeros(self.size, np.float32)
        n = len(kernel)
        plane[:n, :n] = kernel
        return torch.fft.rfft2(tensor(np.roll(plane, (-(n // 2), -(n // 2)), (0, 1))))

    def forward(self, x):
        if self.weights is None:
            return torch.fft.irfft2(torch.fft.rfft2(x) * self.spectra[0], self.size)
        total = self.add(lambda i: torch.fft.rfft2(x * self.weights[i]) * self.spectra[i], self.spectra[0])
        return torch.fft.irfft2(total, self.size)

    def adjoint(self, x):
        spectrum = torch.fft.rfft2(x)
        if self.weights is None:
            return torch.fft.irfft2(spectrum * self.spectra[0].conj(), self.size)
        return self.add(lambda i: torch.fft.irfft2(spectrum * self.spectra[i].conj(), self.size) * self.weights[i], x)

    def add(self, part, like):
        """Sum over the fixed sizes. PyTorch hoards memory that one thread requests and another one frees,
        so the threads add to planes from here."""
        totals = torch.zeros((THREADS, *like.shape), dtype=like.dtype)

        def work(n):
            for i in range(n, len(self.spectra), THREADS):
                totals[n] += part(i)

        list(WORKERS.map(work, range(THREADS)))
        return totals.sum(0)

    def place(self, image, border=cv.BORDER_REFLECT_101):
        image = image if image.ndim == 3 else np.repeat(image[..., None], 3, 2)
        (h, w), (fh, fw), p = self.shape, self.size, self.pad
        padded = cv.copyMakeBorder(np.ascontiguousarray(image, np.float32),
                                   p, fh - h - p, p, fw - w - p, border)
        return tensor(padded.transpose(2, 0, 1))

    def crop(self, x):
        (h, w), p = self.shape, self.pad
        return x[..., p:p + h, p:p + w]


class Sparks:
    """Tiny bright reflections, mostly in the eyes. The network would smear them, so their light stays
    apart from the picture, free to take any shape. Taking it off the photo uncovers what it hides.
    """

    def __init__(self, points, lens, optics):
        """points: x, y and blur radius in working pixels."""
        self.optics, self.light, self.points, self.disks = optics, None, [], []
        yy, xx = np.mgrid[:optics.size[0], :optics.size[1]].astype(np.float32) - optics.pad
        away = np.stack([np.hypot(xx - x, yy - y) for x, y, _ in points])
        near = [np.clip(PATCH * radius + 0.5 - a, 0, 1) for a, (*_, radius) in zip(away, points)]
        self.near = tensor(np.max(near, 0))
        self.own = tensor(np.float32(away == away.min(0)) * self.near.numpy())
        self.grid = tensor(xx), tensor(yy)
        for x, y, radius in points:
            col, row = round(x), round(y)
            point = np.clip(1 - np.abs(xx - x), 0, 1) * np.clip(1 - np.abs(yy - y), 0, 1)
            self.points.append(tensor(point))
            disk = tensor(lens.kernels(radius, (x - col, y - row)))
            n = disk.shape[-1]
            left, top = col + optics.pad - n // 2, row + optics.pad - n // 2
            plane = torch.zeros(3, *optics.size)
            plane[:, top:top + n, left:left + n] = disk
            self.disks.append(plane)

    def measure(self, seen):
        """First guess: match the crisp rims, which the blurred picture around them does not have."""
        def crisp(planes):
            return planes - smooth(planes, 2)

        plain, views = crisp(seen), [crisp(disk) for disk in self.disks]
        self.light = torch.zeros_like(seen)
        for c in range(3):
            rows = torch.stack([v[c].ravel() for v in views])
            amounts = torch.linalg.solve(rows @ rows.T, rows @ plain[c].ravel()).clamp(min=0)
            self.light[c] = sum(amount * point for amount, point in zip(amounts, self.points))
        self.disks = self.points = None

    def collect(self, x, gain):
        """Move light that gathered near the reflections out of the picture."""
        around = smooth(x * (1 - self.near), 3) / smooth((1 - self.near)[None], 3).clamp(min=1e-3)
        extra = self.near * (x - around)
        self.light = (self.light + extra / gain).clamp(min=0)
        return x - extra

    def spread(self):
        return self.optics.forward(self.light)

    def dots(self):
        """Place and light of each. Their exact shape is lost."""
        (xx, yy), found = self.grid, []
        for own in self.own:
            light = self.light * own
            whole = light.sum().clamp(min=1e-6)
            found.append((float((light * xx).sum() / whole), float((light * yy).sum() / whole),
                          light.sum((1, 2)).numpy()))
        return found


class USRNet(Network):
    """The image-cleaning network of USRNet (Zhang, Van Gool, Timofte). It was not trained on faces in particular."""

    SAMPLE = (4, 64, 64)

    def __init__(self, path, device="cpu"):
        self.device = device
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.steps = [(weights[f"h.mlp.{i}.weight"][:, :, 0, 0], weights[f"h.mlp.{i}.bias"]) for i in (0, 2, 4)]
        self.weights = {k[2:]: v for k, v in weights.items() if k.startswith("p.")}
        self.build()

    def build(self):
        torch.set_num_threads(4)

    def schedule(self, noise):
        """Learned prior strength and cleaning level for each of the eight passes."""
        x = torch.tensor([noise, 1.0])
        for i, (weight, bias) in enumerate(self.steps):
            x = weight @ x + bias
            x = torch.relu(x) if i < 2 else F.softplus(x) + 1e-6
        return [(float(a), float(b)) for a, b in zip(x[:8], x[8:])]

    def conv(self, x, name, stride=1):
        weight = self.weights[name + ".weight"]
        return F.conv2d(x, weight, stride=stride, padding=weight.shape[-1] // 2 if stride == 1 else 0)

    def up(self, x, name):
        return F.conv_transpose2d(x, self.weights[name + ".weight"], stride=2)

    def add(self, x, skip):
        return x + skip

    def fork(self, x):
        return x, x

    def relu(self, x):
        return F.relu(x)

    def block(self, x, name):
        x, skip = self.fork(x)
        return self.add(self.conv(self.relu(self.conv(x, name + ".res.0")), name + ".res.2"), skip)

    def network(self, x):
        x, skips = self.conv(x, "m_head"), []
        for level in (1, 2, 3):
            x, skip = self.fork(x)
            skips.append(skip)
            for i in range(2):
                x = self.block(x, f"m_down{level}.{i}")
            x = self.conv(x, f"m_down{level}.2", stride=2)
        x, skip = self.fork(x)
        skips.append(skip)
        for i in range(2):
            x = self.block(x, f"m_body.{i}")
        for level in (3, 2, 1):
            x = self.up(self.add(x, skips.pop()), f"m_up{level}.0")
            for i in (1, 2):
                x = self.block(x, f"m_up{level}.{i}")
        return self.conv(self.add(x, skips.pop()), "m_tail")

    @torch.inference_mode()
    def predict(self, planes):
        x = tensor(planes)[None]
        if self.device == "cpu":
            x = x.to(memory_format=torch.channels_last)  # Faster there.
        return self.infer(x)[0].numpy()

    def __call__(self, image, level):
        h, w = image.shape[-2:]
        planes = np.concatenate([image.numpy(), np.full((1, h, w), level, np.float32)])
        planes = np.pad(planes, ((0, 0), (0, -h % 8), (0, -w % 8)), mode="edge")
        _, height, width = planes.shape
        count = int(np.ceil(height * width / STRIP))
        rows = 8 * int(np.ceil(height / count / 8))
        size = min(height, rows + 2 * REACH) if count > 1 else height
        result = np.empty((3, height, width), np.float32)
        for top in range(0, height, rows):
            start = min(max(top - REACH, 0), height - size)
            part = self.predict(planes[:, start:start + size])
            result[:, top:top + rows] = part[:, top - start:top - start + rows]
        if not np.isfinite(result).all():
            raise Review("Non-finite restoration result.")
        return tensor(result[:, :h, :w])


def steepness(image, radius):
    """Change over one blur radius, for an image of 8-bit levels with color last."""
    image = cv.GaussianBlur(np.ascontiguousarray(image, np.float32), (0, 0), radius / 9.5)
    across, down = (cv.Sobel(image, cv.CV_32F, *way, scale=radius / 8) for way in ((1, 0), (0, 1)))
    return np.sqrt((across ** 2 + down ** 2).mean(2))


class Ties:
    """Pull neighboring pixels together, except across the edges of this picture."""

    def __init__(self, picture, radius):
        self.pull = CALM * radius ** 2
        image = 255 * picture.clamp(0, 1.2).permute(1, 2, 0).numpy()
        loose = 1 / (1 + (steepness(image, radius) / STEEP) ** 4)
        self.across = tensor(np.minimum(loose[:, 1:], loose[:, :-1]))
        self.down = tensor(np.minimum(loose[1:], loose[:-1]))

    def __call__(self, x):
        pull = torch.zeros_like(x)
        step = self.across * (x[..., 1:] - x[..., :-1])
        pull[..., 1:] += step
        pull[..., :-1] -= step
        step = self.down * (x[..., 1:, :] - x[..., :-1, :])
        pull[..., 1:, :] += step
        pull[..., :-1, :] -= step
        return self.pull * pull

    def power(self, size):
        """Strength at each frequency where there are no edges."""
        down, across = (torch.cos(2 * np.pi * f) for f in (torch.fft.fftfreq(size[0]), torch.fft.rfftfreq(size[1])))
        return self.pull * (4 - 2 * down[:, None] - 2 * across)


def solve(light, optics, tone, network, noise=5 / 255, trust=None, clipped=None, sparks=None, steps=16, passes=None,
          calm=None):
    """Alternate between matching the photo through the lens and cleaning the picture.

    trust: 0..1 weight of each photo pixel. clipped: overexposed samples. sparks: reflections to
    keep out of the picture. Their light is measured along the way. passes: stop early, for a rough picture.
    calm: the blur radius, to return a second picture too. A disk erases some patterns completely, so nothing
    in the photo contradicts false ones. In the second picture, surfaces without edges stay smooth.
    """
    seen = whole = optics.place(light)
    if sparks is not None:
        sparks.measure(whole)
        seen = whole - sparks.spread()
    # Straighten the tone curve around the local brightness: blur stays linear, noise stays even.
    level = smooth(seen, 20).clamp(min=0.02, max=1)
    gain = tone.slope(level)
    base = tone.encode(level) - gain * level
    # No lens matches its model exactly. Beside a bright area even 1% of its light outshines a dark
    # one, so trust the photo less where the light differs a lot within reach of the blur.
    reach = optics.pad / 1.3
    contrast = (smooth(seen ** 2, reach) - smooth(seen, reach) ** 2).clamp(min=0)
    plain = 1 / (1 / gain ** 2 + (DOUBT / noise) ** 2 * contrast)
    trust = np.ones(optics.shape, np.float32) if trust is None else trust
    weight = plain * optics.place(trust, cv.BORDER_CONSTANT).clamp(min=1e-3)
    lost = None if clipped is None else optics.place(clipped.astype(np.float32), cv.BORDER_CONSTANT) > 0
    if lost is not None:
        # The photo says nothing about light that only reached overexposed samples. Assume white.
        unseen = lost & (optics.adjoint((~lost).float()) < 0.02)

    def refine(x, clean, seen, strength, cleaning, ties=None):
        target = seen + optics.forward(base / gain)
        trusted, power = weight, optics.power + max(strength, 0.01)
        if lost is not None:
            trusted = torch.where(lost & (optics.forward((x - base) / gain) > seen), LOST * weight, weight)
        if ties is not None:
            power = power + 0.5 * ties.power(optics.size)

        def normal(v):
            total = optics.adjoint(trusted * optics.forward(v / gain)) / gain + strength * v
            return total if ties is None else total + ties(v)

        def precondition(r):
            return torch.fft.irfft2(torch.fft.rfft2(r) / power, optics.size)

        residual = optics.adjoint(trusted * target) / gain + strength * clean - normal(x)
        step = precondition(residual)
        direction, energy = step, (residual * step).sum()
        for _ in range(steps):
            applied = normal(direction)
            length = energy / (direction * applied).sum()
            x = x + length * direction
            residual = residual - length * applied
            step = precondition(residual)
            fresh = (residual * step).sum()
            if fresh < 1e-12:
                break
            direction = step + fresh / energy * direction
            energy = fresh

        if sparks is not None:
            x = sparks.collect(x, gain)
            seen = whole - sparks.spread()
        # Show the network a darker picture, so that it also cleans light somewhat beyond white.
        # Set even brighter light aside and add it back.
        over = (x - 1 / DIM).clamp(min=0)
        over = over * (over > cleaning)
        clean = network(DIM * (x - over), DIM * cleaning) / DIM + over
        clean = torch.maximum(clean, base)
        if lost is not None:
            clean = torch.where(unseen, torch.maximum(clean, base + gain), clean)
        return x, clean, seen

    turns = network.schedule(noise)[:passes]
    start = base + gain * seen
    state = start, start, seen
    if calm:
        # The first half places the edges. Both pictures share it.
        half = len(turns) // 2
        for turn in turns[:half]:
            state = refine(*state, *turn)
        shared, reflected, turns = state, sparks and sparks.light, turns[half:]
        for turn in turns:
            state = refine(*state, *turn, Ties(state[1], calm))
        calmer, state = (state[1] - base) / gain, shared
        if sparks:
            sparks.light = reflected
    for turn in turns:
        state = refine(*state, *turn)
    clean = (state[1] - base) / gain
    return (clean, calmer) if calm else clean
