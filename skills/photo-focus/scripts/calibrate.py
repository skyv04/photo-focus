"""Measure how a photo was defocused, using only that photo."""

import cv2 as cv
import numpy as np
import torch

from defocus import Lens, Optics, Tone, fast_size, solve, tensor
from optics import Review
from optics import smooth as ramp


LUMA = np.float32((0.299, 0.587, 0.114))


class View:
    """A region of the photo at a working scale. Regions are x0, y0, x1, y1 in photo pixels."""

    def __init__(self, rgb, region, scale, most=1.0):
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in region)
        self.region = x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        self.width, self.height = w, h
        self.scale = min(most, scale)
        self.size = tuple(max(8, round(n * self.scale)) for n in (x1 - x0, y1 - y0))
        self.shape = self.size[::-1]
        self.crop = rgb[y0:y1, x0:x1]
        clipped = (self.crop >= 250).astype(np.float32)
        self.clipped = cv.resize(clipped, self.size, interpolation=cv.INTER_AREA) > 0

    def light(self, tone):
        return tone.resize(self.crop, self.size)

    def sample(self, plane):
        """Resample a plane that covers the whole photo, at any resolution, to working pixels."""
        x0, y0, x1, y1 = self.region
        k = plane.shape[1] / self.width
        sx, sy = k * (x1 - x0) / self.size[0], k * (y1 - y0) / self.size[1]
        move = np.float32([[sx, 0, k * x0 + (sx - 1) / 2], [0, sy, k * y0 + (sy - 1) / 2]])
        return cv.warpAffine(np.asarray(plane, np.float32), move, self.size,
                             flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE)

    def place(self, x, y):
        """Photo position to working position. photo() is the inverse."""
        x0, y0, x1, y1 = self.region
        return (x + 0.5 - x0) * self.size[0] / (x1 - x0) - 0.5, (y + 0.5 - y0) * self.size[1] / (y1 - y0) - 0.5

    def photo(self, x, y):
        x0, y0, x1, y1 = self.region
        return (x + 0.5) * (x1 - x0) / self.size[0] - 0.5 + x0, (y + 0.5) * (y1 - y0) / self.size[1] - 0.5 + y0

    def locate(self, box):
        x, y, w, h = box
        x0, y0 = self.region[:2]
        return tuple(v * self.scale for v in (x - x0, y - y0, w, h))


def shrink(mask, radius):
    """Erode, but keep the subject where it leaves the frame."""
    n = int(np.ceil(radius))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    padded = cv.copyMakeBorder(mask.astype(np.uint8), n, n, n, n, cv.BORDER_REPLICATE)
    return cv.erode(padded, kernel)[n:n + mask.shape[0], n:n + mask.shape[1]] > 0


def grow(mask, radius):
    return ~shrink(~mask.astype(bool), radius)


def middle(box, scale):
    """The middle of the face on a plane of this scale."""
    x, y, w, h = (v * scale for v in box)
    return np.s_[int(y + 0.25 * h):int(y + 0.8 * h), int(x + 0.2 * w):int(x + 0.8 * w)]


def outline(depth, box, width):
    """Grow the subject from its face without crossing a jump in depth. Also find nearer objects."""
    x, y, w, h = (v * depth.shape[1] / width for v in box)
    core = middle(box, depth.shape[1] / width)
    near = np.s_[max(int(y - 0.5 * h), 0):int(y + h), max(int(x - 0.8 * w), 0):int(x + 1.8 * w)]
    face = float(np.median(depth[core]))
    behind = float(np.percentile(depth[near], 12))
    gap = face - behind
    if gap < 0.02 * float(np.ptp(depth)):
        raise Review("The subject does not stand out from the background.")
    limit = (face + behind) / 2
    jump = cv.morphologyEx(depth, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    free = ((depth > limit) & (jump < 0.12 * gap)).astype(np.uint8)
    count, labels = cv.connectedComponents(free, connectivity=4)
    votes = np.bincount(labels[core].ravel(), minlength=count)
    votes[0] = 0
    if not votes.any():
        raise Review("No clear subject outline around the face.")
    subject = cv.dilate((labels == votes.argmax()).astype(np.uint8), np.ones((5, 5), np.uint8))
    subject &= (depth > limit).astype(np.uint8)
    edges, _ = cv.findContours(subject, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    filled = np.zeros_like(subject)
    cv.drawContours(filled, [max(edges, key=cv.contourArea)], -1, 1, -1)
    # Beyond a jump, or so much closer that the blur measured on the face no longer applies.
    nearer = ((subject == 0) & (depth > face + 0.6 * gap)) | (depth > face + 2.5 * gap)
    nearer = cv.morphologyEx(nearer.astype(np.uint8), cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv.connectedComponentsWithStats(nearer)
    large = stats[:, cv.CC_STAT_AREA] > (0.15 * w) ** 2
    large[0] = False
    nearer = large[labels]
    return (filled > 0) & ~nearer, nearer


def align(mask, picture, radius):
    """Move a rough outline to the edges of a picture, by making it a linear function of color in every
    neighborhood (guided filter by He, Sun and Tang)."""
    h, w = mask.shape
    least, most = shrink(mask, radius), grow(mask, radius)
    for sigma in (1.2 * radius, 0.6 * radius):
        def local(planes):
            return cv.GaussianBlur(planes, (0, 0), sigma)

        goal = mask.astype(np.float32)
        mean, share = local(picture), local(goal)
        pairs = local((picture[..., None] * picture[..., None, :]).reshape(h, w, 9)).reshape(h, w, 3, 3)
        pairs = pairs - mean[..., None] * mean[..., None, :] + 12 ** 2 * np.eye(3, dtype=np.float32)
        shared = local(picture * goal[..., None]) - mean * share[..., None]
        slope = np.linalg.solve(pairs, shared[..., None])[..., 0]
        mask = (local(slope) * picture).sum(2) + local(share - (slope * mean).sum(2)) > 0.5
    return (mask | least) & most


def region(subject, box, radius, shape):
    """The part of the photo to restore: the subject near its face, with room for its blur."""
    h, w = shape[:2]
    k = subject.shape[1] / w
    ys, xs = np.nonzero(subject)
    x, y, fw, fh = box
    room = 1.3 * radius
    return (max(xs.min() / k - room, x - 1.6 * fw, 0), max(ys.min() / k - room, y - 1.2 * fh, 0),
            min(xs.max() / k + room, x + 2.6 * fw, w), min(ys.max() / k + room, y + 3.4 * fh, h))


def grain(view, radius):
    """The photo's brightness, and the local power of detail that is too fine to have passed the blur."""
    def fine(plane):
        return cv.GaussianBlur(plane, (0, 0), 0.05 * radius) - cv.GaussianBlur(plane, (0, 0), 0.11 * radius)

    shown = cv.resize(view.crop, view.size, interpolation=cv.INTER_AREA).astype(np.float32) @ LUMA
    dot = np.zeros((65, 65), np.float32)
    dot[32, 32] = 1
    return shown, cv.GaussianBlur(fine(shown) ** 2, (0, 0), radius) / (fine(dot) ** 2).sum()


def crispness(view, radius, inside):
    """How far detail that the blur would have erased exceeds what noise explains. Above 4, something is in focus.

    Noise is even. Beside strong contrast a little detail passes, and a reflection leaves the rim of its disk.
    """
    def local(plane):
        return cv.GaussianBlur(plane, (0, 0), 1.5 * radius)

    shown, power = grain(view, radius)
    leak = 0.06 ** 2 * (local(shown * shown) - local(shown) ** 2)
    return power / (np.median(power[inside]) + leak)


def unfocused(rgb, region, depth, box, subject, nearer, size):
    """Take things in focus off the subject, such as a neighbor or the background beside a neck."""
    view = View(rgb, region, 8 / size)
    radius = size * view.scale
    inside = (view.sample(subject) > 0.5) & (view.sample(nearer) < 0.5)
    sharp = crispness(view, radius, inside) > 4
    sharp = grow(shrink(sharp, 2.2 * radius), 2.2 * radius)
    if sharp.sum() < 20 * radius ** 2:
        return subject
    k = subject.shape[1] / view.width
    x0, y0, x1, y1 = (int(round(k * v)) for v in view.region)
    marked = np.zeros(subject.shape, bool)
    marked[y0:y1, x0:x1] = cv.resize(sharp.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv.INTER_NEAREST) > 0
    rest, core = subject & ~marked, middle(box, k)
    # The rest of a neighbor, such as smooth skin, lies at the same distance as the parts with detail.
    face, (low, focus, high) = np.median(depth[core]), np.percentile(depth[marked], (25, 50, 75))
    if high - low < 0.5 * abs(face - focus):
        rest &= (depth - focus) / (face - focus) > 0.25
    count, parts = cv.connectedComponents(rest.astype(np.uint8))
    votes = np.bincount(parts[core].ravel(), minlength=count)
    votes[0] = 0
    return (parts == votes.argmax()) & rest


def backdrop(rgb, region, subject, nearer, size):
    """How sharp the background is beside the subject, and how far outside the estimate the true outline lies.

    A blurred subject hides a sharp background gradually. At its true outline it covers half of
    it, so the fine detail there has half the strength that it has farther out.
    """
    view = View(rgb, region, 8 / size)
    radius = size * view.scale
    shown = cv.resize(view.crop, view.size, interpolation=cv.INTER_AREA).astype(np.float32)
    inside = view.sample(subject) > 0.5
    free = ~grow(view.sample(nearer) > 0.5, radius)
    edge = cv.distanceTransform((~inside).astype(np.uint8), cv.DIST_L2, 5)
    beside = (free & (edge > 1.1 * radius) & (edge < 6 * radius)).astype(np.float32)
    if beside.sum() < 20 * radius ** 2:
        return 0.0, 0.0

    def local(plane):
        return cv.GaussianBlur(plane * beside, (0, 0), 1.25 * radius) / (share + 1e-3)

    gray = shown @ LUMA
    levels = [cv.GaussianBlur(gray, (0, 0), s) for s in (1.3, 2.6, 3, 9)]
    share = cv.GaussianBlur(beside, (0, 0), 1.25 * radius)
    ratio = np.sqrt(local((levels[0] - levels[1]) ** 2) / (local((levels[2] - levels[3]) ** 2) + 1))
    sharpness = float(np.median(ratio[(beside > 0) & (share > 0.4)]))

    fine = ((shown - cv.GaussianBlur(shown, (0, 0), 1.3)) ** 2).mean(2)
    floor = np.median(fine[inside & free])
    steps = np.arange(-0.1, 3.0, 0.1)
    bands = [free & ~inside & (edge > radius * s) & (edge <= radius * (s + 0.1)) for s in steps]
    strength = np.array([max(fine[b].mean() - floor, 0) if b.sum() > 30 else np.nan for b in bands])
    strength = np.sqrt(strength / max(np.nanmean(strength[-10:]), 1e-6))
    reached = np.flatnonzero(strength > 0.5)
    shift = steps[reached[0]] + 0.05 if len(reached) else 0.0
    return sharpness, float(np.clip(shift, 0.3, 1.0)) * size


def scan(view, sizes, tone, network, trust, area):
    """Solve for each blur size and compare the re-blurred picture with the photo, per color and in 8-bit levels."""
    light, found = view.light(tone), []
    shown = tone.encode(light).numpy()
    for size in sizes:
        optics = Optics(Lens(), np.full(view.shape, size, np.float32))
        sharp = solve(light, optics, tone, network, trust=trust, clipped=view.clipped, steps=10)
        again = tone.encode(optics.crop(optics.forward(sharp))).numpy().transpose(1, 2, 0)
        found.append(255 * np.sqrt(((shown - again)[area] ** 2).mean(0)))
    return np.array(found)


def dip(sizes, mismatch):
    """The largest size that still explains the photo, and how clearly it stands out.

    Too small a size mostly fits, because a softer picture explains the rest. Too large a size
    cannot: it would have erased detail that the photo still shows. The true size is the last
    dip before that rise, and fits about as well as the small ones.
    """
    enough = 2 * mismatch.min()
    for i in range(len(mismatch) - 3, 0, -1):
        here = mismatch[i]
        rises = (mismatch[i + 2:] > 1.1 * here).all() and (mismatch[i + 3:] > 1.3 * here).all()
        if here > min(mismatch[i - 1], mismatch[i + 1], enough) or not rises or mismatch[-1] < 1.3 * here:
            continue
        x, y = np.log(sizes[i - 1:i + 2]), mismatch[i - 1:i + 2] ** 2
        bend = (y[0] - y[1]) + (y[2] - y[1])
        step = x[1] - x[0]
        size = float(np.exp(x[1] + step * np.clip(0.5 * (y[0] - y[2]) / max(bend, 1e-9), -0.5, 0.5)))
        return size, float(mismatch[max(i - 5, 0):i].max() / here)
    return None, 0.0


def face_view(rgb, box, subject, width, margin):
    """The face at a fixed width, and the part of it that no background light can reach."""
    x, y, w, h = box
    view = View(rgb, (x - 0.35 * w, y - 0.3 * h, x + 1.35 * w, y + 1.15 * h), width / w)
    inner = shrink(view.sample(subject) > 0.5, margin * w * view.scale)
    fx, fy, fw, fh = view.locate(box)
    area = np.zeros(view.shape, bool)
    area[int(fy + 0.05 * fh):int(fy + 0.97 * fh), int(fx + 0.03 * fw):int(fx + 0.97 * fw)] = True
    return view, inner.astype(np.float32), area & inner & ~view.clipped.any(2)


def face_size(rgb, box, subject, tone, network):
    """Blur radius on the face in photo pixels, from a search over a wide range, then a closer look for less blur."""
    for width, smallest, count in ((72, 1.25, 19), (144, 1.75, 11)):
        view, trust, area = face_view(rgb, box, subject, width, 0.11)
        sizes = smallest * 1.12 ** np.arange(count)
        found = scan(view, sizes, tone, network, trust, area)
        size, clear = max((dip(sizes, found[:, c]) for c in (1, 2)), key=lambda g: g[1])
        if size is not None and clear >= 1.03:
            return size / view.scale
    raise Review("No clear blur size. The face is not evenly out of focus, or only slightly.")


def valley(positions, costs):
    """The lowest point of a curve sampled at even steps."""
    i = int(np.clip(np.argmin(costs), 1, len(costs) - 2))
    a, b, c = costs[i - 1:i + 2]
    step = positions[1] - positions[0]
    return float(positions[i] + step * np.clip(0.5 * (a - c) / max(a + c - 2 * b, 1e-9), -0.5, 0.5))


def ring(radius, width=0.05):
    """A filter that answers to the crisp rim of a bright disk, not to soft shading."""
    n = int(np.ceil(1.5 * radius)) + 1
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    r, total = np.hypot(x, y) / radius, 0
    for place, amount in ((-3.6, -0.5), (-1.2, 1.5), (1.2, -1.5), (3.6, 0.5)):
        band = np.exp(-0.5 * ((r - 1) / width - place) ** 2)
        total = total + amount * band / band.sum()
    return total.astype(np.float32)


ANGLES = 2 * np.pi * (np.arange(64) + 0.5) / 64
REACH = np.linspace(0.55, 1.45, 121)


def rim(plane, x, y, radius):
    """How steeply light falls outward around a point, for each angle and share of the radius."""
    r = radius * REACH
    rays = cv.remap(plane, np.float32(x + np.outer(np.cos(ANGLES), r)), np.float32(y + np.outer(np.sin(ANGLES), r)),
                    cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    fall = -np.gradient(cv.GaussianBlur(rays, (0, 0), sigmaX=3, sigmaY=1), r, axis=1)
    return fall - cv.GaussianBlur(fall, (0, 0), sigmaX=22, sigmaY=0.01)


def circle(plane, x, y, radius):
    """Fit a circle to a rim: its place and radius, the height of the step, and how real it looks."""
    fall, rows = rim(plane, x, y, radius), np.arange(len(ANGLES))

    def along(circles):
        r, dx, dy = (v[:, None] for v in np.asarray(circles, float).T)
        place = (r + dx * np.cos(ANGLES) + dy * np.sin(ANGLES) - REACH[0]) / (REACH[1] - REACH[0])
        i = np.clip(place.astype(int), 0, len(REACH) - 2)
        t = np.clip(place - i, 0, 1)
        return fall[rows, i] * (1 - t) + fall[rows, i + 1] * t

    best, cap = np.array([1.0, 0, 0]), np.inf
    moves = np.stack(np.meshgrid(*[[0, -1, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    for step in (0.03, 0.012, 0.005, 0.002, 0.001):
        for _ in range(8):
            tries = best + step * moves
            tries = tries[(np.abs(tries - (1, 0, 0)) < (0.09, 0.12, 0.12)).all(1)]
            i = np.minimum(along(tries), cap).mean(1).argmax()
            best = tries[i]
            if i == 0:
                break
        cap = 2 * max(np.median(along([best])), 1e-9)
    found = np.minimum(along([best]), cap)
    complete = (found > 0.35 * np.median(found)).mean() if np.median(found) > 0 else 0
    others = [best * (f, 1, 1) for f in (0.7, 0.76, 0.82, 0.88, 1.12, 1.18, 1.24, 1.3)]
    others = np.minimum(along(others), cap).mean(1).max() / max(found.mean(), 1e-9)
    return x + radius * best[1], y + radius * best[2], radius * best[0], 0.1 * radius * found.mean(), complete, others


def catchlights(rgb, box, subject, size, tone):
    """Read the lens from tiny bright reflections, such as those in the eyes.

    Out of focus, each one spreads into a disk: a direct picture of the blur at that place.
    Returns x, y and green radius of each in photo pixels, the same for softer ones beside them, which
    say little about the lens, and the radius of each color.
    """
    x, y, w, h = box
    view = View(rgb, (x - 0.1 * w, y - 0.05 * h, x + 1.1 * w, y + 1.05 * h), 24 / size, most=6)
    light, radius = view.light(tone), size * view.scale
    gray = light.mean(2)
    shown = 255 * tone.slope(cv.GaussianBlur(gray, (0, 0), 0.5 * radius)).numpy()
    answer = cv.filter2D(gray, -1, ring(radius)) * shown
    peaks = (cv.dilate(answer, np.ones((9, 9))) == answer) & (answer > 1) & (view.sample(subject) > 0.5)
    found, softer, rims = [], [], np.zeros((3, len(REACH)))
    for i, j in sorted(np.argwhere(peaks).tolist(), key=lambda p: -answer[p[0], p[1]])[:24]:
        px, py, r, step, complete, others = circle(gray, j, i, radius)
        new = all(np.hypot(px - a, py - b) > 0.1 * radius for a, b, _ in found)
        height = step * shown[i, j]
        # In small photos a rim is faint and wide, but only a real one is complete.
        if new and (complete > 0.9 and height > 2 and others < 0.6 or
                    complete > 0.98 and height > 1.5 and others < 0.85):
            found.append((px, py, r))
            for c in range(3):
                fall = rim(light[..., c], px, py, r)
                rims[c] += np.minimum(fall, 3 * np.maximum(np.median(fall, 0), 1e-9)).mean(0)
        elif new and complete > 0.65 and height > 1.2 and others < 0.6:
            softer.append((px, py))
    if not found:
        return [], [], None
    middles = []
    for fall in rims:
        near = np.abs(REACH - REACH[10 + fall[10:-10].argmax()]) < 0.15
        middles.append(np.average(REACH[near], weights=np.maximum(fall[near] - max(fall[near][[0, -1]].min(), 0), 0)))
    red, green, blue = middles
    beside = []
    for px, py in softer:
        away, r = min((np.hypot(px - a, py - b), r) for a, b, r in found)
        if 0.1 * radius < away < radius:
            beside.append((px, py, r))
    points, others = ([(*view.photo(px, py), r * green / view.scale) for px, py, r in group]
                      for group in (found, beside))
    return points, others, tuple(np.clip((red / green, 1, blue / green), 0.86, 1.1).tolist())


def around(view, points):
    """Distance from each reflection at every working pixel, in blur radii."""
    yy, xx = np.mgrid[:view.shape[0], :view.shape[1]].astype(np.float32)
    for px, py, size in points:
        x, y = view.place(px, py)
        yield size * view.scale, np.hypot(xx - x, yy - y) / (size * view.scale)


def holes(view, inside, points, radius):
    """Small gaps in the subject, such as between hair and neck, through which a sharp background shows."""
    crisp = np.where(shrink(inside, radius), crispness(view, radius, inside), 0)
    for _, distance in around(view, points):
        crisp[distance < 2.5] = 0
    parts = cv.connectedComponents((crisp > 4).astype(np.uint8))[1]
    return (parts > 0) & np.isin(parts, np.unique(parts[crisp > 10]))


RIM = 0.2  # Half width of the ring around each reflection's disk that is not trusted, in blur radii.


def guard(view, points, width=0.2):
    """How far to trust the photo near the rim of each reflection's disk. There the smallest error in
    the measured lens would come back as a ring."""
    trust = np.ones(view.shape, np.float32)
    for radius, distance in around(view, points):
        trust = np.minimum(trust, np.clip((np.abs(distance - 1) - width) * radius / 0.5, 0.02, 1))
    return trust


def believe(view, outline, nearer, radii, beyond):
    """How far to trust each photo pixel. Beyond the subject the blur is a different, unknown one."""
    radius = view.scale * radii.size
    clear = ~grow(view.sample(nearer) > 0.5, 0.75 * radius)
    return np.where(outline, 1, np.float32(beyond)) * clear * guard(view, radii.points, RIM)


class Gaps:
    """Read the blur from the detail that it erased completely.

    The spectrum of a blur disk drops to nothing at 0.61 / radius and recovers until 0.82 / radius. So
    wherever the photo has some texture, the place of that gap gives the radius. A wrong brightness
    curve mixes frequencies and fills the gap.
    """

    RADIUS, STRIDE = 8, 3
    SIZES = 0.05 * np.arange(-9, 10)  # Log sizes to try, relative to the first estimate.
    DISTANCES = 0.1 * np.arange(-15, 16)
    SHORT = 0.062  # The bands are wide, so the gap seems to lie at a smaller size. Found with simulated blur.

    def __init__(self, rgb, region, radii):
        self.view = view = View(rgb, region, self.RADIUS / radii.size)
        self.radius = view.scale * radii.size  # Smaller blur is not enlarged.
        self.places, power = [], grain(view, self.radius)[1]
        self.noise = float(np.median(power[view.sample(radii.subject) > 0.5]))
        for part, distance in zip(radii.parts, radii.distances):
            inside = ((view.sample(part) > 0.6) & ~view.clipped.any(2))[::self.STRIDE, ::self.STRIDE]
            distance = view.sample(distance)[::self.STRIDE, ::self.STRIDE][inside]
            self.places.append((inside, np.rint((distance - self.DISTANCES[0]) / 0.1).astype(int)))
        self.size = [fast_size(n + 8 * self.RADIUS) for n in view.shape]
        self.frequency = torch.hypot(torch.fft.fftfreq(self.size[0])[:, None], torch.fft.rfftfreq(self.size[1])[None])

    def depths(self, light, tone):
        """For each part of the subject, the depth of the gap for every size and distance, and the pixel counts."""
        level = cv.GaussianBlur(light, (0, 0), 1.75 * self.radius).clip(0.02, 1)
        shown = 255 * (tone.encode(level) + tone.slope(level) * tensor(light - level)).numpy()
        (h, w), pad = shown.shape, 4 * self.RADIUS
        shown = cv.copyMakeBorder(shown, pad, self.size[0] - h - pad, pad, self.size[1] - w - pad, cv.BORDER_REFLECT_101)
        spectrum = torch.fft.rfft2(tensor(shown))

        def energy(center, width):
            band = torch.exp(-0.5 * ((self.frequency - center) / width) ** 2)
            band = torch.fft.irfft2(spectrum * band, self.size).numpy()
            strength = cv.GaussianBlur(band * band, (0, 0), 1.2 * self.radius)
            return strength[pad:pad + h:self.STRIDE, pad:pad + w:self.STRIDE] / (5 * np.pi * center * width) + 0.15

        # Detail fades with frequency, noise does not. Without this, noise alone would look like a gap.
        depth = np.log([(energy(0.61 / size, 0.07 / size) + 3.4 * self.noise) / energy(0.82 / size, 0.09 / size)
                        for size in self.radius * np.exp(self.SIZES)])
        # Edges and shading fill the gap to some degree. What counts is how one size differs from the others.
        depth = np.minimum(depth - depth.mean(0), 0)
        count, found = len(self.DISTANCES), []
        for inside, distance in self.places:
            counts = np.bincount(distance, minlength=count)
            found.append((np.stack([np.bincount(distance, d[inside], count) for d in depth]) / np.maximum(counts, 1), counts))
        return found

    def deepest(self, depths, counts, trends, expected):
        """The depth, trend and size of the deepest gap, for a size that changes evenly with distance."""
        sizes, last = 0.01 * np.arange(-30, 31), len(self.SIZES) - 1
        place = (sizes[:, None] + trends[:, None, None] * self.DISTANCES - self.SIZES[0]) / 0.05
        place = place.clip(0, last - 0.001)
        i, bins = place.astype(int), np.arange(len(self.DISTANCES))
        t, (a, b, c, d) = place - i, (depths[(i + n).clip(0, last), bins] for n in (-1, 0, 1, 2))
        # A smooth curve through the tried sizes. Straight lines would be lowest exactly at one of them.
        depth = b + t / 2 * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
        depth = (depth * counts).sum(2) / max(counts.sum(), 1)
        # Without texture there is no gap. Then stay with what is likely.
        depth = depth + 0.5 * trends[:, None] ** 2 + 0.5 * (sizes - expected) ** 2
        trend, size = np.unravel_index(depth.argmin(), depth.shape)
        return float(depth.min()), float(trends[trend]), valley(sizes, depth[trend])

    def read(self):
        """Return the camera's brightness curve, the trend and log size of each part, and the size of each color."""
        amounts, trends = 0.4 * np.arange(5), 0.01 * np.arange(-36, 37)
        found, totals = [], []
        for amount in amounts:
            tone = Tone(amount)
            expected, parts, total = -self.SHORT, [], 0
            for depths, counts in self.depths(self.view.light(tone) @ LUMA, tone):
                depth, trend, expected = self.deepest(depths, counts, trends, expected)
                parts.append((trend, expected + self.SHORT))
                total += depth * counts.sum()
            found.append(parts)
            totals.append(total)
        tone, parts = Tone(valley(amounts, totals)), found[int(np.argmin(totals))]
        light, trend = self.view.light(tone), np.array([parts[0][0]])
        colors = [self.deepest(*self.depths(light[..., c], tone)[0], trend, parts[0][1] - self.SHORT)[2] for c in range(3)]
        return tone, parts, np.exp(np.array(colors) - colors[1])


class SizeMap:
    """The blur radius anywhere on the subject, in photo pixels. Calling it with a view gives working pixels.

    Estimated depth is only consistent within one object. So the head and the body each get their
    own size and their own trend with depth.
    """

    LIMIT = 1.5

    def __init__(self, depth, box, subject, width, size):
        x, y, w, h = (v * depth.shape[1] / width for v in box)
        head = np.zeros(depth.shape, bool)
        head[:int(y + 1.05 * h), max(int(x - 0.35 * w), 0):int(x + 1.35 * w)] = True
        self.width, self.size, self.subject, self.points = width, size, subject, []
        self.parts = [subject & head]
        if (subject & ~head).sum() > 0.2 * w * h:
            self.parts.append(subject & ~head)
        self.share = cv.GaussianBlur(self.parts[0].astype(np.float32), (0, 0), 0.12 * h)
        if len(self.parts) > 1:
            self.share /= cv.GaussianBlur(subject.astype(np.float32), (0, 0), 0.12 * h) + 1e-6
        self.distances = []
        for part in self.parts:
            middle = np.median(depth[part])
            spread = max(float(np.percentile(np.abs(depth[part] - middle), 90)), 1e-6)
            self.distances.append(np.clip((depth - middle) / spread, -self.LIMIT, self.LIMIT).astype(np.float32))
        self.offsets, self.trends = [0.0] * len(self.parts), [0.0] * len(self.parts)

    def shape(self):
        """Log size relative to the head. Light from the subject's edge spreads beyond it, so extend it outward."""
        levels = [offset + trend * distance
                  for offset, trend, distance in zip(self.offsets, self.trends, self.distances)]
        level = levels[0] if len(levels) == 1 else self.share * levels[0] + (1 - self.share) * levels[1]
        _, labels = cv.distanceTransformWithLabels((~self.subject).astype(np.uint8), cv.DIST_L2, 5,
                                                   labelType=cv.DIST_LABEL_PIXEL)
        nearest = np.zeros(labels.max() + 1, np.float32)
        nearest[labels[self.subject]] = level[self.subject]
        return np.where(self.subject, level, cv.GaussianBlur(nearest[labels], (0, 0), 3)).astype(np.float32)

    def __call__(self, view):
        level, known, share = view.sample(self.shape()) + np.log(view.scale * self.size), 0, 1e-6
        for radius, distance in around(view, self.points):
            near = 1 - ramp(0.6, 1.6, distance)
            known, share = known + near * np.log(radius), share + near
        return np.exp(level + np.minimum(share, 1) * (known / share - level)).astype(np.float32)

    def adopt(self, parts, points):
        """Take over the trend and size of each part. Meet the sizes read from reflections halfway."""
        self.trends = [trend for trend, _ in parts]
        self.offsets = [size - parts[0][1] for _, size in parts]
        self.size *= float(np.exp(parts[0][1]))
        if points:
            level, k = self.shape(), self.subject.shape[1] / self.width
            size = np.mean([np.log(r) - level[int(y * k), int(x * k)] for x, y, r in points])
            self.size = float(np.sqrt(self.size * np.exp(size)))
            self.points = points
