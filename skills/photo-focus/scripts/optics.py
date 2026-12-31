"""Adaptive tone curves and foreground-excluding lens blur. Images are sRGB."""

import cv2 as cv
import numpy as np


class Review(ValueError):
    """Do not deliver an edit without a better selection or source. advice: which option of a script can help."""

    def __init__(self, cause, advice=""):
        super().__init__(f"{cause} {advice}".rstrip())
        self.cause = cause


def color_rules(picture, mask, average, softness):
    """Around every pixel, describe a mask as a linear function of color (guided filter by He, Sun and Tang).

    average is the blur that sets the neighborhood. Edges weaker than softness hardly count.
    Returns the slopes for red, green and blue, and the offset.
    """
    mean, share = average(picture), average(mask)
    edge = (share > 0.001) & (share < 0.999)  # Everywhere else the mask does not change.
    spread = np.empty((np.count_nonzero(edge), 3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            product = average(picture[..., i] * picture[..., j]) - mean[..., i] * mean[..., j]
            spread[:, i, j] = spread[:, j, i] = product[edge]
        spread[:, i, i] += softness ** 2
    shared = (average(picture * mask[..., None]) - mean * share[..., None])[edge]
    rules = np.zeros((*mask.shape, 4), np.float32)
    rules[edge, :3] = np.linalg.solve(spread, shared[..., None])[..., 0]
    rules[..., 3] = share - (rules[..., :3] * mean).sum(axis=2)
    return average(rules)


def apply_rules(rules, picture):
    return (rules[..., :3] * picture).sum(axis=2) + rules[..., 3]


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def gray(rgb):
    return cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32, copy=False)


def blur(x, sigma):
    return cv.GaussianBlur(x, (0, 0), sigma)


def byte(x):
    return np.rint(np.clip(x, 0, 255)).astype(np.uint8)


def disk(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * round(radius) + 1,) * 2)


def fit(image, limit):
    h, w = image.shape[:2]
    scale = limit / max(h, w)
    if scale >= 1:
        return image
    return cv.resize(image, (round(w * scale), round(h * scale)), interpolation=cv.INTER_AREA)


def curves(rgb):
    y = gray(fit(rgb, 1024))
    mid, lights, peak = np.percentile(y, (50, 90, 99.5))
    over = smooth(124, 181, mid) * (0.5 + 0.5 * smooth(201, 241, lights))
    under = smooth(108, 49, mid) * smooth(225, 148, lights)
    highlights = smooth(227, 254, peak)
    x = np.arange(256, dtype=np.float32)
    knots = [0, 10, 20, 36, 62, 90, 120, 150, 180, 205, 222, 233, 242, 249, 255]

    # The original bright-room curves are the upper limit, not a preset for all light.
    def table(reference, shoulder):
        target = np.interp(x, knots, reference)
        out = x + over * (target - x)
        out += under * 18 * smooth(0, 70, x) * smooth(245, 100, x)
        out -= (1 - over) * highlights * shoulder * smooth(180, 255, x)
        return byte(out)

    subject = table([4, 9, 16, 27, 46, 66, 90, 117, 146, 172, 191, 205, 218, 230, 240], 5)
    room = table([6, 11, 17, 29, 48, 67, 90, 115, 144, 170, 188, 202, 214, 226, 235], 8)
    return subject, room


def aperture(plane, size):
    radius = 0.933 * size
    n = int(np.ceil(radius + 0.5))
    y, x = np.ogrid[-n:n + 1, -n:n + 1]
    disk = np.clip(radius + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32)
    return blur(cv.filter2D(plane, -1, disk / disk.sum()), max(0.42, 0.175 * size))


def background(rgb, mask, depth, table):
    small = fit(rgb, 3360)
    h, w = small.shape[:2]
    size = (w, h)
    alpha = cv.resize(mask, size, interpolation=cv.INTER_AREA)
    alpha = cv.dilate(alpha, np.ones((3, 3), np.uint8))
    weight = smooth(40, 1, alpha.astype(np.float32))
    graded = cv.LUT(small, table).astype(np.float32)
    lum = gray(graded)
    graded += 0.075 * (lum[..., None] - graded)
    scale = max(0.15, max(w, h) / 3360)
    lights = smooth(190, 245, lum) * smooth(22, 106, lum - blur(lum, 6 * scale))
    weight *= 1 + 0.29 * lights
    # Convolve light and coverage together. No subject color enters the blur.
    light = graded ** 2 * (1 + 0.9 * lights[..., None])
    plane = np.dstack((light * weight[..., None], weight))
    distance = cv.resize(depth, size, interpolation=cv.INTER_LINEAR)
    width = (4.55 + 11.25 * distance)[..., None]
    previous = None
    for level in (15.8, 12.0, 9.8, 7.5, 4.55):
        filtered = aperture(plane, level * scale)
        coverage = filtered[..., 3:]
        layer = filtered[..., :3] / np.maximum(coverage, 1e-5)
        light += smooth(0.002, 0.065, coverage) * (layer - light)
        if previous is None:
            mix = light.copy()
        else:
            fraction = np.clip((previous - width) / (previous - level), 0, 1)
            mix += fraction * (light - mix)
        previous = level
    room = np.sqrt(np.maximum(mix, 0))
    peak = room.max(axis=2)
    knee = np.minimum(peak, 223) + 28 * np.tanh(np.maximum(peak - 223, 0) / 28)
    room *= (knee / np.maximum(peak, 0.001))[..., None]
    return cv.resize(byte(room), (rgb.shape[1], rgb.shape[0]), interpolation=cv.INTER_CUBIC)


def composite(subject, room, mask):
    for start in range(0, len(mask), 256):
        rows = slice(start, start + 256)
        alpha = mask[rows, :, None].astype(np.float32) / 255
        room[rows] = byte(subject[rows] * alpha + room[rows] * (1 - alpha))
    return room
