"""Keep skin smooth. No lens matches its model exactly, and the difference leaves lines that look like wrinkles.

The calm picture of solve() has no such lines, but softer eyes and outlines. So use each where it is right."""

import cv2 as cv
import numpy as np

from calibrate import LUMA
from defocus import steepness
from optics import disk, smooth


def oval(shape, middle, along, width, height):
    """1 inside an ellipse with a soft rim. along: direction of its width. Half sizes in pixels."""
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    x, y = xx - middle[0], yy - middle[1]
    return smooth(1.25, 0.875, np.hypot((x * along[0] + y * along[1]) / width, (y * along[0] - x * along[1]) / height))


def features(shape, marks, width):
    """Eyes with brows, nostrils and mouth, for a face of this width."""
    left, right, nose, *corners = marks
    size, eyes, mouth = 0.45 * width, right - left, corners[1] - corners[0]
    along, wide = eyes / max(np.hypot(*eyes), 1e-3), max(np.hypot(*mouth), 1e-3)
    down = np.float32((-along[1], along[0]))
    ovals = [(nose + 0.1 * size * down, along, 0.3, 0.15),
             ((corners[0] + corners[1]) / 2 + 0.04 * size * down, mouth / wide, 0.62 * max(wide / size, 0.6), 0.23)]
    for eye, inward in ((left, along), (right, -along)):
        ovals += (eye, along, 0.33, 0.17), (eye + size * (0.04 * inward - 0.3 * down), along, 0.3, 0.09)
    return np.max([oval(shape, middle, way, size * w, size * h) for middle, way, w, h in ovals], 0)


def complexion(picture, box, marked, sigma):
    """0 to 1: how well each place matches the skin color of the face in this box."""
    logs = np.log(cv.GaussianBlur(picture.clip(0, 255), (0, 0), sigma) + 4)
    color = np.dstack((logs[..., 0] - logs[..., 1], logs[..., 2] - logs[..., 1], logs @ LUMA))
    x, y, w, h = box
    face = oval(marked.shape, (x + w / 2, y + 0.55 * h), (1, 0), 0.36 * w, 0.36 * h) > 0.5
    known = color[face & (marked < 0.05)]
    least = np.float32((0.02, 0.03, 0.12))  # Skin varies at least this much, mostly in brightness.
    near = np.ones(len(known), bool)
    for _ in range(4):  # Leave out hair, glasses and shadows.
        middle = np.median(known[near], 0)
        spread = np.maximum(1.48 * np.median(np.abs(known[near] - middle), 0), least)
        near = (np.abs(known - middle) < 3 * spread).all(1)
    apart = known[near] - middle
    inverse = np.linalg.inv(np.einsum("ni,nj->ij", apart, apart) / len(apart) + np.diag(least ** 2))
    away = color - middle
    return smooth(5.5, 4, np.sqrt(np.einsum("...i,...i", np.einsum("...i,ij", away, inverse), away)))


def distance(area):
    """How far each place inside this area is from its end, in pixels."""
    return cv.distanceTransform(area.astype(np.uint8), cv.DIST_L2, 5)


def invented(picture, photo, radius):
    """How far each place is more colored, for its brightness, than anything the photo shows within reach."""
    def tint(shown):
        bright = (shown @ LUMA)[..., None]
        return (shown - bright) / (bright + 8)

    own, seen, reach = tint(picture), tint(photo), disk(radius)
    return np.maximum(own - cv.dilate(seen, reach), cv.erode(seen, reach) - own).max(2).clip(0)


def stains(crisp, calm, photo, glare, radius):
    """0 to 1: where only the crisp picture has such colors, near overexposed areas. Thin lines are outlines."""
    more = invented(crisp, photo, radius) - invented(calm, photo, radius)
    found = (smooth(0, 0.5, glare) * smooth(0.08, 0.2, more)).astype(np.float32)
    return cv.dilate(cv.morphologyEx(found, cv.MORPH_OPEN, disk(0.13 * radius)), disk(0.35 * radius))


def large(area, least):
    """The connected parts of this area that have at least so many pixels."""
    _, labels, sizes, _ = cv.connectedComponentsWithStats(area.astype(np.uint8))
    enough = sizes[:, cv.CC_STAT_AREA] >= least
    enough[0] = False
    return enough[labels]


def shares(crisp, calm, box, marks, outline, stained, radius):
    """How much of the crisp picture to use in each place, for brightness and for color: all of it on eyes, brows,
    nostrils, mouth, whatever is not skin and near the end of the skin. For brightness, also along clear edges."""
    marked = np.zeros(crisp.shape[:2], np.float32) if marks is None else features(crisp.shape[:2], marks, box[2])
    skin, sharper = (complexion(picture, box, marked, 0.13 * radius) for picture in (calm, crisp))
    # The crisp picture shows better where the skin ends. But thin marks of another color are false if the calm one
    # shows plain skin there.
    skin = np.minimum(skin, cv.morphologyEx(sharper, cv.MORPH_CLOSE, disk(0.35 * radius)))
    true = 1 - cv.dilate(np.maximum(skin - sharper, 0).astype(np.float32), disk(0.1 * radius))
    inside, outside = distance(skin > 0.5) / radius, distance(skin <= 0.5) / radius
    edges = np.maximum(smooth(46, 68, steepness(calm.clip(0, 255), radius)),
                       smooth(148, 205, steepness(crisp.clip(0, 255), radius)))
    near, around = (cv.dilate(edges.astype(np.float32), disk(size * radius)) for size in (0.26, 0.5))
    color = np.maximum(1 - skin, true * smooth(1, 0.4, inside))
    bright = np.maximum(color, true * near)
    # False lines on the skin also fray the outline of the person, unless that is clear.
    border = (distance(outline) + distance(~outline)) / radius
    vague = smooth(1.6, 0.8, outside) * smooth(1, 0.5, border) * (1 - around)
    # Stains look like wounds at the end of the skin. Small areas of this color may be anything, such as print.
    beside = distance(~large(skin > 0.5, 0.25 * box[2] * box[3])) / radius
    vague = np.maximum(vague, smooth(1.6, 0.8, beside) * stained)
    return [cv.GaussianBlur(np.maximum(marked, np.minimum(share, 1 - vague)).astype(np.float32), (0, 0),
                            0.13 * radius)[..., None] for share in (bright, color)]


def mix(crisp, calm, bright, color):
    """Take brightness and color from the crisp picture as far as these shares say, the rest from the calm one."""
    change = crisp - calm
    tinted = calm + color * change
    return tinted + ((calm + bright * change - tinted) @ LUMA)[..., None]
