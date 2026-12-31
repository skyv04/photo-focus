"""Refocus: recover a subject that the camera left out of focus, from the blur measured in the photo."""

import argparse
import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

import calibrate
import focus
import models
import skin
from calibrate import LUMA, Gaps, SizeMap, View, align, around, believe, grain, grow, guard, holes, shrink
from defocus import Lens, Optics, Sparks, Tone, USRNet, solve, tensor
from optics import Review, byte, disk, fit, gray, smooth
from subject import depth_map, face_boxes, face_core, landmarks


RADIUS = 11.4  # Working blur radius in pixels. A finer grid would only hold detail that the lens erased.
AREA = 1.2e6   # Working pixels, limited by memory.
SHARP = 0.27   # Fine against coarse detail beside the subject, above which the background was in focus.
ROUGH = 4      # Cleaning passes, of eight, for the rough picture that comes first.
BEYOND = 0.02  # Trust in the photo beyond the subject, where the blur is a different, unknown one.
DOUBT = 3      # Local misfit in 8-bit levels that halves the trust in the photo.
# Limits for signs(). Results of a wrong or unsuitable blur lie above at least one of them.
MISFIT, STAIN, RIPPLE = 1.35, 2.8, 1.0
SPOT = 7  # Local misfit, as above, that makes a place on the head suspicious.
WIDE = 1 / 8  # Blur per face width above which the shape of eyes and mouth is lost. The check cannot see that.


@dataclass
class Blur:
    """What the photo reveals about its own blur."""

    box: tuple
    subject: np.ndarray
    nearer: np.ndarray
    region: tuple
    radii: SizeMap
    lens: Lens
    tone: Tone
    sharp_background: bool
    shift: float

    @property
    def points(self):
        return self.radii.points


def trim():
    """Return freed memory to the system, now and from here on. The C library would keep much of it."""
    if sys.platform == "linux":
        library = ctypes.CDLL(None)
        for name, values in (("mallopt", (-3, 1 << 22)), ("malloc_trim", (0,))):  # -3: M_MMAP_THRESHOLD
            getattr(library, name, lambda *_: 0)(*values)


def measure(rgb, box, directory, network, low_memory=False):
    width, tone = rgb.shape[1], Tone(1.0)
    depth = depth_map(fit(rgb, 1680), directory / "depth.onnx", low_memory)
    trim()
    subject, nearer = calibrate.outline(depth, box, width)
    size = calibrate.face_size(rgb, box, subject, tone, network)
    for _ in range(2):  # Only the second look is at the right scale, which tells close reflections apart.
        points, softer, rims = calibrate.catchlights(rgb, box, subject, size, tone)
        if points:
            size = float(np.median([radius for *_, radius in points]))
    region = calibrate.region(subject, box, size, rgb.shape)
    subject = calibrate.unfocused(rgb, region, depth, box, subject, nearer, size)
    region = calibrate.region(subject, box, size, rgb.shape)
    sharpness, shift = calibrate.backdrop(rgb, region, subject, nearer, size)
    radii = SizeMap(depth, box, subject, width, size)
    tone, parts, colors = Gaps(rgb, region, radii).read()
    radii.adopt(parts, points)
    radii.points = points + softer
    lens = Lens((2 * colors + rims) / 3 if points else colors)
    trim()
    return Blur(box, subject, nearer, region, radii, lens, tone, sharpness > SHARP, shift)


def unexplained(view, blur, outline, photo, again):
    """How far the photo differs around each place on the subject from what the measured blur explains."""
    radius = view.scale * blur.radii.size
    # A sharp background shines through the subject's rim, and the rims of reflections are not trusted anyway.
    inside = shrink(outline, radius) if blur.sharp_background else outline.copy()
    inside &= ~grow(view.sample(blur.nearer) > 0.5, 0.75 * radius)
    for _, distance in around(view, blur.points):
        inside &= distance > 1.3
    if not inside.any():
        return np.zeros(view.shape, np.float32)

    def local(plane):
        return cv.GaussianBlur(plane, (0, 0), 0.5 * radius)

    apart = (cv.GaussianBlur(photo - again, (0, 0), 0.13 * radius) ** 2).mean(2)  # Without the photo's own grain.
    misfit = np.sqrt(local(apart * inside) / np.maximum(local(inside.astype(np.float32)), 1e-3)) * inside
    return misfit / max(np.median(misfit[inside]), 1)


def recover(view, blur, network, steps=16):
    """Solve for the sharp picture. Returns it in light without reflections, crisp and calm, the lens, the
    reflections, and the outline of the subject, as it is and as far as it was trusted."""
    optics = Optics(blur.lens, blur.radii(view))
    points = [(*view.place(x, y), radius * view.scale) for x, y, radius in blur.points]
    radius, outlines = view.scale * blur.radii.size, [view.sample(blur.subject) > 0.5]
    # Allow for the lens model's own errors, and for the photo's grain where it is stronger than those.
    level = np.sqrt(np.median(grain(view, radius)[1][outlines[0]]))
    noise = np.hypot(5, 3 * level) / 255
    gaps = np.zeros(view.shape, bool)
    if blur.sharp_background:
        gaps = holes(view, outlines[0], blur.points, radius)
        outlines[0] &= ~gaps

    def solved(doubt=0, **options):
        if blur.sharp_background:
            # This blur never touched a sharp background, which therefore says nothing about the subject.
            # It also shines through the subject's soft rim.
            trust = believe(view, shrink(outlines[-1], 0.3 * radius), blur.nearer, blur.radii, 0)
        else:
            trust = believe(view, outlines[-1], blur.nearer, blur.radii, BEYOND)
        sparks = Sparks(points, blur.lens, optics) if points else None
        light = solve(view.light(blur.tone), optics, blur.tone, network, noise=noise, trust=trust / (1 + doubt ** 2),
                      clipped=view.clipped, sparks=sparks, steps=steps, **options)
        return light, sparks

    # Wherever the model is wrong, ripples start, and those stay. So see in a rough picture where the subject
    # ends and what the blur does not explain, then start over.
    rough, again, photo = pictures(view, blur, optics, *solved(passes=ROUGH))
    doubt = unexplained(view, blur, outlines[0], photo, again)
    if not blur.sharp_background:
        # Whatever is wrong beyond the outline also spills into the subject.
        doubt = np.maximum(doubt, unexplained(view, blur, np.ones_like(outlines[0]), photo, again))
        outlines.append(align(outlines[0], rough, radius))
    lights, sparks = solved(doubt / DOUBT, calm=radius)
    network.release()
    outline = outlines[-1]
    if blur.sharp_background:
        outline = grow(outline, blur.shift * view.scale) & ~gaps
    return lights, optics, sparks, outline & (view.sample(blur.nearer) < 0.5), outlines[-1]


def pictures(view, blur, optics, light, sparks):
    """What a solution looks like, how the lens would show it, and the photo itself."""
    blurred = optics.forward(light) + (sparks.spread() if sparks else 0)
    planes = optics.crop(light), optics.crop(blurred), tensor(view.light(blur.tone).transpose(2, 0, 1))
    return [blur.tone.display(plane) for plane in planes]


def clean_colors(shown, sigma):
    """Color seldom changes where brightness does not. Remove the false color that the solver leaves in gaps."""
    def local(plane):
        return cv.GaussianBlur(plane, (0, 0), sigma)

    bright = shown @ LUMA
    mean, result = local(bright), np.empty_like(shown)
    spread = local(bright * bright) - mean * mean + 1e-3 * 255 ** 2
    for c in range(3):
        color = shown[..., c] - bright
        middle = local(color)
        slope = (local(bright * color) - mean * middle) / spread
        result[..., c] = bright + local(slope) * bright + local(middle - slope * mean)
    return result


def limit_colors(clean, photo, radius, glare):
    """Blur only averages colors, so keep close to those that the photo shows within its reach.

    Be strict near overexposed areas. The solver has little to go by there and invents colors.
    """
    reach, slack = disk(radius), (20 - 14 * glare)[..., None]
    seen = photo - (photo @ LUMA)[..., None]
    color = clean - (clean @ LUMA)[..., None]
    change = np.clip(color, cv.erode(seen, reach) - slack, cv.dilate(seen, reach) + slack) - color
    return clean + change - (change @ LUMA)[..., None]


def limits(view, blur, radius):
    """No change on nearer objects, or where the region cuts through the subject."""
    h, w = view.shape
    x0, y0, x1, y1 = view.region
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    far = np.full(view.shape, 2 * radius, np.float32)
    for inside_photo, distance in ((x0 > 0, xx), (y0 > 0, yy), (x1 < view.width, w - 1 - xx),
                                   (y1 < view.height, h - 1 - yy)):
        if inside_photo:
            far = np.minimum(far, distance)
    clear = cv.distanceTransform((view.sample(blur.nearer) < 0.5).astype(np.uint8), cv.DIST_L2, 5)
    return (smooth(0, 2 * radius, far) * smooth(0, 0.75 * radius, clear)).astype(np.float32)


def strips(view, rows=256):
    """Walk over the region at full size, with a function that enlarges working planes to match."""
    x0, y0, x1, y1 = view.region
    kx, ky = view.size[0] / (x1 - x0), view.size[1] / (y1 - y0)
    for top in range(0, y1 - y0, rows):
        count = min(rows, y1 - y0 - top)
        move = np.float32([[kx, 0, (kx - 1) / 2], [0, ky, (top + 0.5) * ky - 0.5]])

        def enlarge(plane):
            plane = np.ascontiguousarray(plane, np.float32)
            large = cv.warpAffine(plane, move, (x1 - x0, count), borderMode=cv.BORDER_REPLICATE,
                                  flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP)
            return large if large.ndim == 3 else large[..., None]

        yield np.s_[y0 + top:y0 + top + count, x0:x1], enlarge


def merge(rgb, view, change):
    """Add back only the detail that the lens removed. The photo keeps its own grain."""
    result = rgb.copy()
    for rows, enlarge in strips(view):
        result[rows] = byte(rgb[rows] + enlarge(change))
    return result


def spread(optics, planes):
    """Blur working planes as the lens does."""
    padded = optics.place(planes, cv.BORDER_REPLICATE)
    return optics.crop(optics.forward(padded)).numpy().transpose(1, 2, 0)


def peel(rgb, view, sharp, cover, glow, optics, tone, weight, rims):
    """Take the blurred subject off a sharp background, then put the sharp subject in front of it."""
    front = sharp * cover[..., None]
    veil, shade = spread(optics, front), spread(optics, cover)
    veil = veil + glow
    veil = veil + (1 - rims)[..., None] * (view.light(tone) - veil)
    table = tone.decode(np.arange(256) / 255).numpy()
    result = rgb.copy()
    for rows, enlarge in strips(view):
        light = cv.LUT(rgb[rows], table)
        rest, shaded, alpha = light - enlarge(veil), enlarge(shade), enlarge(cover).clip(0, 1)
        change = enlarge(front) - light + rest * (
            alpha * smooth(0.8, 0.97, shaded) + (1 - alpha) / np.maximum(1 - shaded, 0.2))
        result[rows] = byte(255 * tone.encode(light + enlarge(weight).clip(0, 1) * change).numpy())
    return result


def reflect(result, view, dots, weight, tone):
    """Put the reflections back as small round dots. Draw them at full size: enlarged, they would ring.

    Assume a peak eight times as bright as white. Then the size follows from the light.
    """
    table = tone.decode(np.arange(256) / 255).numpy()
    for x, y, light in dots:
        px, py = view.photo(x, y)
        light = light * weight[round(y), round(x)] / view.scale ** 2
        width = max(np.sqrt(light.mean() / (16 * np.pi)), 0.5)
        n = int(np.ceil(4 * width))
        rows, cols = (np.s_[max(round(p) - n, 0):round(p) + n + 1] for p in (py, px))
        near = cv.LUT(result[rows, cols], table)
        yy, xx = np.mgrid[:near.shape[0], :near.shape[1]]
        dot = np.exp(-((xx + cols.start - px) ** 2 + (yy + rows.start - py) ** 2) / (2 * width ** 2))
        near = near + (dot / dot.sum())[..., None] * light
        result[rows, cols] = byte(255 * tone.encode(near.astype(np.float32)).numpy())


def compose(rgb, view, blur, detector, lights, optics, sparks, outline, trusted):
    """Return the finished photo, the working pictures (raw, cleaned, blurred again and photo), and how far
    the photo differs in each place from what the blur explains."""
    tone, radius, face = blur.tone, view.scale * blur.radii.size, view.locate(blur.box)
    glare = cv.GaussianBlur(cv.dilate(view.clipped.any(2).astype(np.float32), disk(radius)), (0, 0), radius / 3)

    def tidy(light):
        raw, again, photo = pictures(view, blur, optics, light, sparks)
        return raw, limit_colors(clean_colors(raw, radius / 3), photo, radius, glare), again, photo

    # Judge the blur by the crisp picture. The calm one never explains the photo as well.
    crisp, calm = lights
    raw, clean, again, photo = judged = tidy(crisp)
    wrong = unexplained(view, blur, trusted, photo, again)
    smoother, smoothest, *_ = tidy(calm)
    stained = skin.stains(clean, smoothest, photo, glare, radius)
    bright, color = skin.shares(raw, smoother, face, landmarks(byte(clean), face, detector), outline, stained, radius)
    clean = skin.mix(clean, smoothest, bright, color)
    light = calm + optics.place(bright[..., 0]) * (crisp - calm)
    raw, again, _ = pictures(view, blur, optics, light, sparks)

    sharp, weight, rims = optics.crop(light), limits(view, blur, radius), guard(view, blur.points)
    shown = tone.decode(clean.clip(0, 255) / 255).numpy()
    if blur.sharp_background:
        # Keep light beyond white, which the shown picture lacks.
        fixed = sharp.numpy().transpose(1, 2, 0) + shown - tone.decode(raw / 255).numpy()
        cover = cv.GaussianBlur(outline.astype(np.float32), (0, 0), 0.15 * radius)
        glow = optics.crop(sparks.spread()).numpy().transpose(1, 2, 0) if sparks else 0
        result = peel(rgb, view, fixed, cover, glow, optics, tone, weight, rims)
    else:
        # Leave the background as soft as it was. Only take off the light that the subject spilled on it.
        outside = cv.distanceTransform((~align(outline, clean, radius)).astype(np.uint8), cv.DIST_L2, 5)
        rest = smooth(0.18, 0.42, outside / radius).astype(np.float32)[..., None]
        behind = spread(optics, shown * rest) / np.maximum(spread(optics, rest[..., 0]), 0.03)
        clean = 255 * tone.encode((1 - rest) * shown + rest * behind).numpy()
        result = merge(rgb, view, weight[..., None] * (clean - again - (1 - rims)[..., None] * (photo - again)))
    if sparks:
        reflect(result, view, sparks.dots(), weight, tone)
    return result, judged, wrong


def surroundings(box, shape):
    """The person around a face, and the face within that part of the photo."""
    x, y, w, h = box
    x0, y0 = max(int(x - 2.2 * w), 0), max(int(y - 1.8 * h), 0)
    x1, y1 = min(int(x + 3.2 * w), shape[1]), min(int(y + 4 * h), shape[0])
    return np.s_[y0:y1, x0:x1], (x - x0, y - y0, w, h)


def signs(view, blur, pictures):
    """What a wrong blur leaves behind on the face: misfit, false color, and more fine than coarse detail."""
    raw, clean, again, photo = pictures
    radius, clipped = view.scale * blur.radii.size, view.clipped.any(2)
    x, y, w, h = (int(v) for v in view.locate(blur.box))
    face = np.zeros(view.shape, bool)
    face[max(y, 0):y + h, max(x, 0):x + w] = True
    nearer = grow(view.sample(blur.nearer) > 0.5, 0.75 * radius)
    face &= (view.sample(blur.subject) > 0.5) & ~nearer & ~clipped
    if face.sum() < 400:
        raise Review("Too much of the face is hidden or overexposed.")
    # Reflections and overexposed areas leave some false color around them even when the blur is right.
    plain = face & ~grow(clipped, 1.5 * radius)
    for _, distance in around(view, blur.points):
        plain &= distance > 1.3
    if plain.sum() < 0.1 * face.sum():
        plain = face

    def strength(change, place=face):
        return float(np.sqrt((change[place] ** 2).mean()))

    # Ignore the photo's own grain. A wrong blur leaves wider patterns.
    misfit = strength(cv.GaussianBlur(photo - again, (0, 0), 1.5))
    bands = [cv.GaussianBlur(clean @ LUMA, (0, 0), 0.21 * radius * 2 ** i) for i in range(3)]
    ripple = strength(bands[0] - bands[1]) / max(strength(bands[1] - bands[2]), 1e-6)
    return misfit, strength(raw - clean, plain), ripple


def spots(view, blur, misfit):
    """Middle and width in photo pixels of each place on the head that the measured blur does not explain."""
    x, y, w, h = (int(v) for v in view.locate(blur.box))
    head = np.zeros(view.shape, np.uint8)
    head[max(y - h // 3, 0):y + h, max(x - w // 8, 0):x + w + w // 8] = 1
    wrong = cv.dilate(head * (misfit > SPOT), disk(view.scale * blur.radii.size))
    _, _, stats, middles = cv.connectedComponentsWithStats(wrong)
    return [(*(round(v) for v in view.photo(*middle)), round(max(stat[2:4]) / view.scale))
            for middle, stat in zip(middles[1:], stats[1:])]


def restore(rgb, box, args, network):
    """Return the photo with the person around this face refocused, the signs of a wrong blur, and suspicious
    places."""
    place, inner = surroundings(box, rgb.shape)
    part = np.ascontiguousarray(rgb[place])
    blur = measure(part, inner, args.models, network, args.low_memory)
    x0, y0, x1, y1 = blur.region
    wide = 2 * blur.radii.size / box[2]
    print(f"Blur: {wide * box[2]:.0f} px wide, {wide:.0%} of the face width. {len(blur.points)} reflections, "
          f"{'sharp' if blur.sharp_background else 'soft'} background.", flush=True)
    view = View(part, blur.region, min(RADIUS / blur.radii.size, np.sqrt(AREA / ((x1 - x0) * (y1 - y0)))))
    fixed, shown, misfit = compose(part, view, blur, args.models / "faces.onnx", *recover(view, blur, network))
    result = rgb.copy()
    result[place] = fixed
    places = [(x + place[1].start, y + place[0].start, across) for x, y, across in spots(view, blur, misfit)]
    if wide > WIDE:
        places.insert(0, (box[0] + box[2] // 2, box[1] + box[3] // 2, box[2]))
        print("With blur this wide, eyes and mouth can come out wrong.", flush=True)
    return result, signs(view, blur, shown), places


def find_face(rgb, args):
    """The largest face, or the one that the user marked, within the photo."""
    height, width = rgb.shape[:2]
    boxes = [args.box] if args.box else face_boxes(rgb, args.models / "faces.onnx")
    found = []
    for x, y, w, h in boxes:
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
        if min(x1 - x0, y1 - y0) >= 48:
            found.append((x0, y0, x1 - x0, y1 - y0))
    if not found:
        raise Review("No face of at least 48 px found.", "Mark it with --box X Y WIDTH HEIGHT.")
    return max(found, key=lambda box: box[2] * box[3])


def render(path, args, ending=None):
    """Save the refocused photo. Return its path, a report, and what to check in it."""
    rgb = focus.read_photo(path)
    box = find_face(rgb, args)
    network = args.restorer(args.models / "usrnet.pth")
    result, (misfit, stain, ratio), places = restore(rgb, box, args, network)
    suffix, data = focus.export(path, result)
    del result, network
    decoded = focus.decode(data, rgb.shape)
    before, after = (focus.detail(fit(gray(picture[face_core(box, rgb.shape)]), 100)) for picture in (rgb, decoded))
    report = f"face detail {before:.2f}->{after:.2f}, misfit {misfit:.2f}, false color {stain:.2f}, ripple {ratio:.2f}"
    if args.review_dir:
        args.review_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        saved = focus.save_new(args.review_dir / f"{path.stem}_refocus_review.jpg", focus.proof(rgb, decoded, [box]))
        print(f"Comparison: {saved} ({report})", flush=True)
    if misfit > MISFIT:
        raise Review("The measured blur does not explain this photo. Camera shake or movement may be involved.")
    if stain > STAIN or ratio > RIPPLE:
        raise Review("The result shows false colors or ripples.")
    if after < 1.07 * before:
        raise Review("No reliable improvement at face scale.")
    ending = ending or "_refocus" + "_check" * bool(places)
    check = "; ".join(", ".join(map(str, place)) for place in places)
    return (focus.save_new(path.with_name(path.stem + ending + suffix), data), report,
            check and f"Zoom in and look for damage before using it, at (x, y, width): {check}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--models", type=Path, default=models.DEFAULT)
    parser.add_argument("--low-memory", action="store_true", help="Estimate depth with less memory, as on a phone")
    parser.add_argument("--vulkan", action="store_true", help="Use a hardware Vulkan GPU via NCNN")
    parser.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="The blurred face in photo pixels, if it is not found or not the largest")
    parser.add_argument("--review-dir", type=Path, help="Save a private comparison, even without a final")
    args = parser.parse_args()
    if args.box and len(args.photos) != 1:
        parser.error("A face box applies to exactly one photo.")
    args.restorer = focus.setup(parser, args, models.REFOCUS, USRNet)
    return focus.each(args.photos, lambda path: render(path, args))


if __name__ == "__main__":
    sys.exit(main())
