"""Find the subject, protect nearer objects and independently check every detected face."""

import cv2 as cv
import numpy as np
import onnxruntime as ort

from optics import Review, apply_rules, blur, byte, color_rules, disk, fit, gray, smooth


def session(path, low_memory=False):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2 if low_memory else 4
    options.inter_op_num_threads = 1
    options.use_deterministic_compute = True
    if low_memory:
        # Avoid retaining intermediates and the large ARM convolution workspace.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.add_session_config_entry("session.disable_prepacking", "1")
        options.add_session_config_entry("mlas.disable_kleidiai", "1")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def predict(model, image, size):
    x = cv.resize(image, size, interpolation=cv.INTER_CUBIC).astype(np.float32) / 255
    x -= (0.485, 0.456, 0.406)
    x /= (0.229, 0.224, 0.225)
    tensor = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    output = model.run(None, {model.get_inputs()[0].name: tensor})[0].squeeze()
    if not np.isfinite(output).all():
        raise Review("The model returned invalid values.")
    return cv.resize(output, (image.shape[1], image.shape[0]), interpolation=cv.INTER_LINEAR)


def segmentation(image, path):
    model = session(path)

    def matte(view):
        logits = predict(model, view, (1024, 1024))
        return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))

    a = matte(image)
    b = matte(image[:, ::-1])[:, ::-1]
    conflict = (a >= 0.5) != (b >= 0.5)
    # Favor preserving a strand of hair over erasing it in the second pass.
    alpha = 0.7 * np.maximum(a, b) + 0.15 * (a + b)
    return alpha, conflict


def face_boxes(rgb, path):
    boxes, scores = [], []
    h, w = rgb.shape[:2]
    detector = cv.FaceDetectorYN.create(str(path), "", (320, 320), 0.82, 0.3)
    for limit in (1536, 448) if max(w, h) > 640 else (640,):
        image = fit(rgb, limit)
        sh, sw = image.shape[:2]
        detector.setInputSize((sw, sh))
        _, rows = detector.detect(cv.cvtColor(image, cv.COLOR_RGB2BGR))
        if rows is None:
            continue
        for row in rows:
            box = np.rint(row[:4] * [w / sw, h / sh, w / sw, h / sh]).astype(int)
            boxes.append(box.tolist())
            scores.append(float(row[-1]))
    keep = cv.dnn.NMSBoxes(boxes, scores, 0.82, 0.35)
    return [boxes[i] for i in keep]


def landmarks(rgb, box, path):
    """Eyes, tip of the nose and corners of the mouth of the face in this box, each from left to right."""
    k = min(200 / box[2], 1)  # The detector misses large faces.
    image = cv.resize(rgb, None, fx=k, fy=k, interpolation=cv.INTER_AREA)
    detector = cv.FaceDetectorYN.create(str(path), "", image.shape[1::-1], 0.5, 0.3)
    _, rows = detector.detect(cv.cvtColor(image, cv.COLOR_RGB2BGR))
    best, marks = 0.2, None
    for row in rows if rows is not None else ():
        x, y, w, h = row[:4] / k
        wide = min(x + w, box[0] + box[2]) - max(x, box[0])
        high = min(y + h, box[1] + box[3]) - max(y, box[1])
        shared = max(wide, 0) * max(high, 0)
        share = shared / (w * h + box[2] * box[3] - shared)
        if share > best:
            best, marks = share, row[4:14].reshape(5, 2) / k
    return marks


def face_core(box, shape):
    x, y, w, h = box
    return np.s_[max(0, y + h // 6):min(shape[0], y + 5 * h // 6),
                 max(0, x + w // 6):min(shape[1], x + 5 * w // 6)]


def refine(image, alpha):
    # Guided filtering only in the uncertain band; leave solid interiors untouched.
    y = gray(image) / 255
    mean = cv.boxFilter(y, -1, (7, 7))
    base = cv.boxFilter(alpha, -1, (7, 7))
    var = cv.boxFilter(y * y, -1, (7, 7)) - mean * mean
    cov = cv.boxFilter(y * alpha, -1, (7, 7)) - mean * base
    slope = cov / (var + 0.0025)
    edge = cv.boxFilter(slope, -1, (7, 7)) * y
    edge += cv.boxFilter(base - slope * mean, -1, (7, 7))
    mix = 4 * alpha * (1 - alpha)
    return smooth(0.015, 0.94, alpha + mix * 0.55 * (edge - alpha))


def matte(rgb, image, rough):
    """Let the colors along a rough outline decide where exactly it runs. Return a mask with the size of rgb."""
    (h, w), (height, width) = image.shape[:2], rgb.shape[:2]
    step = 1 / depth_scale(image)
    side = 2 * max(2, round(4 * step)) + 1

    def decide(rules, picture, low, high):
        return np.clip(smooth(0.12, 0.88, apply_rules(rules, picture)), low, high)

    alpha, picture = rough, image.astype(np.float32)
    low, high = cv.erode(rough, disk(0.5 * step)), cv.dilate(rough, disk(5 * step))
    for _ in range(2):
        rules = color_rules(picture, alpha, lambda x: cv.blur(x, (side, side)), 8)
        alpha = decide(rules, picture, low, high)
    # Details of the background can have the same colors. Follow the colors only where they lead to the subject.
    inside = rough > 0.5
    _, parts = cv.connectedComponents(((alpha > rough + 0.1) | inside).astype(np.uint8))
    keep = np.zeros(parts.max() + 1, np.uint8)
    keep[parts[inside]] = 1
    high = np.where(cv.dilate(keep[parts], disk(step)) > 0, high, rough)

    # Fine hair only shows at full size, so apply the same rules there.
    mask = np.empty((height, width), np.uint8)
    for start in range(0, height, 256):
        rows = slice(start, min(start + 256, height))
        place = np.float32([[w / width, 0, 0.5 * w / width - 0.5], [0, h / height, (start + 0.5) * h / height - 0.5]])
        enlarged = [cv.warpAffine(x, place, (width, rows.stop - start), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                                  borderMode=cv.BORDER_REPLICATE) for x in (rules, low, high)]
        mask[rows] = byte(255 * decide(enlarged[0], rgb[rows].astype(np.float32), *enlarged[1:]))
    return mask


def depth_scale(image):
    """Pixels that the depth model gets for each pixel of this image."""
    return min(518 / min(image.shape[:2]), 868 / max(image.shape[:2]))


def depth_map(image, path, low_memory=False):
    """Larger values are nearer. The scale is arbitrary."""
    h, w = image.shape[:2]
    scale = depth_scale(image)
    size = tuple(14 * round(n * scale / 14) for n in (w, h))
    return predict(session(path, low_memory), image, size)


def relative_depth(z, alpha):
    fg, bg = alpha > 0.95, alpha < 0.05
    if fg.mean() < 0.005 or bg.mean() < 0.015:
        raise Review("No distinct foreground and background.", "Provide a full-size subject mask.")
    near = np.percentile(z[fg], 20)
    far = np.percentile(z[bg], 10)
    if near - far < 1e-5:
        return np.full_like(z, 0.5)
    return np.clip((float(near) - z) / float(near - far), 0, 1)


def depth_draft(image, z, faces, original_shape):
    """Outline the foreground by depth alone. This is only as exact as the depth model."""
    far, near = map(float, np.percentile(z, (10, 90)))
    # A close object can be well in front of the people we need to protect.
    scale = np.array([z.shape[1] / original_shape[1], z.shape[0] / original_shape[0]] * 2)
    regions = [face_core(np.rint(box * scale).astype(int), z.shape) for box in faces]
    for region in regions:
        crop = z[region]
        if crop.size:
            near = min(near, float(np.percentile(crop, 5)))
    if near - far < 1e-5:
        raise Review("No distinct depth boundary.", "Provide a full-size subject mask.")

    # Keep the main foreground and any separate groups containing faces.
    # Without the blur, the pixels of the depth model leave stairs.
    alpha = smooth(0.35, 0.85, (blur(z, 0.7 / depth_scale(image)) - far) / (near - far))
    count, labels, stats, _ = cv.connectedComponentsWithStats((alpha > 0.1).astype(np.uint8))
    keep = np.zeros(count, np.uint8)
    keep[1 + np.argmax(stats[1:, cv.CC_STAT_AREA])] = 1
    for region in regions:
        keep[labels[region]] = 1
    keep[0] = 0
    return alpha * cv.dilate(keep[labels], np.ones((13, 13), np.uint8))


def select(rgb, directory, manual=None, low_memory=False):
    image = fit(rgb, 1680)
    h, w = image.shape[:2]
    faces = face_boxes(rgb, directory / "faces.onnx")
    z = depth_map(image, directory / "depth.onnx", low_memory)
    mask, disagreement = manual, 0
    if mask is None:
        if low_memory:
            mask = matte(rgb, image, depth_draft(image, z, faces, rgb.shape))
        else:
            alpha, conflict = segmentation(image, directory / "subject.onnx")
            # Protect nearer objects even if only one segmentation included them.
            protect = smooth(0.19, 0.0, blur(relative_depth(z, alpha), 1.25))
            disagreement = np.sum(conflict & (protect < 0.98)) / np.sum(alpha >= 0.5)
            alpha = np.maximum(refine(image, alpha), protect)
            mask = cv.resize(byte(255 * alpha), (rgb.shape[1], rgb.shape[0]), interpolation=cv.INTER_LINEAR)

    # Calibrate from the final matte so replaying that exact PNG is identical.
    final = cv.resize(mask, (w, h), interpolation=cv.INTER_AREA).astype(np.float32) / 255
    return mask, relative_depth(z, final), faces, disagreement


def validate(rgb, mask, faces, disagreement):
    if disagreement > 0.10 or (mask < 10).mean() < 0.015 or ((mask > 25) & (mask < 230)).mean() > 0.16:
        raise Review("Ambiguous subject edges.", "Correct the mask before rendering.")
    for box in faces:
        region = face_core(box, mask.shape)
        face = mask[region]
        if not face.size or face.mean() < 248 or np.percentile(face, 1) < 220:
            raise Review("A detected face is not fully protected.", "Correct the mask.")
        crop = gray(rgb[region])
        if (crop >= 251).mean() > 0.12 or (crop <= 4).mean() > 0.35 or crop.std() < 5:
            raise Review("Too little recorded detail in a face. Use a better-exposed source.")
