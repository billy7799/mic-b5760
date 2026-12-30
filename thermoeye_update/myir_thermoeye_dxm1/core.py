"""Pure image/AI/measurement logic. No camera, NPU, Qt or OpenCV imports."""
from dataclasses import dataclass
import math
import numpy as np
from PIL import Image
RESAMPLING = getattr(Image, 'Resampling', Image)  # Ubuntu 22.04 Pillow 9.0.x


def aligned_tensor(shape, dtype, alignment=4096):
    dtype = np.dtype(dtype)
    shape = tuple(int(x) for x in shape)
    if not shape or any(x <= 0 for x in shape):
        raise ValueError(f'Unsupported dynamic input shape: {shape}')
    size = math.prod(shape)*dtype.itemsize
    owner = np.empty(size+alignment, np.uint8)
    offset = (-owner.ctypes.data) % alignment
    tensor = owner[offset:offset+size].view(dtype).reshape(shape)
    tensor.fill(0)
    return owner, tensor


def image_spec(shape):
    shape = tuple(int(x) for x in shape)
    if len(shape) == 4 and shape[0] == 1 and shape[-1] == 3 and shape[1] != 3:
        return 'nhwc', shape[2], shape[1]
    if len(shape) == 4 and shape[0] == 1 and shape[1] == 3 and shape[-1] != 3:
        return 'nchw', shape[3], shape[2]
    raise ValueError(f'Expected static RGB [1,H,W,3] or [1,3,H,W], got {shape}')


def resize_rgb(rgb, width, height):
    return np.asarray(Image.fromarray(rgb, mode='RGB').resize((width, height), RESAMPLING.BILINEAR)).copy()


def prepare_input(rgb, shape, dtype, task, normalization='auto'):
    layout, width, height = image_spec(shape)
    if task == 'detection':
        h, w = rgb.shape[:2]
        scale = min(width/w, height/h)
        rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
        px, py = (width-rw)//2, (height-rh)//2
        image = np.full((height, width, 3), 114, np.uint8)
        image[py:py+rh, px:px+rw] = resize_rgb(rgb, rw, rh)
        # Record actual x/y scales including integer resize rounding.
        transform = (rw/w, rh/h, px, py)
    else:
        image = resize_rgb(rgb, width, height)
        transform = None
    dtype = np.dtype(dtype)
    if dtype.kind not in ('u', 'f') or (dtype.kind == 'u' and dtype != np.uint8):
        raise ValueError(f'Unsupported input dtype {dtype}; input quantization must be verified')
    mode = normalization
    if mode == 'auto':
        if dtype == np.uint8:
            mode = 'raw'
        elif task == 'detection':
            mode = 'zero_one'
        elif layout == 'nchw':
            mode = 'imagenet'
        else:
            raise ValueError('Float NHWC DeepLab needs explicit seg_normalization in config.json')
    if dtype == np.uint8 and mode != 'raw':
        raise ValueError('uint8 input requires raw normalization')
    tensor = image.astype(dtype)
    if mode in ('zero_one', 'imagenet'):
        tensor = tensor/np.float32(255)
    if mode == 'imagenet':
        tensor = (tensor-np.array([.485, .456, .406], np.float32))/np.array([.229, .224, .225], np.float32)
    if mode not in ('raw', 'zero_one', 'imagenet'):
        raise ValueError('Unknown normalization: '+str(mode))
    if layout == 'nchw':
        tensor = tensor.transpose(2, 0, 1)
    return np.ascontiguousarray(tensor[None], dtype=dtype), transform


def outputs_list(result):
    if isinstance(result, dict):
        result = list(result.values())
    if isinstance(result, (tuple, list)):
        out = []
        for part in result:
            out.extend(outputs_list(part))
        return out
    return [np.asarray(result)]


def output_summary(result):
    return [dict(shape=list(a.shape), dtype=str(a.dtype)) for a in outputs_list(result)]


def nms(boxes, scores, threshold):
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, np.float32)
    order = np.argsort(scores)[::-1]
    areas = np.maximum(boxes[:, 2]-boxes[:, 0], 0)*np.maximum(boxes[:, 3]-boxes[:, 1], 0)
    keep = []
    while len(order):
        i = int(order[0]); keep.append(i)
        rest = order[1:]
        lt = np.maximum(boxes[i, :2], boxes[rest, :2])
        rb = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        wh = np.maximum(rb-lt, 0)
        intersection = wh[:, 0]*wh[:, 1]
        overlap = intersection/np.maximum(areas[i]+areas[rest]-intersection, 1e-9)
        order = rest[overlap <= threshold]
    return keep


def decode_persons(result, width, height, transform, cfg):
    output_mode = cfg['detector_output']
    columns = 85 if output_mode == 'yolov5_decoded' else 6
    candidates = []
    for a in outputs_list(result):
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim != 2:
            continue
        if a.shape[1] == columns:
            candidates.append(a)
        elif a.shape[0] == columns:
            candidates.append(a.T)
    if len(candidates) != 1:
        raise ValueError(f'Expected one {output_mode} output with {columns} columns; got {output_summary(result)}. Raw YOLO heads and YOLO11 require different decoders.')
    rows = candidates[0].astype(np.float32)
    rows = rows[np.isfinite(rows).all(axis=1)]
    if output_mode == 'yolov5_decoded':
        # Only decoded probabilities are accepted; do not guess sigmoid/logits.
        if rows.size and (np.min(rows[:, 4:]) < -1e-5 or np.max(rows[:, 4:]) > 1.00001):
            raise ValueError('YOLO scores are not probabilities. Use the matching postprocessor/model.')
        classes = np.argmax(rows[:, 5:], axis=1)
        scores = rows[:, 4]*rows[:, 5]
        selected = (classes == 0) & (scores >= cfg['score'])
        rows, scores = rows[selected], scores[selected]
        boxes = np.column_stack([rows[:, 0]-rows[:, 2]/2, rows[:, 1]-rows[:, 3]/2,
                                 rows[:, 0]+rows[:, 2]/2, rows[:, 1]+rows[:, 3]/2])
    elif output_mode == 'xyxy_score_class':
        selected = (rows[:, 5] == 0) & (rows[:, 4] >= cfg['score'])
        rows = rows[selected]; boxes, scores = rows[:, :4], rows[:, 4]
    else:
        raise ValueError('Unknown detector_output')
    sx, sy, px, py = transform
    boxes[:, [0, 2]] = (boxes[:, [0, 2]]-px)/sx
    boxes[:, [1, 3]] = (boxes[:, [1, 3]]-py)/sy
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)
    results = []
    for i in nms(boxes, scores, cfg['iou']):
        x1, y1 = np.floor(boxes[i, :2]).astype(int)
        x2, y2 = np.ceil(boxes[i, 2:]).astype(int)
        if x2-x1 >= 2 and y2-y1 >= 4:
            results.append((int(x1), int(y1), int(x2), int(y2), float(scores[i])))
    return results


def segmentation_mask(result, width, height, person_class=15, layout='auto'):
    candidates = []
    for a in outputs_list(result):
        if a.ndim == 4 and a.shape[0] == 1:
            a = a[0]
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        elif a.ndim == 3 and a.shape[-1] == 1:
            a = a[:, :, 0]
        if a.ndim == 2:
            if not np.isfinite(a).all() or not np.allclose(a, np.round(a)):
                raise ValueError('2D segmentation map must contain finite integer class IDs')
            classes = a.astype(np.int32)
        elif a.ndim == 3:
            use = layout
            if use == 'auto':
                choices = []
                if a.shape[0] <= 256 and a.shape[0] < min(a.shape[1:]): choices.append('chw')
                if a.shape[-1] <= 256 and a.shape[-1] < min(a.shape[:2]): choices.append('hwc')
                if len(choices) != 1:
                    raise ValueError(f'Ambiguous segmentation shape {a.shape}; set seg_output_layout')
                use = choices[0]
            axis = 0 if use == 'chw' else 2
            if not 0 <= person_class < a.shape[axis]:
                raise ValueError(f'Person class {person_class} exceeds output classes {a.shape[axis]}')
            if not np.isfinite(a).all():
                raise ValueError('Non-finite segmentation logits')
            classes = a.argmax(axis=axis)
        else:
            continue
        mask = (classes == person_class).astype(np.uint8)*255
        candidates.append(np.asarray(Image.fromarray(mask).resize((width, height), RESAMPLING.NEAREST)) > 0)
    if len(candidates) != 1:
        raise ValueError(f'Expected one segmentation output, got {output_summary(result)}')
    return candidates[0]


def normalize_raw(raw, width, height, layout='wh'):
    a = np.asarray(raw)
    if a.ndim != 2:
        raise ValueError(f'get_pixel returned {a.shape}; configure/verify the vendor binding, no flat reshape guessing')
    expected = (width, height) if layout == 'wh' else (height, width)
    if a.shape != expected:
        raise ValueError(f'get_pixel shape {a.shape}, expected {expected}; check raw_layout wh/hw')
    return np.array(a.T if layout == 'wh' else a, dtype=np.float64, copy=True)


def erode(mask, radius):
    result = mask.copy()
    for _ in range(radius):
        padded = np.pad(result, 1, constant_values=False)
        result = np.logical_and.reduce([padded[dy:dy+mask.shape[0], dx:dx+mask.shape[1]]
                                        for dy in range(3) for dx in range(3)])
    return result


def measure_people(raw, mask, boxes, converter, cfg):
    """Use same-frame segmentation ∩ box; no implicit fallback or core-temp offset."""
    records = []
    for index, box in enumerate(boxes, 1):
        x1, y1, x2, y2, score = box
        record = dict(id=index, box=list(box), score=score, region='unavailable',
                      pixels=0, max_c=None, p95_c=None, hotspot=None)
        records.append(record)
        if raw is None:
            continue
        roi = raw[y1:y2, x1:x2]
        roi_mask = mask[y1:y2, x1:x2].copy()
        unique_region = np.ones(roi_mask.shape, bool)
        # Shared semantic pixels in overlapping boxes cannot identify an
        # individual. Exclude those from both persons' measurement regions.
        for other in boxes:
            if other is box:
                continue
            ox1, oy1, ox2, oy2 = other[:4]
            ix1, iy1, ix2, iy2 = max(x1, ox1), max(y1, oy1), min(x2, ox2), min(y2, oy2)
            if ix1 < ix2 and iy1 < iy2:
                roi_mask[iy1-y1:iy2-y1, ix1-x1:ix2-x1] = False
                unique_region[iy1-y1:iy2-y1, ix1-x1:ix2-x1] = False
        selection = erode(roi_mask, cfg['mask_erosion'])
        valid = np.isfinite(roi)
        for invalid in cfg['invalid_raw_values']:
            valid &= roi != invalid
        selection &= valid
        region = 'segmentation'
        if np.count_nonzero(selection) < cfg['mask_min_pixels']:
            if not cfg['allow_box_fallback']:
                record['region'] = 'mask_insufficient'
                continue
            selection = valid & unique_region
            region = 'bbox_fallback'
        if np.count_nonzero(selection) < cfg['mask_min_pixels']:
            record['region'] = 'invalid_raw'
            continue
        values = roi[selection]
        # SDK temperature conversion is evaluated for both statistics; never
        # infer temperature from the displayed colormap or assume /100 Kelvin.
        hottest = np.where(selection, roi, -np.inf)
        yy, xx = np.unravel_index(int(hottest.argmax()), hottest.shape)
        max_c = float(converter(float(roi[yy, xx])))
        p95_c = float(converter(float(np.percentile(values, 95))))
        if not math.isfinite(max_c) or not math.isfinite(p95_c):
            record['region'] = 'conversion_invalid'
            continue
        record.update(region=region, pixels=int(selection.sum()), max_c=max_c,
                      p95_c=p95_c, hotspot=[x1+int(xx), y1+int(yy)])
    return records
