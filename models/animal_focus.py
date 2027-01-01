"""Measure verified animal detail at scan time, never in a gallery request."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def _tags(tags):
    if isinstance(tags, str):
        try:
            tags = json.loads(tags)
        except ValueError:
            tags = tags.split(',')
    return {str(t).strip().lower() for t in tags} if isinstance(tags, (list, tuple, set)) else set()


def is_bird(tags):
    return bool(_tags(tags) & {'bird', 'birds', 'seagull', 'gull'})


def is_candidate(photo):
    tags = _tags(photo.get('tags'))
    return photo.get('category') in ('wildlife', 'bird') or 'animal' in tags or is_bird(tags)


@lru_cache(maxsize=2)
def _detector(bird):
    if bird:
        from models.bird_landmarks import BirdLandmarkDetector
        detector = BirdLandmarkDetector()
    else:
        from models.elephant_landmarks import ElephantLandmarkDetector
        detector = ElephantLandmarkDetector()
    detector.load()
    return detector


@lru_cache(maxsize=1)
def _saliency():
    from models.samp_net import SaliencyDetector
    weights = Path(__file__).resolve().parents[1] / 'pretrained_models' / 'u2netp.pth'
    model = SaliencyDetector(device='cpu', weights_path=str(weights))
    model.ensure_loaded()
    return model


def _segment(image):
    import cv2
    import torch
    from PIL import Image

    with image.resize((320, 320), Image.Resampling.BILINEAR) as small:
        rgb = np.asarray(small.convert('RGB'), dtype=np.float32) / 255
    rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = torch.from_numpy(rgb.astype(np.float32)).permute(2, 0, 1)[None]
    mask = (_saliency().detect(tensor)[0, 0].numpy() > .5).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < .01 * mask.size:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    return dict(bbox=[x/320, y/320, (x+w)/320, (y+h)/320],
                mask_outline=[(contour[:, 0] / 320).tolist()],
                frame_margin=[3 * d / 320 for d in image.size])


def _eye_structure(image, animal, eye):
    """Require a dark eye structure surrounded by lighter detail inside the mask."""
    import cv2
    from PIL import Image

    radius = eye['eye_radius']
    cx, cy = np.multiply(eye['centre'], image.size)
    box = (cx - radius, cy - radius, cx + radius, cy + radius)
    if box[0] < 0 or box[1] < 0 or box[2] > image.width or box[3] > image.height:
        return False
    with image.resize((128, 128), Image.Resampling.BILINEAR, box=box) as crop:
        gray = cv2.GaussianBlur(np.asarray(crop.convert('L')), (5, 5), 1.2)
    mask = np.zeros_like(gray)
    polygons = [np.rint((np.multiply(poly, image.size) - box[:2]) * (64 / radius)).astype(np.int32)
                for poly in animal['mask_outline']]
    cv2.fillPoly(mask, polygons, 1)
    y, x = np.ogrid[-64:64, -64:64]
    dist = x*x + y*y
    inner = (dist <= 48**2) & (mask > 0)
    ring = (dist >= 52**2) & (dist <= 64**2) & (mask > 0)
    if inner.sum() < 6400 or ring.sum() < 2500:
        return False
    background = np.median(gray[ring])
    dark = np.percentile(gray[inner], 5)
    # Pale fur folds can have strong edges without an iris. Prefer missing
    # evidence to treating a bright crease or silhouette as an eye.
    if dark > 115 or background - dark < 32:
        return False
    binary = ((gray < (background + dark) / 2) & (mask > 0)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    for label in np.unique(labels[dist < 38**2]):
        if label == 0 or stats[label, cv2.CC_STAT_AREA] < 120:
            continue
        region = labels == label
        if (region & inner).sum() > 200 and (region & ring).sum() < .25 * ring.sum():
            return True
    return False


def measure(image, bird=False, bbox=None):
    from models import bird_focus, elephant_focus, panda_focus

    animal = _segment(image)
    if animal is None:
        return None, None
    detector = _detector(bird)
    eyes = bird_focus if bird else elephant_focus
    boxes = [animal['bbox']]
    if isinstance(bbox, str):
        bbox = json.loads(bbox)
    if (bbox and len(bbox) == 4 and 0 <= bbox[0] < bbox[2] <= 1 and 0 <= bbox[1] < bbox[3] <= 1
            and bbox != boxes[0]):
        boxes.insert(0, bbox)
    # Retry with different context only on localization failure. Never
    # choose between detections by how sharp their crops happen to be.
    head = None
    for box in boxes:
        animal['bbox'] = box
        evidence = eyes.head_eye_evidence(image, animal, detector)
        if evidence.get('score') is not None:
            verified = [e for e in evidence['eyes'] if bird or _eye_structure(image, animal, e)]
            if verified:
                return min(e['eye_score'] for e in verified), min(e['head_score'] for e in verified)
        if not bird and head is None:
            head = panda_focus.head_evidence(image, animal, detector).get('score')
    return None, head


def measure_file(photo):
    from utils.image_loading import RAW_EXTENSIONS, load_image_from_path, open_nonraw_image
    path = Path(photo['path'])
    image = (load_image_from_path(path, use_thumbnail=False)[0]
             if path.suffix.lower() in RAW_EXTENSIONS else open_nonraw_image(path))
    if image is None:
        raise ValueError('Unable to decode original image')
    with image:
        return measure(image, photo.get('category') == 'bird' or is_bird(photo.get('tags')),
                       photo.get('subject_bbox'))
