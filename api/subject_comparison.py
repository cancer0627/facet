"""Measure each subject independently when its saved mask score is missing."""
import base64
import logging
import os
from functools import lru_cache
from threading import Lock

import cv2
from fastapi import HTTPException

from api.path_validation import resolve_photo_disk_path
from api.model_cache import get_or_load_saliency_scorer
from utils import load_image_from_path

_score_lock = Lock()
logger = logging.getLogger(__name__)


def compare_subjects(boxes, saved_scores=None):
    """Use the batch scorer on originals. Boxes only frame display previews."""
    saved_scores = saved_scores or {}
    results = {}
    for path, box in boxes.items():
        if not box:
            continue
        try:
            disk = resolve_photo_disk_path(path)
            with _score_lock:
                measurement = _measure(disk, os.stat(disk).st_mtime_ns, tuple(box), saved_scores.get(path))
        except (HTTPException, OSError, cv2.error):
            continue
        except Exception:
            # Keep failures out of the cache and allow other photos to score.
            logger.warning("Subject mask scoring failed for %s", path, exc_info=True)
            continue
        if measurement is not None:
            results[path] = measurement
    return results


@lru_cache(maxsize=128)
def _measure(disk, mtime_ns, box, score):
    pil, image = load_image_from_path(disk)
    if pil is None or image is None:
        return None
    if score is None:
        metrics = get_or_load_saliency_scorer().score_image(pil, image)
        if metrics.get('subject_bbox') is not None:
            score = metrics['subject_sharpness']
    h, w = image.shape[:2]
    x0, y0, x1, y1 = (round(v * dim) for v, dim in zip(box, (w, h, w, h)))
    color = image[y0:y1, x0:x1]
    if not color.size:
        return None
    scale = 256 / max(color.shape[:2])
    size = (max(1, round(color.shape[1] * scale)), max(1, round(color.shape[0] * scale)))
    preview = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
    encoded = cv2.imencode('.jpg', preview)[1]
    return dict(subject_sharpness=score, crop_sharpness_score=score,
                crop='data:image/jpeg;base64,' + base64.b64encode(encoded).decode())
