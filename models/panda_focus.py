"""熊猫头部整体清晰度：按稳定的头部范围测量，不要求精确定位眼睛或颈部。"""

import math

import numpy as np

from models.bird_detector import score_detections
from models.bird_focus import _region_score
from models.panda_landmarks import PandaLandmarkDetector, LANDMARK_MODEL_ID

FOCUS_CHECK_VERSION = 'panda-head-v2'
MIN_VISIBILITY = .5


def _head_region(landmarks, rect, outlines, size):
    """以粗略面部位置确定头部范围，只检查整体中心和尺度的一致性。"""
    import cv2

    try:
        views = np.asarray(landmarks.get('views'), dtype=float)
        confidence = np.asarray(landmarks.get('visibility'), dtype=float)
    except (TypeError, ValueError):
        return None
    if views.shape != (2, 17, 2) or confidence.shape != (17,):
        return None
    # 眼睛、鼻子仅提供粗略空间参考；不要求双眼可见，不核验单眼位置或颈部。
    face, confidence = views[:, :3], confidence[:3]
    if not np.isfinite(face).all() or not np.isfinite(confidence).all():
        return None
    indices = np.flatnonzero(confidence >= MIN_VISIBILITY)
    if len(indices) < 2:
        return None
    face = face[:, indices]
    if (face < 0).any() or (face > 1).any():
        return None
    extent = np.asarray([rect[2] - rect[0], rect[3] - rect[1]])
    if min(extent) <= 0:
        return None
    face = face * extent + rect[:2]
    centres = (face.min(axis=1) + face.max(axis=1)) / 2
    spans = np.asarray([np.linalg.norm(view[:, None] - view[None, :], axis=2).max() for view in face])
    if min(spans) < 32 or max(spans) > .5 * max(extent) or max(spans) > 1.7 * min(spans):
        return None
    radius = float(1.45 * spans.mean())
    centre = centres.mean(axis=0)
    disagreement = float(np.linalg.norm(centres[0] - centres[1]))
    if disagreement > .25 * radius:
        return None
    polygons = [np.asarray(polygon, dtype=np.float32) * np.asarray(size, dtype=np.float32)
                for polygon in outlines if len(polygon) >= 3]
    if not any(cv2.pointPolygonTest(polygon, tuple(centre), False) >= 0 for polygon in polygons):
        return None
    return {'centre': centre.tolist(), 'radius': radius, 'view_disagreement': disagreement,
            'reference_indices': indices.tolist()}


def head_evidence(image, animal, detector):
    box = animal['bbox']
    rect = (max(0, math.floor(box[0] * image.width)), max(0, math.floor(box[1] * image.height)),
            min(image.width, math.ceil(box[2] * image.width)), min(image.height, math.ceil(box[3] * image.height)))
    evidence = {'reason': 'head_unlocalized', 'head': None}
    outlines = animal.get('mask_outline') or []
    if not outlines or min(rect[2] - rect[0], rect[3] - rect[1]) < 48:
        return evidence
    with image.crop(rect) as crop:
        landmarks = detector.detect(crop)
    evidence['landmarks'] = landmarks
    coarse = _head_region(landmarks, rect, outlines, image.size)
    if coarse is None:
        return evidence
    # 在更近的原图上下文中复核整个头部；不按清晰度挑选定位结果。
    centre, radius = coarse['centre'], coarse['radius']
    local_rect = (max(0, math.floor(centre[0] - 1.25 * radius)),
                  max(0, math.floor(centre[1] - 1.25 * radius)),
                  min(image.width, math.ceil(centre[0] + 1.25 * radius)),
                  min(image.height, math.ceil(centre[1] + 1.25 * radius)))
    with image.crop(local_rect) as crop:
        local = detector.detect(crop)
    refined = _head_region(local, local_rect, outlines, image.size)
    evidence.update(localization=local, coarse_region=coarse, refined_region=refined)
    if (refined is None or np.linalg.norm(np.asarray(refined['centre']) - centre) > .3 * radius
            or not .6 <= refined['radius'] / radius <= 1.65):
        evidence['reason'] = 'head_unverified'
        return evidence
    centre = (np.asarray(centre) + refined['centre']) / 2
    radius = (radius + refined['radius']) / 2
    scale = min(1., 768 / (2 * radius + 2))
    score = _region_score(image, animal, centre, radius, scale)
    evidence['head'] = {'centre': (centre / image.size).tolist(), 'radius': radius,
                        'head_score': score, 'verified': True, 'observation_scale': scale}
    evidence['reason'] = None if score is not None else 'head_detail_insufficient'
    if score is not None:
        evidence['score'] = score
    return evidence


def score_pandas(image, detections, min_area_percent=1, *, detector=None):
    if not math.isfinite(min_area_percent) or not 0 <= min_area_percent <= 100:
        raise ValueError('Invalid minimum panda area')
    # 共用原图分割轮廓提取；鸟类的整身完整性与评分结论不会用于熊猫。
    segmented = score_detections(image, detections, min_area_percent)
    animals = []
    detector = detector if detector is not None else PandaLandmarkDetector()
    for raw in segmented['birds']:
        animal = {key: raw[key] for key in ('bbox', 'confidence', 'width', 'height', 'mask_outline', 'area_percent')}
        if 'frame_margin' in raw:
            animal['frame_margin'] = raw['frame_margin']
        animal.update(sharpness=None, focus_score=None, focus_verified=False,
                      focus_check_version=FOCUS_CHECK_VERSION, reason=None)
        if animal['area_percent'] + 1e-9 < min_area_percent:
            animal.update(reason='below_min_area', exclusion_reason='below_min_area')
        else:
            evidence = head_evidence(image, animal, detector)
            animal.update(focus_evidence=evidence, sharpness=evidence.get('score'),
                          focus_score=evidence.get('score'), focus_verified=evidence.get('score') is not None,
                          reason=evidence['reason'])
        animals.append(animal)
    valid = [(i, animal) for i, animal in enumerate(animals) if animal['focus_verified']]
    best_index = max(valid, key=lambda item: item[1]['sharpness'])[0] if valid else None
    best = animals[best_index] if best_index is not None else None
    return assess_result({
        'width': image.width, 'height': image.height, 'pandas': animals, 'count': len(animals),
        'score_basis': 'panda_head', 'candidate_species': 'bear', 'species_scope': 'user_selected_panda',
        'status': 'scored' if best else ('unjudgeable' if animals else 'no_panda'),
        'score': best['sharpness'] if best else None, 'bbox': best['bbox'] if best else None,
        'best_index': best_index, 'min_area_percent': min_area_percent,
        'eligible_count': len(valid),
        'excluded_small_count': sum(a['reason'] == 'below_min_area' for a in animals),
        'focus_unverified_count': sum(a['reason'] not in (None, 'below_min_area') for a in animals),
    })


def assess_result(result, *, current=True):
    result = dict(result)
    reason = ('stale' if result.get('stale') else 'outdated' if result.get('outdated') else
              'unavailable' if not current or result.get('status') in (None, 'error') else None)
    animals = [dict(a) for a in result.get('pandas', [])]
    measured = []
    for index, animal in enumerate(animals):
        evidence = animal.get('focus_evidence') or {}
        head = evidence.get('head') or {}
        score = head.get('head_score')
        centre, radius = head.get('centre'), head.get('radius')
        valid = (not reason and animal.get('focus_verified')
                 and animal.get('focus_check_version') == FOCUS_CHECK_VERSION
                 and (evidence.get('landmarks') or {}).get('model') == LANDMARK_MODEL_ID
                 and head.get('verified') is True and not evidence.get('reason')
                 and isinstance(centre, (list, tuple)) and len(centre) == 2
                 and all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in centre)
                 and isinstance(radius, (int, float)) and math.isfinite(radius) and radius >= 24
                 and isinstance(score, (int, float)) and math.isfinite(score) and 0 <= score <= 10)
        score = round(score, 2) if valid else None
        animal.update(focus_score=score, sharpness=score, assessment='review',
                      assessment_reason=reason or animal.get('reason') or 'head_unverified')
        if score is not None:
            measured.append((index, score))
            animal['assessment'] = 'pass' if score >= 7.5 else ('fail' if score <= 3 else 'review')
            animal['assessment_reason'] = ('complete_and_clear' if score >= 7.5 else
                                           'head_blurred' if score <= 3 else 'focus_borderline')
    best_index, score = max(measured, key=lambda item: item[1]) if measured else (None, None)
    best = animals[best_index] if best_index is not None else None
    result.update(pandas=animals, score=score, focus_score=score, focus_score_index=best_index,
                  best_index=best_index, bbox=best['bbox'] if best else None,
                  assessment_index=best_index, assessment=best['assessment'] if best else 'review',
                  assessment_reason=best['assessment_reason'] if best else
                  reason or (animals[0].get('reason') if animals else None) or 'no_eligible_panda',
                  assessment_version=FOCUS_CHECK_VERSION,
                  assessment_counts={status: sum(a['assessment'] == status for a in animals)
                                     for status in ('pass', 'fail', 'review')})
    return result
