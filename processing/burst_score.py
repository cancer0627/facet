"""Shared 0–10 keeper scoring for scans, culling feeds and ranker evaluation."""

from collections import Counter
from math import isfinite

DEFAULT_BURST_WEIGHTS = (0.4, 0.25, 0.2, 0.15, 0.12, 0.15)
_WEIGHT_NAMES = ('aggregate', 'aesthetic', 'sharpness', 'blink', 'eyes', 'expression')
ANIMAL_COLUMNS = ('subject_sharpness', 'subject_prominence', 'animal_eye_sharpness', 'animal_head_sharpness')
SCORE_COLUMNS = ('aggregate', 'aesthetic', 'tech_sharpness', 'is_blink', 'face_count',
                 'eyes_open_score', 'expression_score', 'category', 'eye_sharpness',
                 'comp_score', 'learned_score') + ANIMAL_COLUMNS
# Additional stored inputs consumed by score_aggregate_for_category.
GROUP_AGGREGATE_COLUMNS = (
    'iso', 'f_stop', 'isolation_bonus', 'histogram_spread', 'noise_sigma',
    'histogram_bimodality', 'leading_lines_score', 'exposure_score', 'color_score',
    'is_monochrome', 'contrast_score', 'face_quality', 'face_sharpness',
    'power_point_score', 'mean_saturation', 'aesthetic_iaa', 'face_quality_iqa',
    'liqe_score', 'subject_placement',
    'bg_separation', 'form_symmetry', 'form_balance', 'form_edge_entropy',
    'form_fractal', 'color_harmony', 'qrealign_score', 'aesthetic_v25', 'deqa_score',
    'is_silhouette', 'shadow_clipped', 'highlight_clipped',
)
_FACE_CATEGORIES = ('portrait', 'portrait_bw', 'group_portrait', 'human_others')
_FOCUS_GAP = 2.0  # Points below the sharpest comparable detail on the 0–10 scale.


def burst_weights_from_config(cfg):
    cfg = cfg or {}
    return tuple(cfg.get('weight_' + name, default)
                 for name, default in zip(_WEIGHT_NAMES, DEFAULT_BURST_WEIGHTS))


def score_columns(conn, for_group=False):
    """Legacy databases may lack newer metrics. Never substitute a numeric zero."""
    available = {r[1] for r in conn.execute('PRAGMA table_info(photos)')}
    columns = SCORE_COLUMNS + GROUP_AGGREGATE_COLUMNS if for_group else SCORE_COLUMNS
    return ', '.join(name if name in available else f'NULL AS {name}' for name in columns)


def _metric(photo, key):
    value = photo.get(key)
    if not isinstance(value, (int, float)) or not isfinite(value):
        return None
    return min(10.0, max(0.0, value))


def _subject_detail(photo):
    # An empty mask has a neutral placeholder score.
    if _metric(photo, 'subject_prominence') != 0:
        return _metric(photo, 'subject_sharpness')
    return None


def culling_sharpness(photo, category):
    """Use subject detail for animals, including when scoring a mixed group."""
    whole = _metric(photo, 'tech_sharpness')
    if category not in ('wildlife', 'bird'):
        return whole
    subject = _subject_detail(photo)
    head = _metric(photo, 'animal_head_sharpness')
    eye = _metric(photo, 'animal_eye_sharpness')
    if head is not None:
        if eye is not None:
            local = 0.6 * eye + 0.3 * head
            return local / 0.9 if subject is None else local + 0.1 * subject
        return head if subject is None else 0.8 * head + 0.2 * subject
    if subject is None:
        return whole
    return subject if whole is None else 0.8 * subject + 0.2 * whole


def compute_burst_score(photo, weights=DEFAULT_BURST_WEIGHTS):
    """Score a photo on its own for feeds without a near-duplicate group."""
    category = photo.get('category')
    faces = photo.get('face_count') or 0
    return _score(photo, weights, _metric(photo, 'aggregate'), category, faces > 0,
                  faces > 1 or category == 'group_portrait')


def _score(photo, weights, aggregate, category, face_profile, group_portrait, *, grouped=False):
    """Treat profile factors as multipliers so disabled components stay disabled."""
    overall, beauty, detail, blink, eyes, expression = weights
    faces = photo.get('face_count') or 0
    sharpness = culling_sharpness(photo, category)
    aesthetic = _metric(photo, 'aesthetic')
    composition = _metric(photo, 'comp_score')
    if category == 'landscape':
        beauty *= 1.6
    elif category in ('wildlife', 'bird', 'sports'):
        detail *= 2
    if composition is not None:
        share = 0.5 if category == 'landscape' else 0.25
        aesthetic = (composition if aesthetic is None else
                     (1 - share) * aesthetic + share * composition)

    if face_profile:
        overall *= 0.6
        detail *= 1.4
        if group_portrait:
            blink *= 1.3
    if face_profile and faces > 0:
        eye_detail = _metric(photo, 'eye_sharpness')
        # Face analysis emits zero when landmarks or eye crops are unavailable.
        if eye_detail:
            sharpness = eye_detail if sharpness is None else 0.7 * eye_detail + 0.3 * sharpness

    terms = [(aggregate, overall), (aesthetic, beauty), (sharpness, detail)]
    if face_profile and faces > 0:
        terms.extend([(_metric(photo, 'eyes_open_score'), eyes),
                      (_metric(photo, 'expression_score'), expression)])
    # A missing blink flag conveys no evidence. A blink alone cannot establish quality.
    if not any(v is not None for v, _ in terms):
        return 0.0
    blink_flag = photo.get('is_blink')
    if (not grouped or face_profile) and (blink_flag or (blink_flag == 0 and photo.get('face_count') != 0)):
        terms.append((0.0 if blink_flag else 10.0, blink))
    valid = [(v, w) for v, w in terms if v is not None and w > 0]
    total = sum(w for _, w in valid)
    if not total:
        return 0.0
    score = sum(v * w for v, w in valid) / total
    learned = _metric(photo, 'learned_score')
    if learned is not None:
        score += (learned - 5) * 0.05
    return min(10.0, max(0.0, score))


def ranking_key(photo):
    return (bool(photo.get('below_focus_threshold')), -(photo.get('burst_score') or 0),
            photo.get('path') or '')


def _apply_focus_gate(photos, category, face_profile):
    """Compare like measurements only. Missing detail leaves the composite order intact."""
    if face_profile:
        details = [_metric(p, 'eye_sharpness') if p.get('face_count') else None for p in photos]
        if not all(details):  # Zero also means unavailable eye landmarks.
            return
    elif category in ('wildlife', 'bird') and all(
            _metric(p, 'animal_head_sharpness') is not None for p in photos):
        details = [culling_sharpness(p, category) for p in photos]
    else:
        details = [_subject_detail(p) for p in photos]
        if None in details:
            return
    cutoff = max(details) - _FOCUS_GAP
    for photo, detail in zip(photos, details):
        photo['below_focus_threshold'] = detail <= cutoff


def rank_individual_photos(photos, weights=DEFAULT_BURST_WEIGHTS):
    """Rank photos with independent categories, for chronological scenes."""
    scored = [dict(p, burst_score=round(compute_burst_score(p, weights), 2)) for p in photos]
    return sorted(scored, key=ranking_key)


def rank_photos(photos, weights=DEFAULT_BURST_WEIGHTS, *, config=None):
    """Select the category before scoring a burst or similar-photo group."""
    photos = list(photos)
    if not photos:
        return []
    categories = [p.get('category') or 'default' for p in photos]
    known = set(config.get_all_category_names()) if config is not None else set(categories)
    votes = Counter(category for category in categories if category in known and category != 'default')
    category, count = votes.most_common(1)[0] if votes else ('default', 0)
    conflict = bool(votes) and count * 2 <= sum(votes.values())
    if conflict:
        category = 'default'

    face_counts = [p.get('face_count') or 0 for p in photos]
    face_profile = (category in _FACE_CATEGORIES or
                    sum(n > 0 for n in face_counts) * 2 > len(photos))
    group_portrait = (category == 'group_portrait' or
                      sum(n > 1 for n in face_counts) * 2 > len(photos))

    if all(label == category for label in categories):
        aggregates = [_metric(p, 'aggregate') for p in photos]
    elif config is not None and all(
        any(_metric(p, key) is not None
            for key in ('aesthetic', 'tech_sharpness', 'comp_score', 'exposure_score'))
        for p in photos
    ):
        from processing.scorer import score_aggregate_for_category
        aggregates = [min(10.0, max(0.0, round(score_aggregate_for_category(p, config, category), 2)))
                      for p in photos]
    else:
        aggregates = [None] * len(photos)

    scored = []
    for photo, aggregate in zip(photos, aggregates):
        photo = dict(photo)
        photo.pop('below_focus_threshold', None)
        score = _score(photo, weights, aggregate, category, face_profile, group_portrait, grouped=True)
        photo.update(burst_score=round(score, 2), scoring_category=category,
                     category_conflict=conflict, culling_aggregate=aggregate)
        scored.append(photo)
    if weights[2] > 0:
        _apply_focus_gate(scored, category, face_profile)
    return sorted(scored, key=ranking_key)


def recommendation(ranked):
    """A small gap signals a close call, not a calibrated probability."""
    if len(ranked) < 2:
        return {}
    best, second = ranked[:2]
    gap = max(0.0, round(best['burst_score'] - second['burst_score'], 2))
    confidence = ('review' if best.get('category_conflict') or best['burst_score'] < 5 or gap < 0.2
                  else 'high' if gap >= 1 else 'medium')
    return {'runner_up_path': second['path'], 'score_gap': gap, 'selection_confidence': confidence}
