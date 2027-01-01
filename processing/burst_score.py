"""Shared 0–10 keeper scoring for scans, culling feeds and ranker evaluation."""

from collections import Counter
from math import isfinite

DEFAULT_BURST_WEIGHTS = (0.4, 0.25, 0.2, 0.15, 0.12, 0.15)
_WEIGHT_NAMES = ('aggregate', 'aesthetic', 'sharpness', 'blink', 'eyes', 'expression')
SCORE_COLUMNS = ('aggregate', 'aesthetic', 'tech_sharpness', 'is_blink', 'face_count',
                 'eyes_open_score', 'expression_score', 'category', 'eye_sharpness',
                 'comp_score', 'learned_score')
# Additional stored inputs consumed by score_aggregate_for_category.
GROUP_AGGREGATE_COLUMNS = (
    'iso', 'f_stop', 'isolation_bonus', 'histogram_spread', 'noise_sigma',
    'histogram_bimodality', 'leading_lines_score', 'exposure_score', 'color_score',
    'is_monochrome', 'contrast_score', 'face_quality', 'face_sharpness',
    'power_point_score', 'mean_saturation', 'aesthetic_iaa', 'face_quality_iqa',
    'liqe_score', 'subject_sharpness', 'subject_prominence', 'subject_placement',
    'bg_separation', 'form_symmetry', 'form_balance', 'form_edge_entropy',
    'form_fractal', 'color_harmony', 'qrealign_score', 'aesthetic_v25', 'deqa_score',
    'is_silhouette', 'shadow_clipped', 'highlight_clipped',
)
_FACE_CATEGORIES = ('portrait', 'portrait_bw', 'group_portrait', 'human_others')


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
    sharpness = _metric(photo, 'tech_sharpness')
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
    return (-(photo.get('burst_score') or 0), photo.get('path') or '')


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
        score = _score(photo, weights, aggregate, category, face_profile, group_portrait, grouped=True)
        scored.append(dict(photo, burst_score=round(score, 2), scoring_category=category,
                           category_conflict=conflict, culling_aggregate=aggregate))
    return sorted(scored, key=ranking_key)


def recommendation(ranked):
    """A small gap signals a close call, not a calibrated probability."""
    if len(ranked) < 2:
        return {}
    best, second = ranked[:2]
    gap = round(best['burst_score'] - second['burst_score'], 2)
    confidence = ('review' if best.get('category_conflict') or best['burst_score'] < 5 or gap < 0.2
                  else 'high' if gap >= 1 else 'medium')
    return {'runner_up_path': second['path'], 'score_gap': gap, 'selection_confidence': confidence}
