"""Conservative preview settings derived from stored metrics, never applied to files."""

import math

from processing.edit_potential import DARK_CATEGORIES, gain_terms


def _number(photo, key, maximum=1):
    try:
        value = float(photo.get(key))
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) and 0 <= value <= maximum else None


def build_edit_plan(photo):
    """EV is relative to the original. Points use a Facet scale, not editor presets."""
    adjustments = []
    warnings = []

    def suggest(control, value, reason, metric, observed):
        adjustments.append(dict(control=control, value=value, reason=reason,
                                unit='EV' if control == 'exposure' else 'points',
                                metric=metric, observed=observed))

    luminance = _number(photo, 'mean_luminance')
    highlights = _number(photo, 'highlight_clipped')
    shadows = _number(photo, 'shadow_clipped')
    noise = _number(photo, 'noise_sigma', math.inf)
    contrast = _number(photo, 'contrast_score', 10)
    saturation = _number(photo, 'mean_saturation')
    stylized = (photo.get('category') in DARK_CATEGORIES
                or _number(photo, 'is_silhouette') == 1)

    # These flags describe histogram tails, not proven loss of RAW detail.
    if highlights == 1:
        warnings.append('check_highlights')
        if not stylized:
            suggest('highlights', -20, 'bright_areas', 'highlight_clipped', highlights)
    if shadows == 1 and not stylized:
        warnings.append('check_shadows')
        suggest('shadows', 10 if noise is None or noise > 4 else 20,
                'dark_areas', 'shadow_clipped', shadows)
    if not stylized and luminance is not None and highlights == shadows == 0:
        if luminance < 0.32:
            suggest('exposure', 0.5 if luminance < 0.2 else 0.25,
                    'low_light', 'mean_luminance', luminance)
        elif luminance > 0.68:
            suggest('exposure', -0.5 if luminance > 0.8 else -0.25,
                    'high_light', 'mean_luminance', luminance)
        if contrast is not None and contrast < 5:
            suggest('contrast', 10, 'flat', 'contrast_score', contrast)
    if (not stylized and _number(photo, 'is_monochrome') == 0
            and saturation is not None and 0 < saturation < 0.15):
        suggest('vibrance', 8, 'muted', 'mean_saturation', saturation)
    if noise is not None and noise > 4:
        suggest('noise_reduction', 20 if noise > 8 else 10, 'noise', 'noise_sigma', noise)
    plan = dict(profile='facet-preview-v1', adjustments=adjustments, warnings=warnings)
    score = _number(photo, 'potential_score', 10)
    if score is not None:
        terms = gain_terms(_number(photo, 'exposure_score', 10), contrast, noise, stylized)
        contributions = {key: value * weight for key, (value, weight) in terms.items() if value}
        focus = max(contributions, key=contributions.get, default='review_detail')
        if stylized and focus in ('try_exposure', 'try_contrast'):
            focus = 'keep_mood'
        level = 'high' if score >= 6 else 'medium' if score >= 3 else 'low'
        plan['potential'] = dict(score=score, level=level, focus=focus)
    return plan
