"""Shared edit potential calculation for scanning, backfill and CSV reports."""
import math
from pathlib import Path

DARK_CATEGORIES = {'night', 'astro', 'concert', 'silhouette'}
RAW_EXTENSIONS = {'.cr2', '.cr3', '.nef', '.arw', '.raf', '.rw2', '.dng', '.orf', '.srw', '.pef'}

COLUMNS = """path category aggregate exposure_score contrast_score noise_sigma comp_score
aesthetic tech_sharpness eye_sharpness face_count face_ratio face_quality is_blink
channel_clip_highlight_pct channel_clip_shadow_pct image_width image_height is_silhouette
group_type is_burst_lead burst_reviewed is_rejected""".split()


def metric(p, key, maximum=10):
    v = p.get(key)
    if isinstance(v, (float, int)) and math.isfinite(v) and 0 <= v <= maximum:
        return v
    return None


def blend(*terms):
    valid = [(v, w) for v, w in terms if v is not None]
    if valid:
        return sum(v * w for v, w in valid) / sum(w for _, w in valid)


def gain_terms(exp, contrast, noise, dark):
    """Return each adjustment's opportunity and weight for scoring and advice."""
    return {
        'try_exposure': (None if exp is None else 10 - 2 * abs(exp - 5), 2 if dark else 5),
        'try_contrast': (None if contrast is None else 10 - 2 * abs(contrast - 5), 3),
        'try_denoise': (None if noise is None else max(0, 10 - 2 * abs(noise - 5)), 2),
    }


def analyze(p):
    """0–10 heuristics, not estimates of recoverable RAW stops or future quality."""
    category = p.get('category')
    dark = p.get('is_silhouette') or category in DARK_CATEGORIES
    portrait = (p.get('face_count') or 0) > 0 and (
        (p.get('face_ratio') or 0) >= .05 or category in ('portrait', 'portrait_bw', 'group_portrait'))
    beauty, comp, detail, exp, contrast = [
        metric(p, k) for k in ('aesthetic', 'comp_score', 'tech_sharpness', 'exposure_score', 'contrast_score')]
    eye = metric(p, 'eye_sharpness') if portrait else None
    if eye:
        detail = blend((eye, 7), (detail, 3))
    face = metric(p, 'face_quality') if portrait else None
    base = blend((beauty, 35), (comp, 35 if category == 'landscape' else 25),
                 (detail, 35 if category in ('sports', 'bird', 'wildlife') else 20), (face, 20))

    # Moderate defects provide more opportunity than extreme ones.
    noise = metric(p, 'noise_sigma', math.inf)
    high = metric(p, 'channel_clip_highlight_pct', 100)
    low = metric(p, 'channel_clip_shadow_pct', 100)
    terms = gain_terms(exp, contrast, noise, dark)
    gain = blend(*terms.values())
    raw = Path(p['path']).suffix.lower() in RAW_EXTENSIONS
    w, h = (metric(p, key, 1e6) for key in ('image_width', 'image_height'))
    resolution = 5 + 5 * min(1, w * h / 12e6) if w and h else None
    recovery = blend((None if high is None else max(0, 10 - high), 3),
                     (None if low is None or dark else max(0, 10 - low / 2), 2),
                     (None if noise is None else max(0, 10 - noise * .7), 2),
                     (10 if raw else 7, 1), (resolution, 1))

    signals = [beauty, comp, detail, exp, contrast, noise, high]
    if not dark:
        signals.append(low)
    coverage = sum(v is not None for v in signals) / len(signals)
    warnings, reasons = [], []
    if portrait and p.get('is_blink'):
        warnings.append('疑似闭眼')
    if high is not None and high > 2:
        warnings.append('检查高光')
    if not dark and low is not None and low > 5:
        warnings.append('检查暗部')
    if noise is not None and noise > 8:
        warnings.append('高噪点')
    if eye and eye < 2:
        warnings.append('检查眼部对焦')
    if comp is not None and comp >= 7:
        reasons.append('构图良好')
    if (terms['try_exposure'][0] or 0) >= 6:
        reasons.append('检查曝光' if dark else '调整曝光')
    if (terms['try_contrast'][0] or 0) >= 6:
        reasons.append('调整对比度')
    if (terms['try_denoise'][0] or 0) >= 5:
        reasons.append('适度降噪')

    potential = priority = None
    grade, verdict = 'U', '数据不足'
    if (base is not None and coverage >= .5 and (exp is not None or contrast is not None)
            and (high is not None or noise is not None or (not dark and low is not None))):
        potential = round(gain * recovery / 10, 2)
        priority = round(.45 * base + .35 * potential + .20 * recovery, 2)
        # Fixed initial cutoffs near the top 1/5/15/40% of the 2,404-photo snapshot.
        # Never change a photo's grade just because --all changes the candidate set.
        grade = next(g for limit, g in [(6.5, 'S'), (6, 'A'), (5.6, 'B'), (5, 'C'), (0, 'D')]
                     if priority >= limit)
        verdict = '是' if grade in ('S', 'A', 'B') else '否'
        if warnings or coverage < .75:
            verdict = '复核'
    return [p['path'], category, p.get('aggregate'), potential, '、'.join(warnings), verdict,
            *[round(v, 2) if v is not None else None for v in (base, gain, recovery)],
            priority, grade, f'{coverage:.0%}', '、'.join(reasons)]


def potential_score(photo):
    """Fourth CSV column, independent of group membership or editing priority."""
    return analyze(photo)[3]


def refresh_potential(conn, paths=None):
    """Refresh persisted metrics in the caller's transaction, without reading image BLOBs."""
    columns = ', '.join(COLUMNS)
    query = f'SELECT {columns}, potential_score FROM photos'
    if paths is None:
        rows = conn.execute(query)
    else:
        rows = (row for path in paths for row in conn.execute(query + ' WHERE path=?', (path,)))
    changes = []
    total = scored = 0
    for row in rows:
        photo = dict(zip(COLUMNS, row))
        score = potential_score(photo)
        total += 1
        scored += score is not None
        if score != row[-1]:
            changes.append((score, photo['path']))
    conn.executemany('UPDATE photos SET potential_score=? WHERE path=?', changes)
    return total, scored, len(changes)
