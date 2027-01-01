import pytest

from processing.edit_advisor import build_edit_plan


def controls(**photo):
    return {item['control']: item['value'] for item in build_edit_plan(photo)['adjustments']}


def test_missing_or_invalid_measurements():
    assert 'potential' not in build_edit_plan({})
    assert controls() == {}
    assert controls(noise_sigma='nan', contrast_score=-1, mean_luminance=2,
                    highlight_clipped=0, shadow_clipped=0) == {}
    assert controls(mean_luminance=0.1, mean_saturation=0.05) == {}


@pytest.mark.parametrize('score,level', [(0, 'low'), (2.99, 'low'), (3, 'medium'),
                                         (5.99, 'medium'), (6, 'high'), (10, 'high')])
def test_potential_always_has_guidance_without_slider_rules(score, level):
    plan = build_edit_plan(dict(potential_score=score, exposure_score=9.28, contrast_score=8.94))
    assert not plan['adjustments'] and not plan['warnings']
    assert plan['potential'] == dict(score=score, level=level, focus='try_exposure')


@pytest.mark.parametrize('signals,focus', [
    ({}, 'review_detail'),
    (dict(exposure_score=10, contrast_score=5), 'try_contrast'),
    (dict(noise_sigma=5, contrast_score=9), 'try_denoise'),
    (dict(category='night', exposure_score=5), 'keep_mood'),
])
def test_potential_guidance_uses_score_signals(signals, focus):
    assert build_edit_plan(dict(potential_score=4, **signals))['potential']['focus'] == focus


@pytest.mark.parametrize('category', ['night', 'astro', 'concert', 'silhouette'])
def test_preserve_intentional_dark_scenes(category):
    assert controls(category=category, mean_luminance=0.1, shadow_clipped=1,
                    highlight_clipped=1, noise_sigma=9) == {'noise_reduction': 20}


def test_local_tones_take_precedence():
    photo = dict(highlight_clipped=1, shadow_clipped=1, mean_luminance=0.2,
                 contrast_score=3, noise_sigma=6)
    assert controls(**photo) == {'highlights': -20, 'shadows': 10, 'noise_reduction': 10}
    assert build_edit_plan(photo)['warnings'] == ['check_highlights', 'check_shadows']


def test_tone_and_color():
    photo = dict(mean_luminance=0.85, contrast_score=4, highlight_clipped=0,
                 shadow_clipped=0, mean_saturation=0.1, is_monochrome='0')
    assert controls(**photo) == {'exposure': -0.5, 'contrast': 10, 'vibrance': 8}
    assert 'vibrance' not in controls(**dict(photo, is_monochrome='1'))
    assert controls(**dict(photo, is_silhouette=1)) == {}
