"""Ranking invariants for the shared keeper heuristic."""
import pytest

from processing.burst_score import compute_burst_score, rank_photos, recommendation


@pytest.mark.parametrize('profile,metric', [
    ({'category': 'macro'}, 'subject_sharpness'),
    ({'category': 'portrait', 'face_count': 1}, 'eye_sharpness'),
    ({'category': 'bird', 'animal_head_sharpness': 8, 'subject_sharpness': 8}, 'animal_eye_sharpness'),
])
def test_focus_gate_then_composite(profile, metric):
    photos = [dict(profile, path=path, aggregate=score, **{metric: detail})
              for path, score, detail in [('sharp', 5, 9), ('best', 7, 8.5), ('soft', 10, 4)]]
    ranked = rank_photos(photos)
    assert [p['path'] for p in ranked] == ['best', 'sharp', 'soft']
    assert ranked[-1]['below_focus_threshold']
    assert ranked[-1]['burst_score'] == round(compute_burst_score(photos[-1]), 2)


def test_focus_gate_boundary_and_missing_detail():
    photos = [dict(path='a', aggregate=7, subject_sharpness=9),
              dict(path='b', aggregate=9, subject_sharpness=7)]
    ranked = rank_photos(photos)
    assert ranked[0]['path'] == 'a'
    assert recommendation(ranked)['score_gap'] == 0
    for score in (None, float('nan'), 7.01):
        photos[1]['subject_sharpness'] = score
        assert rank_photos(photos)[0]['path'] == 'b'


def test_stable_tie_and_review():
    photos = [{'path': path, 'aggregate': 7} for path in ('b', 'a')]
    ranked = rank_photos(photos)
    assert ranked == rank_photos(reversed(photos))
    assert ranked[0]['path'] == 'a'
    assert recommendation(ranked) == {
        'runner_up_path': 'b', 'score_gap': 0, 'selection_confidence': 'review'}
    assert 'burst_score' not in photos[0]
    assert recommendation(rank_photos([dict(p, aggregate=i * 4) for i, p in enumerate(photos)]))[
        'selection_confidence'] == 'review'


def test_invalid_or_missing_metrics():
    assert compute_burst_score({'is_blink': 0}) == 0
    assert compute_burst_score({'aggregate': 8, 'aesthetic': float('nan')}) == 8
    assert compute_burst_score({'aggregate': 8, 'face_count': 0, 'eyes_open_score': 0}) == 8
    assert compute_burst_score({'aggregate': 8, 'face_count': 1, 'eye_sharpness': 0}) == 8


def test_portrait_expression_and_eyes_win():
    base = dict(face_count=1, aggregate=8, tech_sharpness=7)
    strong = dict(base, expression_score=9, eyes_open_score=9, eye_sharpness=9)
    for key in ('expression_score', 'eyes_open_score', 'eye_sharpness'):
        assert compute_burst_score(strong) > compute_burst_score({**strong, key: 2})


def test_subject_profiles_change_the_winner():
    photos = [dict(path='sharp', aggregate=7, tech_sharpness=10, aesthetic=7, comp_score=4),
              dict(path='composed', aggregate=7, tech_sharpness=6, aesthetic=8, comp_score=10)]
    for category, expected in [('sports', 'sharp'), ('wildlife', 'sharp'), ('landscape', 'composed')]:
        ranked = rank_photos([dict(p, category=category) for p in photos])
        assert ranked[0]['path'] == expected


def test_animal_detail_prioritizes_subject_and_respects_group_category():
    for category in ('wildlife', 'bird'):
        animal = dict(path='animal', category=category, tech_sharpness=2,
                      subject_sharpness=7, subject_prominence=4)
        assert compute_burst_score(animal) == pytest.approx(6)
        background = dict(animal, path='grass', category='macro', tech_sharpness=9, subject_sharpness=1)
        ranked = rank_photos([animal, background, dict(animal, path='other')])
        assert ranked[-1]['path'] == 'grass'
        assert ranked[-1]['burst_score'] == 2.6
        assert compute_burst_score(dict(animal, category='sports')) == 2


def test_animal_detail_fallbacks():
    base = dict(category='wildlife', tech_sharpness=3)
    for subject in (None, float('nan'), float('inf')):
        assert compute_burst_score(dict(base, subject_sharpness=subject)) == pytest.approx(3)
    assert compute_burst_score(dict(base, subject_sharpness=5, subject_prominence=0)) == pytest.approx(3)
    assert compute_burst_score(dict(base, subject_sharpness=0, subject_prominence=4)) == pytest.approx(0.6)
    assert compute_burst_score(dict(base, subject_sharpness=8, tech_sharpness=None)) == 8


def test_mixed_categories_compare_under_majority_category():
    from config import ScoringConfig
    from config_resolve import defaults_path
    from processing.scorer import score_aggregate_for_category

    config = ScoringConfig(defaults_path(), validate=False)
    base = dict(aesthetic=7, comp_score=5, tech_sharpness=8, exposure_score=8)
    photos = [dict(base, path='a', category='landscape', aggregate=9),
              dict(base, path='b', category='architecture', aggregate=1),
              dict(base, path='c', category='architecture', aggregate=7)]
    ranked = rank_photos(photos, config=config)
    assert ranked == rank_photos(reversed(photos), config=config)
    assert {p['scoring_category'] for p in ranked} == {'architecture'}
    assert {p['culling_aggregate'] for p in ranked} == {
        round(score_aggregate_for_category(base, config, 'architecture'), 2)
    }
    assert len({p['burst_score'] for p in ranked}) == 1
    assert ranked[0]['category'] == 'landscape'
    assert ranked[0]['aggregate'] == 9


def test_category_tie_flags_group_review_even_with_large_score_gap():
    photos = [{'path': 'a', 'category': 'landscape', 'tech_sharpness': 9},
              {'path': 'b', 'category': 'wildlife', 'tech_sharpness': 4},
              {'path': 'c', 'category': 'default', 'tech_sharpness': 1}]
    ranked = rank_photos(photos)
    assert {p['scoring_category'] for p in ranked} == {'default'}
    assert ranked[0]['category_conflict']
    assert recommendation(ranked)['selection_confidence'] == 'review'
    assert recommendation(ranked)['score_gap'] == 5


def test_missing_face_does_not_change_group_profile():
    photos = [dict(path='a', category='portrait', aggregate=8, tech_sharpness=3, face_count=1),
              dict(path='b', category='portrait', aggregate=8, tech_sharpness=3, face_count=0)]
    a, b = rank_photos(photos)
    assert a['burst_score'] == b['burst_score']
