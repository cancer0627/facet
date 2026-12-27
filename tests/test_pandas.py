"""熊猫手选范围、权限、独立结果，以及头部优先和不确定不评分的验证。"""

import copy
import json
import os
import time
from contextlib import contextmanager
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from db.schema import init_database
from models.panda_detector import PandaDetector
from models.panda_focus import FOCUS_CHECK_VERSION, _head_region, assess_result, head_evidence, score_pandas
from models.panda_landmarks import LANDMARK_MODEL_ID, PandaLandmarkLoadError
from processing.panda_detection import connect, get_job, run_job, source_signature, result_version


def measured_result(head_score=8):
    return {'status': 'scored', 'width': 1000, 'height': 1000, 'count': 1, 'best_index': 0,
            'score_basis': 'panda_head',
            'pandas': [{'bbox': [0, 0, .9, .9], 'focus_verified': True,
                        'focus_check_version': FOCUS_CHECK_VERSION,
                        'focus_evidence': {'reason': None, 'landmarks': {'model': LANDMARK_MODEL_ID},
                                           'head': {'centre': [.5, .5], 'radius': 200,
                                                    'verified': True, 'head_score': head_score}}}]}


def test_panda_body_model_uses_bear_candidates_for_user_confirmed_photos():
    assert PandaDetector.species == 'bear'


def test_blurred_head_cannot_be_compensated_by_sharp_body():
    result = measured_result(2)
    result['pandas'][0]['sharpness'] = 9.3
    result = assess_result(result)
    assert result['focus_score'] == 2
    assert result['assessment'] == 'fail'
    assert result['assessment_reason'] == 'head_blurred'


def test_body_clipping_does_not_disqualify_verified_panda_head():
    result = assess_result(measured_result())
    assert result['focus_score'] == 8 and result['assessment'] == 'pass'


@pytest.mark.parametrize('flag', ['stale', 'outdated'])
def test_changed_original_or_rule_never_displays_old_score(flag):
    result = measured_result()
    result[flag] = True
    result = assess_result(result)
    assert result['score'] is None and result['pandas'][0]['focus_score'] is None
    assert result['assessment_reason'] == flag


@pytest.mark.parametrize('value', [None, float('nan'), float('inf'), -1, 11])
def test_missing_or_invalid_head_measurement_is_not_filled_with_body_score(value):
    result = measured_result()
    result['score'] = result['pandas'][0]['sharpness'] = 9.3
    result['pandas'][0]['focus_evidence']['head']['head_score'] = value
    assert assess_result(result)['score'] is None


def pose(points=None, confidence=None):
    points = copy.deepcopy(points) if points is not None else [[.5, .5] for _ in range(17)]
    if points[:3] == [[.5, .5]] * 3:
        points[:3] = [[.4, .45], [.6, .45], [.5, .6]]
    confidence = confidence if confidence is not None else [1] * 17
    return {'points': copy.deepcopy(points), 'views': [copy.deepcopy(points), copy.deepcopy(points)],
            'visibility': confidence, 'view_visibility': [confidence, confidence], 'model': LANDMARK_MODEL_ID}


def known_animal():
    return {'bbox': [0, 0, 1, 1], 'mask_outline': [[[0, 0], [1, 0], [1, 1], [0, 1]]]}


def localized_pair(coarse=None):
    import math
    coarse = coarse if coarse is not None else pose()
    head = _head_region(coarse, (0, 0, 1000, 1000), known_animal()['mask_outline'], (1000, 1000))
    cx, cy = head['centre']
    radius = 1.25 * head['radius']
    rect = (max(0, math.floor(cx - radius)), max(0, math.floor(cy - radius)),
            min(1000, math.ceil(cx + radius)), min(1000, math.ceil(cy + radius)))
    local = copy.deepcopy(coarse)
    for key in ('points', 'views'):
        points = np.asarray(coarse[key]) * 1000
        local[key] = ((points - rect[:2]) / [rect[2] - rect[0], rect[3] - rect[1]]).tolist()
    return coarse, local


def test_neck_disagreement_and_missing_eye_do_not_block_stable_head():
    coarse = pose()
    coarse['views'][1][3] = [0, 0]
    coarse['visibility'][3] = 0
    coarse['visibility'][0] = 0
    detector = Mock()
    detector.detect.side_effect = localized_pair(coarse)
    with patch('models.panda_focus._region_score', return_value=8.5) as score:
        result = head_evidence(Image.new('RGB', (1000, 1000)), known_animal(), detector)
    assert result['score'] == 8.5 and result['head']['verified']
    assert result['reason'] is None and 'eyes' not in result
    score.assert_called_once()


def test_head_consensus_does_not_require_precise_individual_eye_agreement():
    coarse = pose()
    coarse['views'][1][0], coarse['views'][1][1] = coarse['views'][1][1], coarse['views'][1][0]
    assert _head_region(coarse, (0, 0, 1000, 1000), known_animal()['mask_outline'], (1000, 1000))


def test_unstable_head_region_is_not_replaced_by_body_detail():
    coarse, local = localized_pair()
    local['views'] = (np.asarray(local['views']) + [.3, 0]).tolist()
    detector = Mock()
    detector.detect.side_effect = [coarse, local]
    with patch('models.panda_focus._region_score') as score:
        result = head_evidence(Image.new('RGB', (1000, 1000)), known_animal(), detector)
    assert result['reason'] == 'head_unverified' and 'score' not in result
    score.assert_not_called()


def test_unknown_or_degenerate_head_never_triggers_measurement():
    detector = Mock()
    landmarks = pose()
    landmarks['views'] = [[[.5, .5]] * 17] * 2
    detector.detect.return_value = landmarks
    with patch('models.panda_focus._region_score') as score:
        result = head_evidence(Image.new('RGB', (1000, 1000)), known_animal(), detector)
    assert result['reason'] == 'head_unlocalized'
    score.assert_not_called()


def test_size_filter_and_no_panda_never_load_head_model():
    detector = Mock()
    image = Image.new('RGB', (1000, 1000), 'gray')
    assert score_pandas(image, [], detector=detector)['status'] == 'no_panda'
    detections = [{'box': [100, 100, 200, 200], 'confidence': .9, '_mask': np.ones((64, 64), dtype=bool)}]
    result = score_pandas(image, detections, min_area_percent=3, detector=detector)
    assert result['score'] is None and result['excluded_small_count'] == 1
    detector.detect.assert_not_called()


@pytest.fixture
def library(tmp_path, monkeypatch):
    from api.routers import pandas, tasks
    db = str(tmp_path / 'pandas.db')
    init_database(db)
    paths = []
    for index in range(3):
        path = str(tmp_path / f'photo-{index}.jpg')
        Image.new('RGB', (200, 200), 'gray').save(path)
        paths.append(path)
    with connect(db) as conn:
        conn.executemany('INSERT INTO photos (path,filename,category,aggregate,star_rating,bird_sharpness) '
                         'VALUES (?,?,?,?,?,?)', [(p, p.rsplit('/', 1)[-1], 'wildlife', 7.5, 4, 6.5) for p in paths])

    @contextmanager
    def get_db():
        with connect(db) as conn:
            yield conn

    monkeypatch.setattr(pandas, 'DEFAULT_DB_PATH', db)
    monkeypatch.setattr(pandas, 'get_db', get_db)
    monkeypatch.setattr(pandas, 'get_visibility_clause', lambda user_id: ('1=1', []))
    monkeypatch.setattr(pandas, '_processes', {})
    monkeypatch.setattr(tasks, 'DEFAULT_DB_PATH', db)
    monkeypatch.setattr(tasks, 'get_db', get_db)
    monkeypatch.setattr('facet.library_job_holder', lambda db: None)
    monkeypatch.setattr('api.routers.scan._recompute_conflict_detail', lambda: None)
    return db, paths


def seed_job(db, paths, job_id='test-job', owner='test', cancel=False):
    with connect(db) as conn:
        conn.execute('INSERT INTO panda_detection_jobs '
                     '(id,user_id,status,phase,total,paths_json,options_json,created_at,updated_at,pid,cancel_requested) '
                     'VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                     (job_id, owner, 'queued', 'preparing', len(paths), json.dumps(paths),
                      json.dumps({'tiled': False, 'recompute': False, 'min_area_percent': 1}),
                      time.time(), time.time(), os.getpid(), int(cancel)))


class FakeDetector:
    def __init__(self, **kwargs):
        pass

    def load(self):
        pass

    def detect(self, image):
        return []


def test_worker_processes_only_selection_preserves_category_rating_and_bird_result(library):
    db, paths = library
    seed_job(db, paths[:1])
    run_job(db, 'test-job', FakeDetector, Image.open, str)
    assert get_job(db, 'test-job')['succeeded'] == 1
    with connect(db) as conn:
        rows = conn.execute('SELECT category,aggregate,star_rating,bird_sharpness,panda_status FROM photos ORDER BY path').fetchall()
    assert [row['panda_status'] for row in rows] == ['no_panda', None, None]
    assert all(tuple(row)[:4] == ('wildlife', 7.5, 4, 6.5) for row in rows)
    seed_job(db, paths[:1], 'cached')
    run_job(db, 'cached', Mock(side_effect=AssertionError('cached model')), Image.open, str)
    assert get_job(db, 'cached')['skipped'] == 1
    with open(paths[0], 'ab') as file:
        file.write(b'changed')
    seed_job(db, paths[:1], 'changed')
    run_job(db, 'changed', FakeDetector, Image.open, str)
    assert get_job(db, 'changed')['succeeded'] == 1


def test_cancelled_job_leaves_unprocessed_photos_untouched(library):
    db, paths = library
    seed_job(db, paths, cancel=True)
    run_job(db, 'test-job', Mock(side_effect=AssertionError('cancelled model')), Image.open, str)
    job = get_job(db, 'test-job')
    assert job['status'] == 'cancelled' and job['completed'] == 0


def test_model_load_failure_stops_without_overwriting_photo(library):
    db, paths = library
    seed_job(db, paths)
    with patch.object(FakeDetector, 'load', side_effect=RuntimeError('offline')):
        run_job(db, 'test-job', FakeDetector, Image.open, str)
    assert get_job(db, 'test-job')['status'] == 'failed'
    with connect(db) as conn:
        assert conn.execute('SELECT count(*) FROM photos WHERE panda_status IS NOT NULL').fetchone()[0] == 0


def test_start_uses_exact_selection_and_deduplicates(library, edition_client):
    db, paths = library
    process = Mock(pid=os.getpid())
    process.poll.return_value = None
    with patch('api.routers.pandas.subprocess.Popen', return_value=process) as spawn, patch('api.routers.pandas.threading.Thread'):
        response = edition_client.post('/api/pandas/jobs', json={'paths': [paths[0], paths[1], paths[0]]})
    assert response.status_code == 200, response.text
    job = get_job(db, response.json()['id'])
    assert json.loads(job['paths_json']) == paths[:2]
    assert 'processing.panda_detection' in spawn.call_args.args[0]


@pytest.mark.parametrize('threshold', [-1, 101, 'nan', 'inf'])
def test_invalid_threshold_never_starts_worker(library, edition_client, threshold):
    _, paths = library
    with patch('api.routers.pandas.subprocess.Popen') as spawn:
        response = edition_client.post('/api/pandas/jobs', json={'paths': paths[:1], 'min_area_percent': threshold})
    assert response.status_code == 422
    spawn.assert_not_called()


def test_job_owner_is_required_for_status_cancellation_and_gallery_scope(library, edition_client):
    from api.routers.gallery import _build_gallery_where
    db, paths = library
    seed_job(db, paths, owner='another')
    assert edition_client.get('/api/pandas/jobs/test-job').status_code == 404
    assert edition_client.post('/api/pandas/jobs/test-job/cancel', json={'confirm': True}).status_code == 404
    assert get_job(db, 'test-job')['cancel_requested'] == 0
    with connect(db) as conn:
        clauses, params = _build_gallery_where({'panda_job': 'test-job'}, conn, user_id='test')
        assert conn.execute('SELECT path FROM photos WHERE '+' AND '.join(clauses), params).fetchall() == []


def test_background_task_uses_panda_kind_and_can_cancel_owned_job(library, edition_client):
    db, paths = library
    seed_job(db, paths)
    response = edition_client.get('/api/tasks')
    assert response.status_code == 200, response.text
    task = next(task for task in response.json()['tasks'] if task['id'] == 'test-job')
    assert task['kind'] == 'pandas' and task['can_terminate']
    response = edition_client.post('/api/tasks/test-job/terminate', json={'confirm': True})
    assert response.status_code == 200, response.text
    assert get_job(db, 'test-job')['cancel_requested'] == 1


def test_photo_and_preview_reject_changed_original(library, edition_client, monkeypatch):
    from processing.panda_detection import save_result
    db, paths = library
    monkeypatch.setattr('api.path_validation.resolve_photo_disk_path', lambda path: path)
    result = measured_result()
    save_result(db, paths[0], result, source_signature(paths[0]), result_version(False))
    response = edition_client.get('/api/pandas/photo', params={'path': paths[0]})
    assert response.status_code == 200 and response.json()['focus_score'] == 8
    assert edition_client.get('/api/pandas/preview', params={'path': paths[0]}).status_code == 200
    with open(paths[0], 'ab') as file:
        file.write(b'changed')
    response = edition_client.get('/api/pandas/photo', params={'path': paths[0]})
    assert response.json()['stale'] and response.json()['focus_score'] is None
    assert edition_client.get('/api/pandas/preview', params={'path': paths[0]}).status_code == 409


def test_real_head_blur_lowers_score_even_with_sharp_body():
    from PIL import ImageFilter
    yy, xx = np.indices((1000, 1000))
    pixels = (((xx // 16) % 2) * 200 + 20).astype('uint8')
    image = Image.fromarray(pixels).convert('RGB')
    blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(4)))
    region = (xx - 500) ** 2 + (yy - 525) ** 2 <= 340 ** 2
    mixed = np.asarray(image).copy()
    mixed[region] = blurred[region]

    def measure(original):
        detector = Mock()
        detector.detect.side_effect = localized_pair()
        return head_evidence(original, known_animal(), detector)

    sharp = measure(image)
    soft_head = measure(Image.fromarray(mixed))
    assert sharp['score'] > 8
    assert soft_head.get('score') is None or soft_head['score'] < 3
    assert soft_head['head']['head_score'] == soft_head.get('score')


def test_head_eye_model_failure_preserves_existing_result_and_stops(library):
    from processing.panda_detection import save_result
    db, paths = library
    seed_job(db, paths)
    save_result(db, paths[0], measured_result(), source_signature(paths[0]), 'old-version')
    with patch('processing.panda_detection.score_pandas', side_effect=PandaLandmarkLoadError('offline')):
        run_job(db, 'test-job', FakeDetector, Image.open, str)
    assert get_job(db, 'test-job')['status'] == 'failed'
    with connect(db) as conn:
        row = conn.execute('SELECT panda_status,panda_version FROM photos WHERE path=?', (paths[0],)).fetchone()
    assert tuple(row) == ('scored', 'old-version')


def test_old_eye_scores_and_unverified_head_cannot_reuse_a_high_score():
    old = measured_result()
    animal = old['pandas'][0]
    animal['focus_check_version'] = 'panda-head-eye-v1'
    animal['focus_evidence']['eyes'] = [{'eye_score': 9.3, 'head_score': 9.3}]
    assert assess_result(old)['focus_score'] is None
    result = measured_result()
    result['pandas'][0]['focus_evidence']['head']['verified'] = False
    assert assess_result(result)['focus_score'] is None


def test_panda_sort_ranges_and_status_use_only_current_panda_results(library):
    from api.routers.gallery import _build_gallery_where, _resolve_order_by
    from processing.panda_detection import save_result
    db, paths = library
    save_result(db, paths[0], {**measured_result(), 'score': 8}, source_signature(paths[0]), result_version(False))
    save_result(db, paths[1], {**measured_result(), 'score': 9}, source_signature(paths[1]), 'old-version')
    with connect(db) as conn:
        clauses, params = _build_gallery_where({'min_panda_sharpness': '7', 'panda_status': 'scored'}, conn, user_id='test')
        rows = conn.execute('SELECT path FROM photos WHERE '+' AND '.join(clauses), params).fetchall()
        assert [row['path'] for row in rows] == paths[:1]
        for direction in ('ASC', 'DESC'):
            order = _resolve_order_by({'sort': 'panda_sharpness', 'dir': direction})
            rows = conn.execute('SELECT path FROM photos ORDER BY '+order).fetchall()
            assert rows[0]['path'] == paths[0]


def test_old_head_eye_rule_is_recomputed_without_forcing(library):
    from processing.panda_detection import save_result
    db, paths = library
    old_version = result_version(False).replace('panda-head-v2', 'panda-head-eye-v1')
    save_result(db, paths[0], measured_result(), source_signature(paths[0]), old_version)
    seed_job(db, paths[:1])
    run_job(db, 'test-job', FakeDetector, Image.open, str)
    job = get_job(db, 'test-job')
    assert job['succeeded'] == 1 and job['skipped'] == 0
    with connect(db) as conn:
        row = conn.execute('SELECT panda_status,panda_version FROM photos WHERE path=?', (paths[0],)).fetchone()
    assert row['panda_status'] == 'no_panda'
    assert row['panda_version'] == result_version(False)


def test_old_eye_result_is_outdated_and_not_shown_as_head_score(library, edition_client, monkeypatch):
    from processing.panda_detection import save_result
    db, paths = library
    monkeypatch.setattr('api.path_validation.resolve_photo_disk_path', lambda path: path)
    result = measured_result()
    result['pandas'][0]['focus_check_version'] = 'panda-head-eye-v1'
    old_version = result_version(False).replace('panda-head-v2', 'panda-head-eye-v1')
    save_result(db, paths[0], result, source_signature(paths[0]), old_version)
    response = edition_client.get('/api/pandas/photo', params={'path': paths[0]})
    assert response.status_code == 200
    assert response.json()['outdated'] and response.json()['focus_score'] is None
    assert response.json()['pandas'][0]['focus_score'] is None


def test_preview_draws_only_the_current_head_region(library, edition_client, monkeypatch):
    from io import BytesIO
    from processing.panda_detection import save_result
    db, paths = library
    monkeypatch.setattr('api.path_validation.resolve_photo_disk_path', lambda path: path)
    result = measured_result()
    result['pandas'][0]['focus_evidence']['head']['radius'] = 40
    for version, should_draw in [(FOCUS_CHECK_VERSION, True), ('panda-head-eye-v1', False)]:
        result['pandas'][0]['focus_check_version'] = version
        save_result(db, paths[0], result, source_signature(paths[0]), result_version(False))
        response = edition_client.get('/api/pandas/preview', params={'path': paths[0], 'index': 0})
        assert response.status_code == 200
        with Image.open(BytesIO(response.content)) as preview:
            pixels = np.asarray(preview).astype(int)
        blue = (pixels[:, :, 2] > pixels[:, :, 0] + 40) & (pixels[:, :, 2] > pixels[:, :, 1] + 20)
        assert bool(blue.any()) == should_draw
