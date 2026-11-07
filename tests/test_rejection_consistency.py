"""Verify consistent rejection, restoration, permissions, and transaction boundaries."""

import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api import config, create_app, db_helpers
from api.auth import CurrentUser, require_auth, require_edition
from api.routers import burst_culling, faces, manual_culling, scenes
from db.schema import init_database

KEEP = '/reject-alice/keep.jpg'
REJECT = '/reject-alice/reject.jpg'
SKIP = '/reject-alice/skip.jpg'
FOREIGN = '/reject-bob/secret.jpg'
MISSING = '/reject-alice/missing.jpg'
PATHS = [KEEP, REJECT, SKIP, FOREIGN]


@pytest.fixture(params=[False, True], ids=['single_user', 'multi_user'])
def state(request, tmp_path, monkeypatch):
    multi = request.param
    if multi:
        monkeypatch.setitem(config._FULL_CONFIG, 'users', {
            'alice': {'directories': ['/reject-alice']},
            'bob': {'directories': ['/reject-bob']},
        })
    else:
        monkeypatch.delitem(config._FULL_CONFIG, 'users', raising=False)
    path = str(tmp_path / 'rejection.db')
    init_database(path)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys = ON')
    for photo in PATHS:
        grouped = photo in (KEEP, REJECT)
        conn.execute(
            'INSERT INTO photos (path, filename, camera_model, aggregate, aesthetic, tech_sharpness, '
            'star_rating, is_favorite, is_rejected, group_id, group_type, group_source) '
            "VALUES (?, ?, 'Rejection Test', ?, ?, ?, 4, 1, 0, ?, ?, ?)",
            [photo, photo.rsplit('/', 1)[-1], *([9.0 if photo == KEEP else 3.0] * 3),
             1 if grouped else None, 'burst' if grouped else None, 'auto' if grouped else None],
        )
        if multi:
            conn.execute(
                'INSERT INTO user_preferences (user_id, photo_path, star_rating, is_favorite, is_rejected) '
                "VALUES ('alice', ?, 4, 1, 0)", [photo],
            )
            conn.execute(
                'INSERT INTO user_preferences (user_id, photo_path, star_rating, is_favorite, is_rejected) '
                "VALUES ('bob', ?, 5, 1, 0)", [photo],
            )
    conn.commit()

    @contextmanager
    def connection():
        try:
            yield conn
        except BaseException:
            conn.rollback()
            raise

    for module in (faces, burst_culling, manual_culling, scenes):
        monkeypatch.setattr(module, 'get_db', connection)
    for module in (db_helpers, burst_culling, manual_culling):
        monkeypatch.setattr(module, 'trigger_auto_retrain', lambda *a, **kw: None)
    monkeypatch.setattr(faces, '_mint_rating_comparisons', lambda *a: None)
    user = CurrentUser(user_id='alice', role='admin', edition_authenticated=True)
    app = create_app()
    app.dependency_overrides[require_auth] = lambda: user
    app.dependency_overrides[require_edition] = lambda: user
    yield SimpleNamespace(conn=conn, client=TestClient(app), multi=multi, user=user)
    app.dependency_overrides.clear()
    burst_culling._invalidate_culling_groups_cache()
    conn.close()


def flags(state, user_id='alice'):
    if state.multi:
        rows = state.conn.execute(
            'SELECT photo_path, is_rejected, star_rating, is_favorite '
            'FROM user_preferences WHERE user_id = ?', [user_id],
        )
    else:
        rows = state.conn.execute('SELECT path, is_rejected, star_rating, is_favorite FROM photos')
    return {row[0]: tuple(row[1:]) for row in rows}


@pytest.mark.parametrize('entry', [
    'single', 'batch_paths', 'batch_filters', 'confirm', 'legacy_burst', 'manual', 'auto',
])
def test_all_entries_clear_rating_and_favorite_only_for_rejected_photos(state, entry):
    if entry == 'manual':
        group = manual_culling.save_manual_group(
            manual_culling.ManualGroupBody(paths=[KEEP, REJECT]), state.user,
        )
        manual_culling.confirm_manual_group(burst_culling.CullingConfirmBody(
            group_id=group['group_id'], type='manual', paths=[KEEP, REJECT], keep_paths=[KEEP],
        ), state.user)
    else:
        endpoint, body = {
            'single': ('/api/photo/toggle_rejected', {'photo_path': REJECT}),
            'batch_paths': ('/api/photos/batch_reject', {
                'photo_paths': [REJECT, REJECT, SKIP, MISSING], 'exclude': [SKIP],
            }),
            'batch_filters': ('/api/photos/batch_reject', {
                'filters': {'camera': 'Rejection Test', 'favorites_only': '1', 'min_rating': '4'},
                'exclude': [KEEP, SKIP, FOREIGN],
            }),
            'confirm': ('/api/culling-groups/confirm', {
                'group_id': 1, 'type': 'burst', 'paths': [KEEP, REJECT], 'keep_paths': [KEEP],
            }),
            'legacy_burst': ('/api/burst-groups/select', {
                'burst_id': 1, 'paths': [KEEP, REJECT], 'keep_paths': [KEEP],
            }),
            'auto': ('/api/culling/auto', {
                'group_by': 'burst', 'strictness': 100, 'dry_run': False,
            }),
        }[entry]
        response = state.client.post(endpoint, json=body)
        assert response.status_code == 200, response.text
        if entry.startswith('batch'):
            assert response.json()['count'] == 1
    assert flags(state) == {KEEP: (0, 4, 1), REJECT: (1, 0, 0), SKIP: (0, 4, 1), FOREIGN: (0, 4, 1)}
    if entry in ('confirm', 'legacy_burst', 'manual', 'auto'):
        assert all(row[0] == 1 for row in state.conn.execute(
            'SELECT burst_reviewed FROM photos WHERE path IN (?, ?)', [KEEP, REJECT],
        ))
        assert state.conn.execute("SELECT COUNT(*) FROM comparisons WHERE source='culling'").fetchone()[0] > 0
    else:
        assert state.conn.execute('SELECT COUNT(*) FROM comparisons').fetchone()[0] == 0
    if state.multi:
        assert flags(state, 'bob') == dict.fromkeys(PATHS, (0, 5, 1))
        assert {tuple(row) for row in state.conn.execute(
            'SELECT is_rejected, star_rating, is_favorite FROM photos',
        )} == {(0, 4, 1)}


def test_toggle_restores_without_restoring_old_favorite_or_rating(state):
    for rejected in (True, False):
        response = state.client.post('/api/photo/toggle_rejected', json={'photo_path': REJECT})
        assert response.status_code == 200, response.text
        assert response.json()['is_rejected'] is rejected
        assert flags(state)[REJECT] == (int(rejected), 0, 0)


def test_failed_confirmation_rolls_back_rejection_and_review_flags(state, monkeypatch):
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError('test decision write failure')

    monkeypatch.setattr('api.unified_culling.record_culling_decision', fail)
    before = flags(state)
    response = state.client.post('/api/culling-groups/confirm', json={
        'group_id': 1, 'type': 'burst', 'paths': [KEEP, REJECT], 'keep_paths': [KEEP],
    })
    assert response.status_code == 500
    assert flags(state) == before
    assert all(row[0] == 0 for row in state.conn.execute(
        'SELECT burst_reviewed FROM photos WHERE path IN (?, ?)', [KEEP, REJECT],
    ))
    assert state.conn.execute('SELECT COUNT(*) FROM comparisons').fetchone()[0] == 0


def test_restore_preserves_current_rating_and_favorite(state):
    # Preserve ratings and favorites when restoring legacy rejected photos that still have them.
    if state.multi:
        state.conn.execute("UPDATE user_preferences SET is_rejected=1 WHERE user_id='alice' AND photo_path=?", [REJECT])
    else:
        state.conn.execute('UPDATE photos SET is_rejected=1 WHERE path=?', [REJECT])
    state.conn.commit()
    response = state.client.post('/api/photo/toggle_rejected', json={'photo_path': REJECT})
    assert response.status_code == 200, response.text
    assert flags(state)[REJECT] == (0, 4, 1)


@pytest.mark.parametrize('use_query', [False, True], ids=['paths', 'query'])
def test_shared_write_checks_visibility_and_does_not_commit(state, use_query):
    before = flags(state)
    paths = [REJECT, REJECT, FOREIGN, MISSING]
    if use_query:
        count = db_helpers.set_photos_rejected(
            state.conn, None, 'alice', path_query='SELECT path FROM photos WHERE path IN (?, ?)',
            query_params=[REJECT, FOREIGN],
        )
    else:
        count = db_helpers.set_photos_rejected(state.conn, paths, 'alice')
    assert count == (1 if state.multi else 2)
    assert flags(state)[REJECT] == (1, 0, 0)
    assert flags(state)[FOREIGN] == ((0, 4, 1) if state.multi else (1, 0, 0))
    state.conn.rollback()
    assert flags(state) == before


def test_large_path_list_is_deduplicated_and_chunked(state):
    paths = [f'/reject-alice/large-{i}.jpg' for i in range(1001)]
    state.conn.executemany(
        'INSERT INTO photos (path, filename, star_rating, is_favorite) VALUES (?, ?, 5, 1)',
        [(p, p) for p in paths],
    )
    state.conn.commit()
    assert db_helpers.set_photos_rejected(state.conn, paths + paths, 'alice') == len(paths)
    current = flags(state)
    assert all(current[p] == (1, 0, 0) for p in paths)
    assert current[REJECT] == (0, 4, 1)


def test_filter_matching_mutated_preferences_updates_the_entire_set(state):
    response = state.client.post('/api/photos/batch_reject', json={
        'filters': {'camera': 'Rejection Test', 'favorites_only': '1', 'min_rating': '4'},
    })
    assert response.status_code == 200, response.text
    assert response.json()['count'] == (3 if state.multi else 4)
    current = flags(state)
    assert all(current[p] == (1, 0, 0) for p in (KEEP, REJECT, SKIP))
    if state.multi:
        assert current[FOREIGN] == (0, 4, 1)
