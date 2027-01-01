"""Regression coverage for scan-time and stored-metric culling inputs."""
from types import SimpleNamespace

import numpy as np
import pytest

from analyzers.face import FaceAnalyzer as Face
from config import ScoringConfig
from config_resolve import defaults_path
from db import get_connection
from processing.scorer import Facet


def test_subject_and_context():
    cfg = ScoringConfig(defaults_path(), validate=False)
    photo = dict(face_ratio=0, face_count=0, mean_luminance=.5,
                 tags='meadow,landscape,dramatic,mountain,flower')
    assert cfg.determine_category(photo) == 'landscape'
    photo['tags'] = 'flower,insect,pollen,landscape,minimalist'
    assert cfg.determine_category(photo) == 'macro'
    assert cfg.determine_category(photo, context='landscape') == 'landscape'
    photo.update(face_ratio=.003, face_count=1, tags='meadow,travel,documentary,historic,vintage')
    assert cfg.determine_category(photo) == 'human_others'
    photo.update(face_count=2, is_group_portrait=1)
    assert cfg.determine_category(photo) == 'group_portrait'


def test_post_tag_recompute_only_touches_changed_paths(tmp_path):
    from tag_existing import run_tagging
    db = str(tmp_path / 'test.db')
    scorer = Facet(db, defaults_path(), lightweight=True)
    with get_connection(db) as conn:
        conn.executemany("INSERT INTO photos (path,filename,category,exposure_score,face_ratio,"
                         "mean_luminance,tags,clip_embedding) VALUES (?,?,'default',6,0,.5,?,?)",
                         [('a','a',None,b'x'), ('b','b','sky',b'y')])
        conn.execute("INSERT INTO photo_tags VALUES ('a','stale')")
        conn.commit()
    changed = []
    model = SimpleNamespace(get_tags_from_embedding=lambda *a, **k: ['mountain','sky','dramatic'])
    assert run_tagging(db, model, scorer.config, changed_paths=changed) == 1
    assert changed == ['a']
    scorer.update_all_aggregates(use_embeddings=False, photo_path=changed)
    with get_connection(db, row_factory=False) as conn:
        assert dict(conn.execute('SELECT path,category FROM photos')) == {'a':'landscape','b':'default'}
        assert set(conn.execute("SELECT tag FROM photo_tags WHERE photo_path='a'")) == {
            ('mountain',), ('sky',), ('dramatic',)}


@pytest.mark.parametrize('ear,blink', [(.08,1),(.12,0),(.22,0),(.31,0)])
def test_lateral_lid_drift_does_not_change_openness(ear, blink):
    lm = np.zeros((106,2), dtype=np.float32)
    for i in (35,89):
        lm[i+4] = (10,0)
        lm[i+1],lm[i+2] = (2,10*ear),(7,10*ear)
        lm[i+6],lm[i+7] = (3,0),(6,0)
    assert Face.compute_avg_ear(lm) == pytest.approx(ear)
    score = Face.compute_eyes_open_score(lm)
    assert Face.photo_signals([{'eyes_open_score': score}])['is_blink'] == blink


def test_unknown_and_group_signals():
    assert Face.photo_signals([{}])['is_blink'] is None
    details = [dict(eyes_open_score=2,expression_score=3),{},
               dict(eyes_open_score=9,expression_score=9)]
    assert Face.photo_signals(details) == dict(eyes_open_score=2,expression_score=6,is_blink=1)


def test_empty_lookup_bootstraps_existing_library(tmp_path):
    from db.tags import sync_photo_tags
    db = str(tmp_path / 'index.db')
    Facet(db, defaults_path(), lightweight=True)
    with get_connection(db, row_factory=False) as conn:
        conn.executemany('INSERT INTO photos (path,filename,tags) VALUES (?,?,?)',
                         [('old','old','sky,sky'),('new','new','water')])
        sync_photo_tags(conn, [('new','water')])
        assert set(conn.execute('SELECT * FROM photo_tags')) == {('new','water'), ('old','sky')}


def test_recompute_mixed_faces_and_pose(tmp_path):
    db = str(tmp_path / 'eyes.db')
    scorer = Facet(db, defaults_path(), lightweight=True)
    with get_connection(db) as conn:
        conn.execute("INSERT INTO photos (path,filename,face_count) VALUES ('p','p',2)")
        for idx, ear in enumerate([.08, .26]):
            lm = np.zeros((106, 2), dtype=np.float32)
            for start, x in [(35,0), (89,40)]:
                lm[start],lm[start+4]=(x,0),(x+10,0)
                for i in (1,2):
                    lm[start+i]=(x+3*i,ear*10)
                    lm[start+i+5]=(x+3*i,0)
            lm[52],lm[61]=(10,20),(35,20)
            conn.execute("INSERT INTO faces (photo_path,face_index,embedding,landmark_2d_106)"
                         " VALUES ('p',?,?,?)",(idx,b'x',lm.tobytes()))
        conn.commit()
    assert scorer.recompute_eyes_expression() == 1
    with get_connection(db) as conn:
        r=conn.execute("SELECT eyes_open_score,expression_score,is_blink FROM photos").fetchone()
        assert r[0] == 0 and r[1] is not None and r[2] == 1
        assert conn.execute('SELECT count(eyes_open_score) FROM faces').fetchone()[0] == 2
