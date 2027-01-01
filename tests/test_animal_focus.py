import sqlite3

import pytest
from PIL import Image, ImageDraw

from models import animal_focus
from processing.burst_score import culling_sharpness, rank_photos, score_columns


def test_detail_tiers_and_missing_values():
    photo = dict(animal_eye_sharpness=2, animal_head_sharpness=8, subject_sharpness=5, tech_sharpness=10)
    assert culling_sharpness(photo, 'wildlife') == pytest.approx(4.1)
    assert culling_sharpness(photo, 'landscape') == 10
    assert culling_sharpness(dict(photo, subject_prominence=0), 'wildlife') == pytest.approx(4)
    assert culling_sharpness(dict(photo, animal_eye_sharpness=0), 'wildlife') == pytest.approx(2.9)
    photo['animal_eye_sharpness'] = None
    assert culling_sharpness(photo, 'bird') == pytest.approx(7.4)
    photo['animal_head_sharpness'] = float('nan')
    assert culling_sharpness(photo, 'bird') == pytest.approx(6)


def test_group_uses_animal_columns_without_human_landmarks():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('CREATE TABLE photos(path TEXT, category TEXT, tech_sharpness REAL)')
    conn.execute("INSERT INTO photos VALUES ('background','wildlife',7)")
    old = dict(conn.execute(f'SELECT path,{score_columns(conn)} FROM photos').fetchone())
    assert culling_sharpness(old, 'wildlife') == 7
    conn.execute('ALTER TABLE photos ADD COLUMN animal_eye_sharpness REAL')
    conn.execute('ALTER TABLE photos ADD COLUMN animal_head_sharpness REAL')
    conn.execute("INSERT INTO photos VALUES ('eye','wildlife',1,9,8)")
    rows = conn.execute(f'SELECT path,{score_columns(conn, for_group=True)} FROM photos')
    assert rank_photos(map(dict, rows))[0]['path'] == 'eye'
    conn.close()


def test_eye_structure_rejects_fur_and_background():
    pytest.importorskip('cv2')
    eye = dict(centre=[.5, .5], eye_radius=64)
    animal = dict(mask_outline=[[[0, 0], [1, 0], [1, 1], [0, 1]]])
    with Image.new('RGB', (128, 128), 'white') as image:
        assert not animal_focus._eye_structure(image, animal, eye)
        ImageDraw.Draw(image).ellipse((44, 52, 84, 76), fill='black')
        assert animal_focus._eye_structure(image, animal, eye)
        animal['mask_outline'] = [[[0, 0], [.2, 0], [.2, 1], [0, 1]]]
        assert not animal_focus._eye_structure(image, animal, eye)


def test_detection_falls_back_to_head(monkeypatch):
    from models import elephant_focus, panda_focus
    monkeypatch.setattr(animal_focus, '_segment', lambda im: {'bbox': [0, 0, 1, 1]})
    monkeypatch.setattr(animal_focus, '_detector', lambda bird: None)
    monkeypatch.setattr(elephant_focus, 'head_eye_evidence', lambda *args: {'score': 9, 'eyes': [{}]})
    monkeypatch.setattr(animal_focus, '_eye_structure', lambda *args: False)
    monkeypatch.setattr(panda_focus, 'head_evidence', lambda *args: {'score': 4})
    assert animal_focus.measure(None) == (None, 4)
    monkeypatch.setattr(animal_focus, '_segment', lambda im: None)
    assert animal_focus.measure(None) == (None, None)


def test_backfill_is_atomic_and_preserves_decisions(tmp_path):
    from processing.backfill_animal_focus import save_group, signature

    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('CREATE TABLE photos(path, category, tags, subject_bbox, group_id, '
                 'animal_eye_sharpness, animal_head_sharpness, is_burst_lead, is_rejected)')
    conn.execute('CREATE TABLE stats_cache(key)')
    files = [tmp_path / name for name in ('a', 'b')]
    results = {}
    for i, path in enumerate(files):
        path.touch()
        conn.execute('INSERT INTO photos(path, group_id, is_burst_lead, is_rejected) VALUES (?,1,?,?)',
                     (str(path), i, 1-i))
        results[str(path)] = (8, 7, *signature(path))
    conn.commit()
    with pytest.raises(ValueError, match='membership'):
        save_group(conn, 1, {})
    files[1].write_bytes(b'changed')
    with pytest.raises(ValueError, match='File changed'):
        save_group(conn, 1, results)
    assert conn.execute('SELECT count(animal_eye_sharpness) FROM photos').fetchone()[0] == 0
    results[str(files[1])] = (None, 3, *signature(files[1]))
    save_group(conn, 1, results)
    rows = conn.execute('SELECT animal_eye_sharpness, animal_head_sharpness, is_burst_lead, is_rejected '
                        'FROM photos ORDER BY path')
    assert list(map(tuple, rows)) == [(8, 7, 0, 1), (None, 3, 1, 0)]
    conn.close()
