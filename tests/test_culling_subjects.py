"""Tests for the batch per-subject culling endpoint (POST /api/culling-group/subjects).

Each subject uses its saved score or an independent estimate from the original.
"""

import asyncio
import io
import json
import sqlite3
from contextlib import contextmanager
from unittest import mock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import create_app
from api.auth import CurrentUser, get_optional_user

_SCHEMA = """
    CREATE TABLE photos (
        path TEXT PRIMARY KEY,
        thumbnail BLOB,
        aggregate REAL,
        subject_bbox TEXT,
        subject_sharpness REAL,
        subject_prominence REAL
    );
"""


def _jpeg(pattern: str) -> bytes:
    """Build a 128x128 JPEG thumbnail: 'sharp' = high-contrast checkerboard
    (high Laplacian variance), 'flat' = solid gray (near-zero variance)."""
    if pattern == "sharp":
        arr = np.indices((128, 128)).sum(axis=0) % 2
        arr = (arr * 255).astype(np.uint8)
        img = Image.fromarray(np.stack([arr] * 3, axis=-1), mode="RGB")
    else:
        img = Image.new("RGB", (128, 128), (128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _cm(conn):
    @contextmanager
    def _ctx():
        yield conn
    return _ctx()


def _db(photos):
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    for p in photos:
        cols = list(p.keys())
        conn.execute(
            f"INSERT INTO photos ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
            [p[c] for c in cols],
        )
    conn.commit()
    return conn


@pytest.fixture()
def client():
    app = create_app()
    app.dependency_overrides[get_optional_user] = lambda: CurrentUser(
        user_id="test", edition_authenticated=True
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def _bbox(x0, y0, x1, y1):
    return json.dumps([x0, y0, x1, y1])


def test_offline_preview_uses_saved_subject_score(client):
    conn = _db([
        {"path": "/a.jpg", "thumbnail": _jpeg("sharp"), "subject_bbox": _bbox(0.2, 0.2, 0.6, 0.6),
         "subject_sharpness": 7.5, "subject_prominence": 0.3},
    ])
    with mock.patch("api.routers.burst_culling.get_db", lambda: _cm(conn)):
        resp = client.post("/api/culling-group/subjects", json={"paths": ["/a.jpg"]})

    assert resp.status_code == 200
    entry = resp.json()["subjects_by_path"]["/a.jpg"]
    assert entry["has_subject"] is True
    assert entry["crop"].startswith("data:image/jpeg;base64,")
    assert entry["crop_sharpness"] is None
    assert entry["crop_sharpness_score"] == 7.5
    # stored saliency metrics are passed through untouched
    assert entry["subject_sharpness"] == 7.5
    assert entry["subject_prominence"] == 0.3


def test_missing_bbox_returns_no_subject(client):
    conn = _db([
        {"path": "/a.jpg", "thumbnail": _jpeg("sharp"), "subject_bbox": None,
         "subject_sharpness": 5.0, "subject_prominence": 0.1},
    ])
    with mock.patch("api.routers.burst_culling.get_db", lambda: _cm(conn)):
        resp = client.post("/api/culling-group/subjects", json={"paths": ["/a.jpg"]})

    entry = resp.json()["subjects_by_path"]["/a.jpg"]
    assert entry["has_subject"] is False
    assert entry["crop"] is None
    assert entry["crop_sharpness"] is None
    # stored metrics still surface even without a crop
    assert entry["subject_sharpness"] == 5.0


def test_near_full_frame_bbox_returns_no_subject(client):
    """A box covering more than 90% of the frame area means BiRefNet found no
    subject distinct from the background -> no close-up worth offering."""
    conn = _db([
        {"path": "/a.jpg", "thumbnail": _jpeg("sharp"), "subject_bbox": _bbox(0.0, 0.0, 0.98, 0.98),
         "subject_sharpness": 5.0, "subject_prominence": 0.95},
    ])
    with mock.patch("api.routers.burst_culling.get_db", lambda: _cm(conn)):
        resp = client.post("/api/culling-group/subjects", json={"paths": ["/a.jpg"]})

    entry = resp.json()["subjects_by_path"]["/a.jpg"]
    assert entry["has_subject"] is False
    assert entry["crop"] is None


def test_degenerate_bbox_returns_no_subject(client):
    """A zero/negative-area box (x1<=x0) is malformed -> no subject, no crash."""
    conn = _db([
        {"path": "/a.jpg", "thumbnail": _jpeg("sharp"), "subject_bbox": _bbox(0.6, 0.2, 0.6, 0.6),
         "subject_sharpness": None, "subject_prominence": None},
        {"path": "/b.jpg", "thumbnail": _jpeg("sharp"), "subject_bbox": "not-json",
         "subject_sharpness": None, "subject_prominence": None},
    ])
    with mock.patch("api.routers.burst_culling.get_db", lambda: _cm(conn)):
        resp = client.post("/api/culling-group/subjects", json={"paths": ["/a.jpg", "/b.jpg"]})

    body = resp.json()["subjects_by_path"]
    assert body["/a.jpg"]["has_subject"] is False
    assert body["/b.jpg"]["has_subject"] is False


@pytest.fixture
def mask_scorer(monkeypatch):
    from models.saliency_scorer import SaliencyScorer

    scorer = SaliencyScorer(device="cpu")

    def center_mask(image):
        w, h = image.size
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[h//4:3*h//4, w//4:3*w//4] = 255
        return mask

    monkeypatch.setattr(scorer, "get_saliency_mask", center_mask)
    monkeypatch.setattr("api.subject_comparison.get_or_load_saliency_scorer", lambda: scorer)
    return scorer


def test_only_mask_pixels_contribute(tmp_path, monkeypatch, mask_scorer):
    from api.subject_comparison import compare_subjects

    pixels = np.random.default_rng(1).integers(0, 255, (256, 256), dtype=np.uint8)
    pixels[62:194, 62:194] = 120
    monkeypatch.setattr("api.subject_comparison.resolve_photo_disk_path", lambda path: str(tmp_path / path))
    Image.fromarray(pixels).save(tmp_path / "center.png")
    result = compare_subjects({"center.png": [0.1, 0.1, 0.9, 0.9]})["center.png"]
    assert result["subject_sharpness"] == result["crop_sharpness_score"] == 0

    monkeypatch.setattr(mask_scorer, "get_saliency_mask", lambda image: np.zeros((256, 256), dtype=np.uint8))
    Image.fromarray(pixels).save(tmp_path / "empty.png")
    result = compare_subjects({"empty.png": [0.1, 0.1, 0.9, 0.9]})["empty.png"]
    assert result["crop_sharpness_score"] is None


@pytest.mark.parametrize("resolution, gated", [(64, False), (512, True)])
def test_originals_drive_both_ranking_and_strip(client, tmp_path, monkeypatch, mask_scorer, resolution, gated):
    from PIL import ImageFilter
    from api.routers.burst_culling import _rank_subject_page

    # The thumbnails deliberately favour the blurred original.
    pattern = np.random.default_rng(7).integers(0, 255, (resolution, resolution), dtype=np.uint8)
    original = Image.fromarray(pattern).resize((512, 512))
    original.save(tmp_path / "sharp.jpg")
    shifted = np.roll(np.asarray(original), 34, axis=0)
    Image.fromarray(shifted).filter(ImageFilter.GaussianBlur(2)).save(tmp_path / "flat.jpg")
    monkeypatch.setattr("api.subject_comparison.resolve_photo_disk_path",
                        lambda path: str(tmp_path / path[1:]))
    conn = _db([
        {"path": "/sharp.jpg", "thumbnail": _jpeg("flat"), "subject_bbox": _bbox(0.1, 0.1, 0.9, 0.9),
         "subject_sharpness": None, "subject_prominence": None},
        {"path": "/flat.jpg", "thumbnail": _jpeg("sharp"), "subject_bbox": _bbox(0.1, 0.1, 0.9, 0.9),
         "subject_sharpness": None, "subject_prominence": None},
    ])
    with mock.patch("api.routers.burst_culling.get_db", lambda: _cm(conn)):
        resp = client.post(
            "/api/culling-group/subjects", json={"paths": ["/sharp.jpg", "/flat.jpg"]})

    body = resp.json()["subjects_by_path"]
    assert body["/sharp.jpg"]["has_subject"] is True
    assert body["/flat.jpg"]["has_subject"] is True
    assert body["/sharp.jpg"]["subject_sharpness"] > body["/flat.jpg"]["subject_sharpness"]
    assert 0 < body["/sharp.jpg"]["crop_sharpness_score"] <= 10.0
    assert body["/flat.jpg"]["crop_sharpness_score"] < body["/sharp.jpg"]["crop_sharpness_score"]
    conn.execute("UPDATE photos SET aggregate=CASE WHEN path='/flat.jpg' THEN 9 ELSE 7 END")
    group = dict(type="burst", best_path="/flat.jpg", photos=[dict(path="/flat.jpg"), dict(path="/sharp.jpg")])
    asyncio.run(_rank_subject_page(conn, [group], chronological=True))
    gap = body["/sharp.jpg"]["subject_sharpness"] - body["/flat.jpg"]["subject_sharpness"]
    assert (gap >= 2) == gated
    assert group["best_path"] == ("/sharp.jpg" if gated else "/flat.jpg")
    assert group["photos"][0]["path"] == "/flat.jpg"
    assert group["photos"][0]["below_focus_threshold"] == gated
    assert group["photos"][0]["cull_reason"]["key"] == ("soft" if gated else "best")
    assert [p["burst_score"] for p in group["photos"]] == [9, 7]

    Image.new("L", (512, 512), 100).save(tmp_path / "unrelated.jpg")
    from api.subject_comparison import compare_subjects
    independent = compare_subjects({path: [0.1, 0.1, 0.9, 0.9]
                                 for path in ("/sharp.jpg", "/unrelated.jpg")})
    assert independent["/sharp.jpg"]["crop_sharpness_score"] == body["/sharp.jpg"]["crop_sharpness_score"]
    assert independent["/unrelated.jpg"]["crop_sharpness_score"] == 0


def test_different_subjects_keep_scores_and_offline_photo_keeps_pick(client, tmp_path, monkeypatch, mask_scorer):
    from api.routers.burst_culling import _rank_subject_page

    rng = np.random.default_rng(42)
    for name in ("a", "b"):
        Image.fromarray(rng.integers(0, 255, (256, 256), dtype=np.uint8)).save(tmp_path / f"{name}.jpg")
    (tmp_path / "c.jpg").write_bytes((tmp_path / "b.jpg").read_bytes())
    monkeypatch.setattr("api.subject_comparison.resolve_photo_disk_path",
                        lambda path: str(tmp_path / path[1:]))
    paths = ["/a.jpg", "/b.jpg", "/c.jpg", "/offline.jpg"]
    conn = _db([dict(path=p, thumbnail=_jpeg("flat"), subject_bbox=_bbox(0.1, 0.1, 0.9, 0.9))
                for p in paths])
    with mock.patch("api.routers.burst_culling.get_db", lambda: _cm(conn)):
        body = client.post("/api/culling-group/subjects", json={"paths": paths}).json()["subjects_by_path"]
    assert all(body[p]["has_subject"] for p in paths)
    assert [body[p]["crop_sharpness_score"] for p in paths] == [10, 10, 10, None]
    group = dict(type="similar", best_path=paths[0], photos=[dict(path=p) for p in paths])
    asyncio.run(_rank_subject_page(conn, [group], chronological=False))
    assert group["best_path"] == paths[0]
    assert all("burst_score" not in p for p in group["photos"])


def test_empty_paths_returns_empty(client):
    resp = client.post("/api/culling-group/subjects", json={"paths": []})
    assert resp.status_code == 200
    assert resp.json()["subjects_by_path"] == {}


def test_path_not_visible_is_filtered(client):
    """A requested path absent from the visible photos set must not leak a crop —
    it is returned defaulted to has_subject=false (no photos row matched)."""
    conn = _db([
        {"path": "/b.jpg", "thumbnail": _jpeg("sharp"), "subject_bbox": _bbox(0.2, 0.2, 0.6, 0.6),
         "subject_sharpness": None, "subject_prominence": None},
    ])
    with mock.patch("api.routers.burst_culling.get_db", lambda: _cm(conn)):
        resp = client.post(
            "/api/culling-group/subjects", json={"paths": ["/a.jpg", "/b.jpg"]})

    body = resp.json()["subjects_by_path"]
    assert body["/a.jpg"]["has_subject"] is False  # unknown path -> defaulted, no leak
    assert body["/b.jpg"]["has_subject"] is True
