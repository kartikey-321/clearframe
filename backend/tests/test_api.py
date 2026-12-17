"""End-to-end API test against a throwaway Postgres DB (clearframe_test).

Skipped automatically if the test database is unreachable.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql+psycopg://localhost:5433/clearframe_test")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    storage = tmp_path_factory.mktemp("storage")
    os.environ.update(DATABASE_URL=TEST_DB, GEMINI_API_KEY="", INPAINT_ENGINE="lama", STORAGE_DIR=str(storage), MONTHLY_CREDIT_LIMIT="10")

    from sqlalchemy import create_engine, text

    try:
        with create_engine(TEST_DB).connect() as c:
            c.execute(text("select 1"))
    except Exception as exc:
        pytest.skip(f"test database unavailable: {exc}")

    from app.config import get_settings

    get_settings.cache_clear()
    from app import models  # noqa: F401
    from app.db import Base, _session_factory, get_engine

    get_engine.cache_clear()
    _session_factory.cache_clear()
    Base.metadata.drop_all(get_engine())
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def sample(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("media") / "clip.mp4"
    subprocess.run([sys.executable, "-m", "tests.make_sample", str(out), "--width", "640", "--height", "360", "--seconds", "3"],
                   check=True, cwd=Path(__file__).parent.parent)  # fmt: skip
    return out


def wait_for(client, pid, pred, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        p = client.get(f"/api/projects/{pid}").json()
        if pred(p):
            return p
        time.sleep(0.3)
    raise AssertionError(f"timed out; last state: {p['status']} {p.get('error')}")


def test_full_flow(client, sample):
    with sample.open("rb") as fh:
        r = client.post("/api/projects", files={"file": ("clip.mp4", fh, "video/mp4")})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]

    p = wait_for(client, pid, lambda p: p["status"] in ("ready", "needs_review", "failed"))
    assert p["status"] == "ready", p
    assert p["detection"]["position"] == "Bottom-right"
    assert client.get(f"/api/projects/{pid}/thumbnail").status_code == 200
    assert client.get(f"/api/projects/{pid}/filmstrip/0").status_code == 200
    assert client.get(f"/api/projects/{pid}/mask").status_code == 200

    # settings + estimate
    p = client.patch(f"/api/projects/{pid}/settings", json={"model": "fast", "mask_padding": 4}).json()
    assert p["settings"]["model"] == "fast" and p["estimate"]["credits"] == 0.05

    # preview
    client.post(f"/api/projects/{pid}/preview", json={"start": 0})
    p = wait_for(client, pid, lambda p: p["preview_status"] in ("done", "failed"))
    assert p["preview_status"] == "done", p["preview_error"]
    assert client.get(f"/api/projects/{pid}/preview.mp4").status_code == 200

    # full clean, charges credits
    r = client.post(f"/api/projects/{pid}/process")
    assert r.status_code == 200, r.text
    p = wait_for(client, pid, lambda p: p["status"] in ("done", "failed"))
    assert p["status"] == "done", p["error"]
    assert p["frames_cleaned"] == 72 and p["quality_score"] > 50
    acct = client.get("/api/account").json()
    assert acct["credits_used"] == 0.05
    usage = client.get("/api/usage").json()
    assert usage[0]["kind"] == "charge" and usage[0]["project_name"] == "clip.mp4"

    r = client.get(f"/api/projects/{pid}/output?download=true")
    assert r.status_code == 200 and "clip_clean.mp4" in r.headers["content-disposition"]

    # flag frames: free studio re-run
    client.post(f"/api/projects/{pid}/flag", json={"start": 1.0, "end": 1.5})
    p = wait_for(client, pid, lambda p: p["status"] in ("done", "failed"))
    assert p["status"] == "done" and p["flagged_ranges"] == [[24, 36]]
    assert client.get("/api/account").json()["credits_used"] == 0.05

    # manual mask replaces detection
    import io

    import numpy as np
    from PIL import Image

    m = np.zeros((360, 640), np.uint8)
    m[300:340, 500:620] = 255
    buf = io.BytesIO()
    Image.fromarray(m).save(buf, format="PNG")
    p = client.put(f"/api/projects/{pid}/mask", files={"file": ("mask.png", buf.getvalue(), "image/png")}).json()
    assert p["detection"]["source"] == "manual" and p["detection"]["bbox"] == [500, 300, 120, 40]

    assert client.delete(f"/api/projects/{pid}").status_code == 204
    assert client.get(f"/api/projects/{pid}").status_code == 404


def test_insufficient_credits(client, sample):
    with sample.open("rb") as fh:
        pid = client.post("/api/projects", files={"file": ("c.mp4", fh, "video/mp4")}).json()["id"]
    wait_for(client, pid, lambda p: p["status"] in ("ready", "needs_review"))
    from app.config import get_settings

    get_settings().monthly_credit_limit = 0.01
    try:
        r = client.post(f"/api/projects/{pid}/process")
        assert r.status_code == 402
    finally:
        get_settings().monthly_credit_limit = 10


def test_import_from_link(client, sample, monkeypatch):
    import http.server
    import threading

    from app.services import fetch

    handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(sample.parent), **k)  # noqa: E731
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/{sample.name}"
    try:
        # local addresses are refused by default (no reaching into this machine / LAN)
        r = client.post("/api/projects/from-url", json={"url": url})
        assert r.status_code == 400 and "private" in r.json()["detail"]

        monkeypatch.setattr(fetch, "_check_host", lambda u: None)  # allow the local test server
        r = client.post("/api/projects/from-url", json={"url": url})
        assert r.status_code == 201, r.text
        p = r.json()
        assert p["filename"] == "clip.mp4" and p["ext"] == "mp4" and p["frame_count"] == 72
        p = wait_for(client, p["id"], lambda p: p["status"] in ("ready", "needs_review", "failed"))
        assert p["status"] == "ready"

        r = client.post("/api/projects/from-url", json={"url": url.replace("clip.mp4", "missing.mp4")})
        assert r.status_code == 400 and "404" in r.json()["detail"]
    finally:
        server.shutdown()


def test_link_normalization_and_scheme():
    from app.services import fetch

    assert fetch.normalize("https://drive.google.com/file/d/AbC_123/view?usp=sharing") == (
        "https://drive.usercontent.google.com/download?id=AbC_123&export=download&confirm=t"
    )
    assert fetch.normalize(" https://example.com/a.mp4 ") == "https://example.com/a.mp4"
    with pytest.raises(fetch.FetchError):
        fetch._check_host("file:///etc/passwd")
    with pytest.raises(fetch.FetchError):
        fetch._check_host("http://169.254.169.254/latest/meta-data")


@pytest.mark.skipif(
    not __import__("app.services.enhance", fromlist=["x"]).models_present(
        __import__("app.config", fromlist=["x"]).get_settings().models_dir),
    reason="upscaler weights not downloaded")  # fmt: skip
def test_upscale_flow_and_other_resolutions(client, sample):
    with sample.open("rb") as fh:
        r = client.post("/api/projects", files={"file": ("clip.mp4", fh, "video/mp4")}, data={"enhance": "720p"})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    assert r.json()["settings"]["enhance"] == "720p"
    p = wait_for(client, pid, lambda p: p["status"] in ("ready", "needs_review", "failed"))
    p = client.patch(f"/api/projects/{pid}/settings", json={"model": "fast", "restore_faces": False, "detail": 0.3}).json()
    est = p["estimate"]
    assert (est["target_width"], est["target_height"]) == (1280, 720)
    assert est["clean_credits"] == 0.05 and est["upscale_credits"] == 0.1 and est["credits"] == 0.15

    used = client.get("/api/account").json()["credits_used"]
    assert client.post(f"/api/projects/{pid}/process").status_code == 200
    p = wait_for(client, pid, lambda p: p["status"] in ("done", "failed"), timeout=300)
    assert p["status"] == "done", p["error"]
    assert (p["output_width"], p["output_height"]) == (1280, 720)
    assert "Real-ESRGAN" in p["engine"]
    assert round(client.get("/api/account").json()["credits_used"] - used, 2) == 0.15

    # "Other resolutions": the cleaned original-size copy is ready right away
    opts = {o["key"]: o for o in p["exports"]}
    assert set(opts) == {"original"} and opts["original"]["ready"] and opts["original"]["width"] == 640
    r = client.get(f"/api/projects/{pid}/exports/original")
    assert r.status_code == 200 and "clip_clean_original.mp4" in r.headers["content-disposition"]
    assert client.post(f"/api/projects/{pid}/exports/1080p").status_code == 404
    # turning enhancement off leaves no upscale charge
    p = client.patch(f"/api/projects/{pid}/settings", json={"enhance": "original"}).json()
    assert p["estimate"]["upscale_credits"] == 0 and p["estimate"]["target_width"] is None


def test_cancel_refunds_and_restores(client, sample):
    from app.services import pipeline

    with sample.open("rb") as fh:
        pid = client.post("/api/projects", files={"file": ("clip.mp4", fh, "video/mp4")}, data={"enhance": "720p"}).json()["id"]
    before = wait_for(client, pid, lambda p: p["status"] in ("ready", "needs_review", "failed"))["status"]
    client.patch(f"/api/projects/{pid}/settings", json={"model": "fast"})
    assert client.post(f"/api/projects/{pid}/cancel").status_code == 409  # nothing running
    used = client.get("/api/account").json()["credits_used"]

    # cancelled while still queued (the single worker is busy)
    pipeline.submit(time.sleep, 2)
    assert client.post(f"/api/projects/{pid}/process").status_code == 200
    r = client.post(f"/api/projects/{pid}/cancel")
    assert r.status_code == 200 and r.json()["stage"] == "Cancelling…"
    p = wait_for(client, pid, lambda p: p["status"] != "processing")
    assert p["status"] == before and p["error"] is None and p["stage"] is None
    assert round(client.get("/api/account").json()["credits_used"] - used, 2) == 0

    # cancelled mid-run
    assert client.post(f"/api/projects/{pid}/process").status_code == 200
    wait_for(client, pid, lambda p: p["status"] != "processing" or p["progress"] > 0.05)
    assert client.post(f"/api/projects/{pid}/cancel").status_code == 200
    p = wait_for(client, pid, lambda p: p["status"] != "processing")
    assert p["status"] == before and p["output_ext"] is None
    assert round(client.get("/api/account").json()["credits_used"] - used, 2) == 0
    assert not list(pipeline.project_dir(pid).glob(".tmp_*"))

    # a later run is not affected by the earlier cancel
    assert client.post(f"/api/projects/{pid}/process").status_code == 200
    assert wait_for(client, pid, lambda p: p["status"] != "processing", timeout=300)["status"] == "done"


@pytest.mark.parametrize("size", [(2560, 1440), (854, 480)])
def test_clean_only_keeps_source_resolution(client, tmp_path, size):
    """Without "Enhance resolution", the cleaned file has exactly the source's dimensions
    (no 1080p cap, even if the legacy match_resolution flag is off)."""
    from app.services import media, pipeline

    w, h = size
    clip = tmp_path / f"clip_{w}x{h}.mp4"
    subprocess.run([sys.executable, "-m", "tests.make_sample", str(clip), "--width", str(w), "--height", str(h), "--seconds", "1", "--flow"],
                   check=True, cwd=Path(__file__).parent.parent)  # fmt: skip
    with clip.open("rb") as fh:
        pid = client.post("/api/projects", files={"file": (clip.name, fh, "video/mp4")}).json()["id"]
    wait_for(client, pid, lambda p: p["status"] in ("ready", "needs_review", "failed"))
    p = client.patch(f"/api/projects/{pid}/settings", json={"model": "fast", "match_resolution": False}).json()
    assert p["settings"]["enhance"] == "original" and p["estimate"]["target_width"] is None
    assert client.post(f"/api/projects/{pid}/process").status_code == 200
    p = wait_for(client, pid, lambda p: p["status"] in ("done", "failed"), timeout=300)
    assert p["status"] == "done", p["error"]
    assert (p["output_width"], p["output_height"]) == (w, h)
    out = media.probe(pipeline.project_dir(pid) / f"output.{p['output_ext']}")
    assert (out.width, out.height) == (w, h)
    assert p["exports"] == []  # nothing upscaled, so no "Other resolutions"
