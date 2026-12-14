import io
from pathlib import Path

import pytest
from PIL import Image

import ui

APP = Path(__file__).resolve().parent.parent / "app" / "app.py"


def _png(size=(20, 20)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


def test_read_uploaded_image_accepts_valid_png():
    img = ui.read_uploaded_image("scan.PNG", _png())
    assert img.mode == "RGB" and img.size == (20, 20)


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        pytest.param("scan.gif", "png", "Unsupported", id="wrong-extension"),
        pytest.param("scan.png", "garbage", "not a valid image", id="not-an-image"),
        pytest.param("scan.png", "huge", "10 MB", id="too-large"),
    ],
)
def test_read_uploaded_image_rejects_bad_files(name, data, message):
    payload = {"png": _png(), "garbage": b"not an image",
               "huge": b"0" * (ui.MAX_UPLOAD_BYTES + 1)}[data]
    with pytest.raises(ui.UploadError, match=message):
        ui.read_uploaded_image(name, payload)


def test_settings_from_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("MEDVQA_CHECKPOINT", raising=False)
    monkeypatch.delenv("MEDVQA_HF_REPO", raising=False)
    settings = ui.load_settings(tmp_path)
    assert settings.checkpoint is None and settings.config_dir == tmp_path / "configs"
    assert ui.resolve_checkpoint(settings) is None
    monkeypatch.setenv("MEDVQA_CHECKPOINT", "weights/best.pt")
    monkeypatch.setenv("MEDVQA_NUM_BEAMS", "0")
    settings = ui.load_settings(tmp_path)
    assert settings.checkpoint == Path("weights/best.pt") and settings.num_beams == 1


def test_app_without_checkpoint_shows_actionable_error(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("MEDVQA_CHECKPOINT", raising=False)
    monkeypatch.delenv("MEDVQA_HF_REPO", raising=False)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert any("No checkpoint configured" in e.value for e in at.error)
    assert any("not a medical device" in w.value for w in at.warning)


def test_app_reports_unloadable_checkpoint(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MEDVQA_CHECKPOINT", str(tmp_path / "missing.pt"))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("could not be loaded" in e.value for e in at.error)
