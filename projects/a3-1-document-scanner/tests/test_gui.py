import numpy as np
import pytest
from src.gui import WINDOWS, clamp_trackbar, clean_path, overlay_status, panel, save_steps, stage_images
from src.pipeline import Params, scan
from tests.test_pipeline import synthetic_document


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("'/a/b c.png'", "/a/b c.png"),
        ('"/a/b c.png"', "/a/b c.png"),
        ("/a/b\\ c.png  ", "/a/b c.png"),
        ("img08", "img08"),
    ],
)
def test_clean_path_handles_drag_and_drop(raw, expected):
    assert clean_path(raw) == expected


def test_panel_fits_and_is_three_channel():
    out = panel(np.zeros((2000, 1000), np.uint8), side=500)
    assert out.shape == (500, 250, 3)


def test_stage_images_has_all_five_windows_even_when_not_found():
    found = stage_images(scan(synthetic_document()))
    missing = stage_images(scan(np.zeros((300, 400, 3), np.uint8)))
    assert list(found) == WINDOWS and list(missing) == WINDOWS
    assert missing[WINDOWS[4]].ndim == 3  # 실패 안내 패널


def test_save_steps_writes_stage_files(tmp_path):
    saved = save_steps(scan(synthetic_document(), Params()), tmp_path, "doc")
    names = sorted(p.name for p in saved)
    assert "scanned_doc.png" in names and len(names) == 6
    assert all(p.stat().st_size > 0 for p in saved)


@pytest.mark.parametrize(
    "value, minimum, maximum, expected",
    [
        (-5, 1, 31, 1),
        (7, 1, 31, 7),
        (41, 1, 31, 31),
        (121, 3, 101, 101),
    ],
)
def test_clamp_trackbar_keeps_value_within_bounds(value, minimum, maximum, expected):
    assert clamp_trackbar(value, minimum, maximum) == expected


def test_overlay_status_draws_banner_without_mutating_input():
    base = np.zeros((200, 300, 3), dtype=np.uint8)
    out = overlay_status(base, "Saved 6 files -> img08/")
    assert out.shape == base.shape
    assert base.sum() == 0  # 원본 미변경
    assert out[-10:, :, 1].mean() > 50  # 하단 초록 상태 배너 표시
