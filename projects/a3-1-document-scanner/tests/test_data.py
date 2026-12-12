from collections import Counter

import pytest
from src.annotate import display_scale, to_display, to_original
from src.io_utils import (
    GROUPS,
    IMAGE_DIR,
    image_path,
    imread,
    load_ground_truth,
    load_metadata,
)


def test_metadata_has_20_images_in_4_groups_of_5():
    rows = load_metadata()
    assert len(rows) == 20
    assert len({r["id"] for r in rows}) == 20
    assert len({r["filename"] for r in rows}) == 20
    assert Counter(r["group"] for r in rows) == {g: 5 for g in GROUPS}


@pytest.mark.skipif(not IMAGE_DIR.exists() or not any(IMAGE_DIR.iterdir()), reason="테스트 이미지 없음 (저장소에 포함하지 않음)")
def test_every_metadata_row_points_to_a_readable_image():
    for row in load_metadata():
        img = imread(image_path(row))
        assert img.ndim == 3 and img.shape[2] == 3


def test_ground_truth_quads_have_four_points():
    ids = {r["id"] for r in load_metadata()}
    for key, entry in load_ground_truth().items():
        assert key in ids
        assert entry["quads"]
        for quad in entry["quads"]:
            assert len(quad) == 4 and all(len(p) == 2 for p in quad)


def test_display_and_original_coordinates_round_trip():
    scale = display_scale((1448, 1086, 3))
    assert scale == pytest.approx(900 / 1448)
    for pt in ([0, 0], [1085, 1447], [-40, 1500]):  # 프레임 밖 좌표도 포함
        back = to_original(to_display(pt, scale), scale)
        assert back == pytest.approx(pt, abs=1 / scale)


def test_small_image_is_not_upscaled():
    assert display_scale((400, 300, 3)) == 1.0
