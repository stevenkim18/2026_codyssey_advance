import numpy as np
import pytest
from src.evaluate import (
    BLURS,
    aspect_error,
    corner_error,
    grid_combos,
    grid_summary,
    group_table,
    region_iou,
    threshold_table,
)

SQ = [[0, 0], [100, 0], [100, 100], [0, 100]]


def test_corner_error_ignores_starting_corner():
    pred = np.roll(np.array(SQ, float), 1, axis=0)  # 같은 사각형, 시작점만 다름
    err, idx, k = corner_error(pred, [SQ], diag=100.0)
    assert err == pytest.approx(0.0) and idx == 0 and k == 3


def test_corner_error_picks_closest_of_multiple_documents():
    other = [[300, 300], [400, 300], [400, 400], [300, 400]]
    pred = np.array(other, float) + 2
    err, idx, _ = corner_error(pred, [SQ, other], diag=1000.0)
    assert idx == 1 and err == pytest.approx(np.hypot(2, 2) / 1000)


def test_region_iou_clips_to_image():
    assert region_iou(np.array(SQ, float), [SQ], (200, 200)) == pytest.approx(1.0, abs=0.02)
    half = [[50, 0], [150, 0], [150, 100], [50, 100]]
    assert region_iou(np.array(SQ, float), [half], (200, 200)) == pytest.approx(1 / 3, abs=0.03)
    # 프레임 밖으로 나간 정답은 화면 안 부분만 비교한다
    outside = [[0, 0], [300, 0], [300, 100], [0, 100]]
    assert region_iou(np.array([[0, 0], [199, 0], [199, 100], [0, 100]], float), [outside], (200, 200)) > 0.95


def test_grid_has_only_increasing_thresholds():
    combos = grid_combos()
    assert all(hi > lo for _, lo, hi in combos)
    assert {b for b, _, _ in combos} == set(BLURS)


def test_group_and_threshold_tables():
    rows = [
        {"group": "easy", "success": True, "status": "success", "error": 0.01},
        {"group": "easy", "success": False, "status": "partial", "error": 0.04},
        {"group": "shadow", "success": False, "status": "not_found", "error": float("nan")},
    ]
    table = {r["group"]: r for r in group_table(rows)}
    assert table["easy"]["success"] == 1 and table["easy"]["partial"] == 1 and table["easy"]["rate"] == 0.5
    assert table["all"]["tests"] == 3 and table["tilted"]["tests"] == 0
    assert [t["success"] for t in threshold_table(rows)] == [1, 1, 2, 2]  # 0.01 ≤ 1% 포함


def test_aspect_error_uses_matched_corner_rotation():
    rect = np.array([[0, 0], [300, 0], [300, 100], [0, 100]], float)
    shifted = np.roll(rect, 1, axis=0)  # 같은 직사각형, 시작 꼭짓점만 다름 → 가로/세로가 뒤바뀌어 보임
    _, _, k = corner_error(shifted, [rect], diag=1.0)
    assert aspect_error(shifted, rect, k) == pytest.approx(0.0)
    assert aspect_error(shifted, rect, 0) > 0.8  # 회전을 무시하면 크게 틀린다


def test_grid_summary_oracle_and_disjoint_pairs(monkeypatch):
    import src.evaluate as ev

    combos = [(1, 10, 30), (1, 50, 150), (5, 50, 150)]
    monkeypatch.setattr(ev, "grid_combos", lambda: combos)
    monkeypatch.setattr(ev, "load_metadata", lambda: [{"id": i} for i in ("a", "b", "c")])
    ok = {"a": {combos[0]}, "b": {combos[1], combos[2]}, "c": set()}
    grid = [{"blur": c[0], "low": c[1], "high": c[2], "id": i, "error": 0.01, "success": c in ok[i]}
            for c in combos for i in ok]
    s = grid_summary(grid)
    assert s["max_success"] == 1 and s["oracle_success"] == 2
    assert s["never_success"] == ["c"] and s["disjoint_pairs"] == [("a", "b")]
