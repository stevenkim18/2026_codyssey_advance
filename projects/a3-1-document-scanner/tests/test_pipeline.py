import itertools

import cv2
import numpy as np
import pytest
from src.contour import find_document_quad
from src.geometry import (
    order_points,
    order_points_angle,
    order_points_sum_diff,
    output_size,
    warp_document,
)
from src.pipeline import Params, draw_contours, scan
from src.postprocess import binarize
from src.preprocess import (
    bgr_to_rgb,
    canny,
    crop_roi,
    gaussian_blur,
    odd_kernel,
    resize_max_side,
    split_bgr,
    to_gray,
)

TRUE_QUAD = np.array([[180, 120], [620, 90], [700, 520], [140, 560]], dtype=np.float64)


def synthetic_document(quad=TRUE_QUAD, size=(600, 800)) -> np.ndarray:
    """어두운 배경 위에 글씨 줄이 있는 밝은 사각형 문서."""
    h, w = size
    img = np.full((h, w, 3), 60, np.uint8)
    cv2.fillPoly(img, [quad.astype(np.int32)], (235, 235, 235))
    for k in range(6):  # 문서 안쪽에 짧은 글씨 줄
        y = 220 + 45 * k
        cv2.line(img, (260, y), (520, y - 10), (30, 30, 30), 3)
    return img


def quad_error(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1).mean())


# ---------- 전처리 ----------

@pytest.mark.parametrize("k, expected", [(0, 1), (1, 1), (4, 5), (5, 5), (8, 9)])
def test_odd_kernel(k, expected):
    assert odd_kernel(k) == expected


def test_resize_keeps_aspect_and_reports_scale():
    img = np.zeros((1500, 1000, 3), np.uint8)
    small, s = resize_max_side(img, 750)
    assert small.shape[:2] == (750, 500) and s == pytest.approx(0.5)
    same, s1 = resize_max_side(img, 3000)
    assert same.shape == img.shape and s1 == 1.0


def test_blur_reduces_noise_and_canny_swaps_reversed_thresholds():
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 256, (100, 100), dtype=np.uint8)
    assert gaussian_blur(noisy, 7).std() < noisy.std()
    assert np.array_equal(canny(noisy, 200, 50), canny(noisy, 50, 200))


def test_numpy_channel_indexing_and_roi_slicing():
    img = np.zeros((20, 30, 3), dtype=np.uint8)
    img[:, :, 0] = 10  # B
    img[:, :, 1] = 20  # G
    img[:, :, 2] = 30  # R
    b, g, r = split_bgr(img)
    assert (b.shape, g.shape, r.shape) == ((20, 30), (20, 30), (20, 30))
    assert (b[0, 0], g[0, 0], r[0, 0]) == (10, 20, 30)

    rgb = bgr_to_rgb(img)
    assert tuple(rgb[0, 0]) == (30, 20, 10)

    roi = crop_roi(img, 5, 15, 10, 25)
    assert roi.shape == (10, 15, 3)

    gray = to_gray(img)
    assert gray.shape == (20, 30)
    assert np.array_equal(to_gray(gray), gray)


# ---------- 꼭짓점 정렬 ----------

@pytest.mark.parametrize("perm", list(itertools.permutations(range(4))))
def test_order_points_any_input_order(perm):
    assert np.allclose(order_points(TRUE_QUAD[list(perm)]), TRUE_QUAD)


def test_sum_diff_detects_tie_on_45_degree_diamond():
    diamond = np.array([[100, 0], [200, 100], [100, 200], [0, 100]], float)
    assert order_points_sum_diff(diamond) is None  # x+y 동점 → 판단 불가
    for perm in itertools.permutations(range(4)):  # 입력 순서와 관계없이 같은 결과
        ordered = order_points(diamond[list(perm)])  # 각도 방법으로 대체
        # 위 → 오른쪽 → 아래 → 왼쪽 꼭짓점이 좌상·우상·우하·좌하 역할 (시계 방향)
        assert np.allclose(ordered, [[100, 0], [200, 100], [100, 200], [0, 100]])


def test_angle_method_matches_sum_diff_on_normal_quad():
    assert np.allclose(order_points_angle(TRUE_QUAD[[2, 0, 3, 1]]), TRUE_QUAD)


# ---------- 윤곽선 / 변환 / 이진화 ----------

def test_find_document_quad_on_synthetic_image():
    img = synthetic_document()
    edges = canny(gaussian_blur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5), 50, 150)
    det = find_document_quad(edges)
    assert det.quad is not None
    assert quad_error(order_points(det.quad), TRUE_QUAD) < 4


def test_find_document_quad_reports_reason_when_nothing_found():
    det = find_document_quad(np.zeros((200, 200), np.uint8))
    assert det.quad is None and "윤곽선 없음" in det.reason


def test_output_size_uses_longer_opposite_sides():
    tl, tr, br, bl = TRUE_QUAD
    side = lambda a, b: np.linalg.norm(a - b)
    assert output_size(TRUE_QUAD) == (
        round(max(side(tr, tl), side(br, bl))),
        round(max(side(bl, tl), side(br, tr))),
    )


def test_warp_maps_document_to_full_rectangle():
    warped = warp_document(synthetic_document(), TRUE_QUAD)
    assert warped.shape[:2][::-1] == output_size(TRUE_QUAD)
    inner = warped[10:-10, 10:-10]
    assert (inner.mean(axis=2) > 200).mean() > 0.9  # 거의 전부 문서(밝은 영역)


def test_binarize_outputs_only_black_and_white():
    out = binarize(synthetic_document(), 31, 10)
    assert out.ndim == 2 and set(np.unique(out)) <= {0, 255}


# ---------- 전체 파이프라인 ----------

def test_scan_end_to_end_in_original_coordinates():
    big = cv2.resize(synthetic_document(), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    result = scan(big, Params(work_max_side=800))
    assert result.found and result.scale == pytest.approx(0.5)
    assert quad_error(result.quad, TRUE_QUAD * 2) < 8
    assert result.scanned is not None and result.scanned.ndim == 2
    assert draw_contours(result).shape == big.shape


def test_scan_without_warp_skips_transform():
    result = scan(synthetic_document(), warp=False)
    assert result.found and result.warped is None and result.scanned is None


# ---------- 추가 규칙 (R6~R9) ----------

def test_auto_canny_thresholds_follow_median():
    from src.pipeline import auto_canny_thresholds

    assert auto_canny_thresholds(np.full((10, 10), 100, np.uint8)) == (67, 133)
    assert auto_canny_thresholds(np.full((10, 10), 240, np.uint8))[1] == 255  # 상한 255


def test_border_frame_closes_document_cut_by_frame():
    img = np.full((400, 600, 3), 60, np.uint8)
    cv2.fillPoly(img, [np.array([[100, -50], [500, -50], [500, 300], [100, 300]], np.int32)], (235, 235, 235))
    edges = canny(gaussian_blur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5), 50, 150)
    assert find_document_quad(edges).quad is None  # 위쪽이 열려 있어 닫힌 윤곽선 없음
    det = find_document_quad(edges, border_frame=True)
    assert det.quad is not None
    assert quad_error(order_points(det.quad), [[100, 0], [500, 0], [500, 300], [100, 300]]) < 6


def test_hull_and_full_image_fallbacks():
    edges = np.zeros((300, 400), np.uint8)
    cv2.polylines(edges, [np.array([[50, 50], [350, 50], [350, 250], [50, 250]])], False, 255, 2)  # 한 변이 빠진 외곽선
    assert find_document_quad(edges, close_ksize=1).quad is None
    hull = find_document_quad(edges, close_ksize=1, hull_fallback=True)
    assert hull.rule == "hull" and quad_error(order_points(hull.quad), [[50, 50], [350, 50], [350, 250], [50, 250]]) < 4
    full = find_document_quad(np.zeros((300, 400), np.uint8), full_image_fallback=True)
    assert full.rule == "full_image" and np.allclose(full.quad, [[0, 0], [399, 0], [399, 299], [0, 299]])
