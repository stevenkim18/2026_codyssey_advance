import numpy as np
import pytest
from src.eda import (
    boundary_contrast,
    boundary_gradient,
    boundary_points,
    gradient_magnitude,
    histogram,
)
from tests.test_pipeline import TRUE_QUAD, synthetic_document


def test_gradient_scales_linearly_with_brightness():
    gray = synthetic_document()[..., 0].astype(np.float32)
    g1 = gradient_magnitude(gray.astype(np.uint8))
    g_half = gradient_magnitude((gray * 0.5).round().astype(np.uint8))
    edge = g1 > 50
    assert np.median(g_half[edge] / g1[edge]) == pytest.approx(0.5, abs=0.05)


def test_boundary_points_drop_points_outside_image():
    pts = boundary_points([[[-50, -50], [100, -50], [100, 100], [-50, 100]]], (200, 200), scale=1.0)
    assert len(pts) > 0
    assert pts.min() >= 2 and pts.max() < 198


def test_boundary_gradient_is_strong_on_true_edge():
    img = synthetic_document()
    grad = gradient_magnitude(img[..., 0])
    bg = boundary_gradient(grad, boundary_points([TRUE_QUAD], img.shape, 1.0))
    assert np.median(bg) > 150


def test_boundary_contrast_sign_and_missing_outside():
    img = synthetic_document()[..., 0]
    assert boundary_contrast(img, [TRUE_QUAD], 1.0) > 100  # 밝은 문서 - 어두운 배경
    full = [[[0, 0], [799, 0], [799, 599], [0, 599]]]
    assert np.isnan(boundary_contrast(img, full, 1.0))


def test_histogram_is_a_probability_distribution():
    h = histogram(synthetic_document())
    assert h.shape == (256,) and h.sum() == pytest.approx(1.0)
