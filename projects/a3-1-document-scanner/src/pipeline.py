"""원본 → 전처리 → 엣지 → 윤곽선 → 변환 → 이진화를 한 번에 실행하고 중간 결과를 모두 돌려준다."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from src.contour import Detection, find_document_quad
from src.geometry import order_points, warp_document
from src.postprocess import binarize
from src.preprocess import canny, gaussian_blur, resize_max_side, to_gray


@dataclass
class Params:
    blur_ksize: int = 5
    canny_low: int = 50
    canny_high: int = 150
    work_max_side: int = 1000  # 검출을 수행할 해상도 (긴 변)
    close_ksize: int = 5  # 엣지 닫힘 연산 커널, 1 이하면 끔
    min_area_ratio: float = 0.1
    eps_ratio: float = 0.02
    block_size: int = 31  # 적응형 이진화 블록
    thresh_c: int = 10

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScanResult:
    params: Params
    original: np.ndarray
    scale: float  # 원본 → 검출 이미지 배율
    gray: np.ndarray
    blurred: np.ndarray
    edges: np.ndarray
    detection: Detection
    quad: np.ndarray | None  # 원본 좌표, 좌상·우상·우하·좌하
    warped: np.ndarray | None
    scanned: np.ndarray | None

    @property
    def found(self) -> bool:
        return self.quad is not None


def scan(img: np.ndarray, params: Params | None = None, warp: bool = True) -> ScanResult:
    """warp=False면 검출까지만 한다 (파라미터 그리드 실험처럼 속도가 중요할 때)."""
    p = params or Params()
    small, scale = resize_max_side(img, p.work_max_side)
    gray = to_gray(small)
    blurred = gaussian_blur(gray, p.blur_ksize)
    edges = canny(blurred, p.canny_low, p.canny_high)
    det = find_document_quad(edges, p.min_area_ratio, p.eps_ratio, p.close_ksize)

    quad = warped = scanned = None
    if det.quad is not None:
        quad = order_points(det.quad / scale)
        if warp:
            warped = warp_document(img, quad)
            scanned = binarize(warped, p.block_size, p.thresh_c)
    return ScanResult(p, img, scale, gray, blurred, edges, det, quad, warped, scanned)


def draw_contours(result: ScanResult, thickness: int = 3) -> np.ndarray:
    """원본 위에 후보 윤곽선(초록)과 선택된 사각형(빨강), 꼭짓점 순서를 그린다."""
    vis = result.original.copy()
    s = result.scale
    cands = [np.round(c.astype(np.float64) / s).astype(np.int32) for c in result.detection.contours[:10]]
    cv2.drawContours(vis, cands, -1, (0, 200, 0), max(1, thickness // 2))
    if result.quad is not None:
        pts = np.round(result.quad).astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 0, 255), thickness)
        for name, (x, y) in zip(("TL", "TR", "BR", "BL"), pts):
            cv2.circle(vis, (int(x), int(y)), thickness * 3, (0, 0, 255), -1)
            cv2.putText(vis, name, (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    else:
        cv2.putText(vis, "NOT FOUND", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    return vis
