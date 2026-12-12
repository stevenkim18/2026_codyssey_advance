"""엣지 이미지에서 문서 사각형을 찾는다.

기본 규칙 (과제 요구사항)
    R1. 엣지 끊김을 닫힘 연산(팽창 후 침식)으로 메운다.
    R2. 닫힌 윤곽선 중 이미지 면적의 min_area_ratio 미만은 노이즈로 버린다.
    R3. approxPolyDP(epsilon = 둘레 × eps_ratio)로 단순화해 꼭짓점이 4개인 것만 남긴다.
    R4. 볼록한 사각형만 남긴다.
    R5. 남은 후보 중 면적이 가장 큰 것을 문서로 고른다.

추가 규칙 (5단계 "규칙을 더하면 해결되는가" 실험용, 기본은 꺼짐)
    R7. border_frame: 이미지 테두리에 선을 그어, 프레임 밖으로 나간 문서의 외곽선도 닫히게 한다.
        이때 테두리 자체가 가장 큰 사각형이 되므로 면적이 max_area_ratio를 넘는 후보는 버린다.
    R8. hull_fallback: 볼록 사각형을 못 찾으면, 열린 엣지 사슬까지 포함해 볼록 껍질(convex hull)이
        가장 큰 윤곽선을 골라 epsilon을 키워 가며 4개 꼭짓점으로 줄인다. 끊긴 외곽선, 둥근 모서리를 노린다.
    R9. full_image_fallback: 그래도 없으면 이미지 전체를 문서로 본다 (img17처럼 문서가 화면을 채운 경우).
    (R6 auto Canny는 pipeline.py에 있다.)
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    quad: np.ndarray | None  # (4, 2) float, 검출 이미지 좌표. 못 찾으면 None
    contours: list = field(default_factory=list)  # 면적 필터를 통과한 윤곽선 (시각화용)
    reason: str = ""  # 실패 이유 또는 선택 근거
    rule: str = ""  # 사각형을 만든 규칙: "polygon" / "hull" / "full_image"


def close_edges(edges: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1:
        return edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def _hull_quad(contours: list, min_area: float, max_area: float) -> tuple[np.ndarray | None, str]:
    """볼록 껍질이 가장 큰 윤곽선부터, epsilon을 키워 가며 꼭짓점 4개로 줄여 본다."""
    hulls = [cv2.convexHull(c) for c in contours]
    hulls = sorted((h for h in hulls if min_area <= cv2.contourArea(h) <= max_area), key=cv2.contourArea, reverse=True)
    for hull in hulls[:5]:
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.05, 0.08, 0.12):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                return approx.reshape(4, 2).astype(np.float64), f"볼록 껍질 → 4점 (eps {eps})"
            if len(approx) < 4:
                break
    return None, "볼록 껍질로도 4점을 만들지 못함"


def find_document_quad(
    edges: np.ndarray,
    min_area_ratio: float = 0.1,
    eps_ratio: float = 0.02,
    close_ksize: int = 5,
    max_candidates: int = 10,
    border_frame: bool = False,
    hull_fallback: bool = False,
    full_image_fallback: bool = False,
    max_area_ratio: float = 0.97,
) -> Detection:
    h, w = edges.shape[:2]
    closed = close_edges(edges, close_ksize)
    if border_frame:
        closed = closed.copy()
        cv2.rectangle(closed, (0, 0), (w - 1, h - 1), 255, 1)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * h * w
    # 테두리 선을 그었으면 테두리 자체(면적 ≈ 100%)는 문서 후보가 아니다
    max_area = max_area_ratio * h * w if border_frame else float("inf")
    big = sorted(
        (c for c in contours if min_area <= cv2.contourArea(c) <= max_area), key=cv2.contourArea, reverse=True
    )

    vertex_counts = []
    for c in big[:max_candidates]:
        approx = cv2.approxPolyDP(c, eps_ratio * cv2.arcLength(c, True), True)
        vertex_counts.append(len(approx))
        if len(approx) == 4 and cv2.isContourConvex(approx):
            area = cv2.contourArea(approx) / (h * w)
            return Detection(approx.reshape(4, 2).astype(np.float64), big, f"볼록 사각형 (면적 {area:.0%})", "polygon")

    if big:
        reason = f"큰 윤곽선 {len(big)}개 중 볼록 사각형 없음 (꼭짓점 수 {vertex_counts})"
    else:
        reason = f"면적 {min_area_ratio:.0%} 이상인 닫힌 윤곽선 없음 (전체 {len(contours)}개)"

    if hull_fallback:
        quad, why = _hull_quad(contours, min_area, min(max_area, 0.97 * h * w))
        if quad is not None:
            return Detection(quad, big, f"{reason} → {why}", "hull")
        reason = f"{reason} → {why}"
    if full_image_fallback:
        full = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float64)
        return Detection(full, big, f"{reason} → 이미지 전체를 문서로 가정", "full_image")
    return Detection(None, big, reason, "")
