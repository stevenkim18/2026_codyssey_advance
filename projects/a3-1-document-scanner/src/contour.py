"""엣지 이미지에서 문서 사각형을 찾는다.

규칙
    R1. 엣지 끊김을 닫힘 연산(팽창 후 침식)으로 메운다.
    R2. 닫힌 윤곽선 중 이미지 면적의 min_area_ratio 미만은 노이즈로 버린다.
    R3. approxPolyDP(epsilon = 둘레 × eps_ratio)로 단순화해 꼭짓점이 4개인 것만 남긴다.
    R4. 볼록한 사각형만 남긴다.
    R5. 남은 후보 중 면적이 가장 큰 것을 문서로 고른다.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    quad: np.ndarray | None  # (4, 2) float, 검출 이미지 좌표. 못 찾으면 None
    contours: list = field(default_factory=list)  # 면적 필터를 통과한 윤곽선 (시각화용)
    reason: str = ""  # 실패 이유 또는 선택 근거


def close_edges(edges: np.ndarray, ksize: int) -> np.ndarray:
    if ksize <= 1:
        return edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def find_document_quad(
    edges: np.ndarray,
    min_area_ratio: float = 0.1,
    eps_ratio: float = 0.02,
    close_ksize: int = 5,
    max_candidates: int = 10,
) -> Detection:
    h, w = edges.shape[:2]
    closed = close_edges(edges, close_ksize)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * h * w
    big = sorted((c for c in contours if cv2.contourArea(c) >= min_area), key=cv2.contourArea, reverse=True)
    if not big:
        return Detection(None, [], f"면적 {min_area_ratio:.0%} 이상인 닫힌 윤곽선 없음 (전체 {len(contours)}개)")

    vertex_counts = []
    for c in big[:max_candidates]:
        approx = cv2.approxPolyDP(c, eps_ratio * cv2.arcLength(c, True), True)
        vertex_counts.append(len(approx))
        if len(approx) == 4 and cv2.isContourConvex(approx):
            area = cv2.contourArea(approx) / (h * w)
            return Detection(approx.reshape(4, 2).astype(np.float64), big, f"볼록 사각형 (면적 {area:.0%})")
    return Detection(None, big, f"큰 윤곽선 {len(big)}개 중 볼록 사각형 없음 (꼭짓점 수 {vertex_counts})")
