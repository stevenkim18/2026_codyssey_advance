"""꼭짓점 정렬과 투시 변환.

꼭짓점 정렬은 라이브러리 없이 좌표 연산만으로 직접 구현한다 (과제 제약).
"""

import cv2
import numpy as np


def order_points_sum_diff(pts: np.ndarray) -> np.ndarray | None:
    """x+y와 y-x로 네 꼭짓점을 좌상·우상·우하·좌하 순서로 정렬한다.

    - 좌상: x+y 최소 (원점에 가장 가까움)
    - 우하: x+y 최대
    - 우상: y-x 최소 (오른쪽 위로 갈수록 작아짐)
    - 좌하: y-x 최대

    문서가 45° 가까이 회전하면 두 점의 x+y(또는 y-x)가 같아져 한 점이 두 역할을 맡을 수 있다.
    예시: 45° 회전한 정사각형 ``[(100, 0), (200, 100), (100, 200), (0, 100)]`` 에서는
    - ``x+y`` 가 ``[100, 300, 300, 100]`` 로 최소(100)와 최대(300)에 동점이 생기고,
    - ``y-x`` 도 ``[-100, -100, 100, 100]`` 로 동점이 생겨 ``argmin``/``argmax`` 가 중복 인덱스를 고른다.
    그런 경우는 ``None`` 을 돌려 호출자가 무게중심 각도 정렬(``order_points_angle``)로 넘어가게 한다.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts[:, 0] + pts[:, 1]
    d = pts[:, 1] - pts[:, 0]
    idx = [int(np.argmin(s)), int(np.argmin(d)), int(np.argmax(s)), int(np.argmax(d))]
    if len(set(idx)) < 4:
        return None
    return pts[idx]


def order_points_angle(pts: np.ndarray) -> np.ndarray:
    """무게중심 기준 각도로 시계 방향 정렬한 뒤, x+y가 가장 작은 점을 좌상으로 삼는다.

    이미지 좌표계는 y가 아래로 커지므로 atan2(dy, dx)를 오름차순으로 정렬하면 화면에서 시계 방향이 된다.
    볼록 사각형이면 회전 각도와 관계없이 이웃 순서가 보장된다.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cw = pts[np.argsort(angles)]
    start = int(np.argmin(cw[:, 0] + cw[:, 1]))
    return np.roll(cw, -start, axis=0)


def order_points(pts: np.ndarray) -> np.ndarray:
    """기본은 합/차 방법, 동점으로 실패하면 각도 방법을 쓴다."""
    ordered = order_points_sum_diff(pts)
    return ordered if ordered is not None else order_points_angle(pts)


def output_size(quad: np.ndarray) -> tuple[int, int]:
    """정렬된 사각형의 마주 보는 변 중 긴 쪽을 결과 이미지의 가로/세로로 쓴다."""
    tl, tr, br, bl = np.asarray(quad, dtype=np.float64)
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return max(1, round(width)), max(1, round(height))


def perspective_matrix(quad: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """정렬된 4점 → (0,0)-(w-1,0)-(w-1,h-1)-(0,h-1) 로 보내는 3×3 호모그래피 행렬 H를 구한다.

    ``cv2.getPerspectiveTransform`` 은 원본 4점(src)과 목표 직사각형 4점(dst)의 대응 쌍으로
    동차 좌표 변환 행렬 ``dst ~ H @ src`` 를 계산한다. 4점 순서가 어긋나면 대각선이 꼬이므로
    반드시 ``order_points`` 로 좌상·우상·우하·좌하 순서를 맞춘 뒤 호출한다.
    """
    w, h = size
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.getPerspectiveTransform(np.float32(quad), dst)


def warp_document(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """4점 정렬 → 결과 크기 계산 → 호모그래피 H 산출 → 직사각형 워핑으로 문서를 정면으로 편다.

    1. ``order_points(quad)`` 로 네 꼭짓점을 좌상·우상·우하·좌하 순서로 맞춘다.
    2. ``output_size(ordered)`` 로 마주 보는 두 변 중 긴 쪽을 결과 가로/세로로 정해 종횡비를 유지한다.
    3. ``perspective_matrix`` 로 구한 3×3 호모그래피 ``H`` 를 ``cv2.warpPerspective`` 에 넘겨
       각 출력 화소를 원본 좌표로 역매핑·보간(``INTER_CUBIC``)한다.
    """
    ordered = order_points(quad)
    size = output_size(ordered)
    return cv2.warpPerspective(img, perspective_matrix(ordered, size), size, flags=cv2.INTER_CUBIC)
