"""전처리: 크기 조정 → Grayscale → 가우시안 블러 → Canny 엣지."""

import cv2
import numpy as np


def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """긴 변이 max_side 이하가 되도록 줄인다. (축소 이미지, 축소 배율)을 돌려준다.

    큰 사진을 그대로 쓰면 Canny 임계값의 의미가 해상도마다 달라지고 트랙바 반응도 느려지므로,
    검출은 일정한 크기에서 하고 투시 변환만 원본 해상도에서 한다.
    """
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale == 1.0:
        return img.copy(), 1.0
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return small, scale


def to_gray(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) BGR → (H, W) 밝기. 이미 2차원이면 그대로 둔다."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def odd_kernel(ksize: int) -> int:
    """가우시안 커널은 중심 화소가 있어야 하므로 홀수만 허용한다. 짝수는 한 칸 올린다."""
    ksize = max(1, int(ksize))
    return ksize if ksize % 2 == 1 else ksize + 1


def gaussian_blur(gray: np.ndarray, ksize: int) -> np.ndarray:
    """ksize×ksize 가우시안 필터와의 컨볼루션. ksize=1이면 블러 없음."""
    k = odd_kernel(ksize)
    if k == 1:
        return gray.copy()
    return cv2.GaussianBlur(gray, (k, k), 0)


def canny(blurred: np.ndarray, low: int, high: int) -> np.ndarray:
    """이력 임계값 low/high로 Canny 엣지를 구한다. low > high로 들어오면 순서를 바로잡는다."""
    low, high = sorted((int(low), int(high)))
    return cv2.Canny(blurred, low, high)
