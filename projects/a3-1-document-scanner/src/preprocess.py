"""전처리: 크기 조정 → NumPy 채널 조작 / Grayscale → 가우시안 블러 → Canny 엣지.

OpenCV 컬러 이미지는 ``(H, W, 3)`` 형태의 3차원 NumPy 배열(uint8, 채널 순서 B-G-R)이다.
- 공간 슬라이싱: ``img[y1:y2, x1:x2]`` 로 관심 영역(ROI)을 잘라낸다.
- 채널 인덱싱: ``img[:, :, 0]`` (Blue), ``img[:, :, 1]`` (Green), ``img[:, :, 2]`` (Red).
- 채널 역순: ``img[:, :, ::-1]`` 로 BGR → RGB 변환을 복사 없이 뷰로 수행할 수 있다.
"""

import cv2
import numpy as np


def split_bgr(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(H, W, 3) BGR 배열에서 B, G, R 채널을 NumPy 인덱싱으로 분리한다.

    예시::
        b = img[:, :, 0]  # Blue 채널 (H, W)
        g = img[:, :, 1]  # Green 채널 (H, W)
        r = img[:, :, 2]  # Red 채널 (H, W)
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"(H, W, 3) 3채널 BGR 이미지가 필요합니다: shape={img.shape}")
    return img[:, :, 0], img[:, :, 1], img[:, :, 2]


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """채널 축을 역순 슬라이싱(``img[:, :, ::-1]``)해 BGR을 RGB로 바꾼다."""
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"(H, W, 3) 3채널 BGR 이미지가 필요합니다: shape={img.shape}")
    return img[:, :, ::-1]


def crop_roi(img: np.ndarray, y1: int, y2: int, x1: int, x2: int) -> np.ndarray:
    """NumPy 2차원 공간 슬라이싱(``img[y1:y2, x1:x2]``)으로 관심 영역(ROI)을 추출한다."""
    h, w = img.shape[:2]
    y1, y2 = max(0, y1), min(h, y2)
    x1, x2 = max(0, x1), min(w, x2)
    return img[y1:y2, x1:x2]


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
    """(H, W, 3) BGR 배열을 (H, W) 밝기 배열로 변환한다. 이미 2차원이면 그대로 둔다.

    각 화소의 B(``img[:, :, 0]``), G(``img[:, :, 1]``), R(``img[:, :, 2]``) 채널에
    사람 시각 민감도 기반 가중합(BT.601: ``0.114*B + 0.587*G + 0.299*R``)을 적용한다.
    """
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
    """이력 임계값(Hysteresis Thresholding) low/high로 Canny 엣지를 구한다.

    Sobel 그래디언트 크기 ``G`` 와 비최대 억제(NMS)를 거친 뒤, 두 임계값으로 3구간을 나눈다:
    - ``G >= high`` (강한 엣지, Strong Edge): 확실한 경계로 보고 무조건 엣지로 확정한다.
    - ``low <= G < high`` (약한 엣지, Weak Edge): 단독으로는 버리되, 강한 엣지와 8방향으로
      연결(이력 연결)되어 있으면 끊긴 외곽선을 이어 주는 엣지로 살린다.
    - ``G < low`` (비엣지): 노이즈로 간주해 제거한다.

    파라미터 영향:
    - ``high`` 를 높이면 뚜렷한 경계만 남아 배경 노이즈가 줄지만, 대비가 약한 문서 변이 끊긴다.
    - ``low`` 를 낮추면 약한 엣지가 강한 엣지에 잘 이어져 닫힌 윤곽선을 만들기 쉬워지지만,
      그림자 경계나 배경 질감까지 문서 외곽선에 달라붙기 쉽다.
    - ``low > high`` 로 들어오면 순서를 바로잡아 사용한다(권장 비율 ``low:high ≈ 1:2 ~ 1:3``).
    """
    low, high = sorted((int(low), int(high)))
    return cv2.Canny(blurred, low, high)
