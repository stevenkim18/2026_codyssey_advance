"""후처리: 펴진 문서에 적응형 이진화를 적용해 스캔본처럼 만든다."""

import cv2
import numpy as np

from src.preprocess import odd_kernel, to_gray


def binarize(warped: np.ndarray, block_size: int = 31, c: int = 10) -> np.ndarray:
    """화소마다 주변 block_size×block_size 가우시안 가중 평균에서 C를 뺀 값을 임계값으로 쓴다.

    전역 임계값은 그림자처럼 천천히 변하는 조명에 약하지만, 지역 평균은 조명과 함께 움직이므로
    "주변보다 확실히 어두운 화소(글씨)"만 검게 남는다.
    """
    gray = to_gray(warped)
    block = max(3, odd_kernel(block_size))
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, int(c))
