"""웹캠 실시간 문서 검출.

프레임마다 문서 사각형을 찾아 겹쳐 그리고, s를 누르면 현재 프레임을 펴서 저장하고, q / ESC로 끝낸다.
macOS에서는 처음 실행할 때 터미널 앱의 카메라 권한을 허용해야 한다
(시스템 설정 → 개인정보 보호 및 보안 → 카메라).
"""

import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.geometry import warp_document
from src.io_utils import OUTPUT_DIR, imwrite
from src.pipeline import Params, ScanResult, scan
from src.postprocess import binarize

WINDOW = "Webcam (s = save, q = quit)"
WEBCAM_DIR = OUTPUT_DIR / "scans" / "webcam"


def process_frame(frame: np.ndarray, params: Params) -> tuple[np.ndarray, ScanResult]:
    """검출만 하고(투시 변환은 저장할 때만) 윤곽선과 상태를 그린 화면을 돌려준다."""
    result = scan(frame, params, warp=False)
    overlay = frame.copy()
    if result.found:
        cv2.polylines(overlay, [np.round(result.quad).astype(np.int32)], True, (0, 0, 255), 3)
        status, color = "document found - press s", (0, 200, 0)
    else:
        status, color = "searching...", (0, 0, 255)
    cv2.putText(overlay, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
    cv2.putText(overlay, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return overlay, result


def save_capture(frame: np.ndarray, result: ScanResult, params: Params, out_dir: Path = WEBCAM_DIR) -> list[Path]:
    """현재 프레임과, 문서를 찾았다면 펴진 이미지·스캔본을 저장한다."""
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    paths = [out_dir / f"{stamp}_frame.jpg"]
    imwrite(paths[0], frame)
    if result.found:
        warped = warp_document(frame, result.quad)
        paths += [out_dir / f"{stamp}_warped.jpg", out_dir / f"scanned_{stamp}.png"]
        imwrite(paths[1], warped)
        imwrite(paths[2], binarize(warped, params.block_size, params.thresh_c))
    return paths


def _frames(cap) -> Iterator[np.ndarray]:
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame


def run_webcam(
    camera: int = 0,
    params: Params | None = None,
    capture=None,
    show: bool = True,
    read_key: Callable[[], int] | None = None,
    out_dir: Path = WEBCAM_DIR,
) -> list[Path]:
    """capture, show, read_key는 테스트에서 가짜 카메라와 키 입력을 넣기 위한 것이다."""
    p = params or Params()
    cap = capture if capture is not None else cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"카메라 {camera}를 열 수 없습니다. 카메라 연결과 터미널의 카메라 권한을 확인하세요.")
        return []
    read_key = read_key or (lambda: cv2.waitKey(1) & 0xFF)
    saved: list[Path] = []
    last = time.perf_counter()
    try:
        for frame in _frames(cap):
            overlay, result = process_frame(frame, p)
            now = time.perf_counter()
            fps, last = 1.0 / max(now - last, 1e-6), now
            cv2.putText(overlay, f"{fps:.0f} fps", (15, overlay.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)
            if show:
                cv2.imshow(WINDOW, overlay)
            key = read_key()
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                paths = save_capture(frame, result, p, out_dir)
                saved += paths
                msg = "펴서 저장" if result.found else "문서를 못 찾아 원본 프레임만 저장"
                print(f"{msg}: {paths[-1]}")
            if show and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # 창을 닫으면 종료
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
            for _ in range(5):
                cv2.waitKey(1)
    return saved
