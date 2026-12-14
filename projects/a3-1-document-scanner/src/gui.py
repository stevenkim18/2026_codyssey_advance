"""단계별 창 5개와 트랙바로 파라미터를 실시간 조절하는 스캐너 화면.

창
    1 Original      원본
    2 Preprocessed  Grayscale + 가우시안 블러
    3 Edges         Canny 엣지
    4 Contours      후보 윤곽선(초록)과 선택된 사각형(빨강)
    5 Result        투시 변환 + 적응형 이진화 결과
    Controls        트랙바

키: s = 현재 결과 저장, q / ESC = 종료
"""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.io_utils import OUTPUT_DIR, imwrite
from src.pipeline import Params, ScanResult, draw_contours, scan
from src.preprocess import resize_max_side

WINDOWS = ["1 Original", "2 Preprocessed", "3 Edges", "4 Contours", "5 Result"]
CONTROLS = "Controls"
PANEL_SIDE = 560  # 각 창의 긴 변
# (트랙바 이름, Params 필드, 최댓값, 최솟값)
TRACKBARS = [
    ("Blur Kernel", "blur_ksize", 31, 1),
    ("Canny Low", "canny_low", 255, 0),
    ("Canny High", "canny_high", 255, 0),
    ("Block Size", "block_size", 101, 3),
    ("Thresh C", "thresh_c", 40, 0),
]


def clean_path(text: str) -> str:
    """터미널에 파일을 끌어다 놓을 때 붙는 따옴표와 공백 이스케이프를 정리한다."""
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    return text.replace("\\ ", " ")


def panel(img: np.ndarray, side: int = PANEL_SIDE) -> np.ndarray:
    """창에 맞게 줄이고 흑백 이미지는 3채널로 바꾼다."""
    small, _ = resize_max_side(img, side)
    return cv2.cvtColor(small, cv2.COLOR_GRAY2BGR) if small.ndim == 2 else small


def message_panel(text: str, side: int = PANEL_SIDE) -> np.ndarray:
    img = np.full((side * 3 // 4, side, 3), 40, np.uint8)
    for i, line in enumerate(text.split("\n")):
        cv2.putText(img, line, (20, 60 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return img


def overlay_status(img: np.ndarray, message: str) -> np.ndarray:
    """패널 하단에 저장 완료 등 상태 메시지를 덧그린 복사본을 돌려준다."""
    out = img.copy()
    h, w = out.shape[:2]
    bar_h = min(44, max(28, h // 10))
    cv2.rectangle(out, (0, h - bar_h), (w, h), (30, 110, 30), -1)
    cv2.putText(out, message, (12, h - bar_h // 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def stage_images(result: ScanResult) -> dict[str, np.ndarray]:
    """창 이름 → 표시할 이미지."""
    if result.found:
        final = result.scanned
    else:
        final = message_panel("Document not found\n" + "adjust blur / canny")
    return {
        WINDOWS[0]: result.original,
        WINDOWS[1]: result.blurred,
        WINDOWS[2]: result.edges,
        WINDOWS[3]: draw_contours(result),
        WINDOWS[4]: final,
    }


def save_steps(result: ScanResult, out_dir: Path, stem: str) -> list[Path]:
    """단계별 이미지와 최종 스캔본을 저장하고 저장한 경로를 돌려준다."""
    names = ["1_original.jpg", "2_preprocessed.png", "3_edges.png", "4_contours.jpg"]
    imgs = [result.original, result.blurred, result.edges, draw_contours(result)]
    if result.found:
        names += ["5_warped.jpg", f"scanned_{stem}.png"]
        imgs += [result.warped, result.scanned]
    paths = []
    for name, img in zip(names, imgs):
        imwrite(out_dir / name, img)
        paths.append(out_dir / name)
    return paths


def clamp_trackbar(value: int, minimum: int, maximum: int) -> int:
    """CLI로 트랙바 범위를 넘는 값이 들어와도 [minimum, maximum] 안으로 맞춘다."""
    return max(minimum, min(maximum, int(value)))


def _read_params(base: Params) -> Params:
    values = {}
    for name, fieldname, _, minimum in TRACKBARS:
        values[fieldname] = max(minimum, cv2.getTrackbarPos(name, CONTROLS))
    return replace(base, **values)


def run_gui(img: np.ndarray, stem: str, params: Params | None = None, max_frames: int | None = None) -> None:
    """트랙바를 움직일 때만 다시 계산한다. max_frames는 자동 점검용 (None이면 키 입력까지 계속)."""
    base = params or Params()
    for i, name in enumerate(WINDOWS):
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(name, 40 + (i % 3) * (PANEL_SIDE + 20), 40 + (i // 3) * (PANEL_SIDE + 60))
    cv2.namedWindow(CONTROLS, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS, 500, 260)
    cv2.moveWindow(CONTROLS, 40 + 2 * (PANEL_SIDE + 20), 40 + PANEL_SIDE + 60)
    for name, fieldname, maximum, minimum in TRACKBARS:
        init_val = clamp_trackbar(getattr(base, fieldname), minimum, maximum)
        cv2.createTrackbar(name, CONTROLS, init_val, maximum, lambda _v: None)

    out_dir = OUTPUT_DIR / "scans" / stem
    last, result, frame = None, None, 0
    print("트랙바로 파라미터를 조절하세요. s = 저장, q / ESC = 종료")
    try:
        while True:
            p = _read_params(base)
            if p != last:
                result, last = scan(img, p), p
                for name, view in stage_images(result).items():
                    cv2.imshow(name, panel(view))
                cv2.setWindowTitle(WINDOWS[3], f"4 Contours - {result.detection.reason}")
            key = cv2.waitKey(30) & 0xFF
            frame += 1
            if key in (ord("q"), 27) or (max_frames is not None and frame >= max_frames):
                break
            if key == ord("s"):
                saved = save_steps(result, out_dir, stem)
                notice = f"Saved {len(saved)} files -> {out_dir.name}/"
                print(f"저장 {len(saved)}개 → {out_dir}  (파라미터 {p.to_dict()})")
                cv2.imshow(WINDOWS[4], overlay_status(panel(stage_images(result)[WINDOWS[4]]), notice))
                cv2.setWindowTitle(WINDOWS[4], f"5 Result - {notice}")
            if cv2.getWindowProperty(WINDOWS[0], cv2.WND_PROP_VISIBLE) < 1:
                break  # 창을 닫으면 종료
    finally:
        cv2.destroyAllWindows()
        for _ in range(5):  # macOS에서 창이 실제로 닫히도록 이벤트 처리
            cv2.waitKey(1)
