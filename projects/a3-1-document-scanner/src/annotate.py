"""정답 꼭짓점 표시 도구.

이미지마다 문서의 네 꼭짓점을 좌상 → 우상 → 우하 → 좌하 순서로 클릭한다.
꼭짓점이 프레임 밖에 있으면 회색 여백을 클릭해 대략적인 위치를 찍는다.
결과는 data/ground_truth.json 에 원본 픽셀 좌표로 저장된다.

키
    클릭        꼭짓점 추가
    u           마지막 점 취소
    r           현재 이미지 초기화
    a           (다중 문서) 현재 사각형을 확정하고 다음 사각형 시작
    Enter/n     저장하고 다음 이미지
    s           저장하지 않고 건너뛰기
    q / ESC     종료 (이미 저장한 이미지는 남는다)
"""

import cv2
import numpy as np

from src.io_utils import (
    image_path,
    imread,
    load_ground_truth,
    load_metadata,
    save_ground_truth,
)

WINDOW = "Annotate"
MAX_SIDE = 900  # 표시할 때 긴 변 길이
MARGIN = 80  # 프레임 밖 꼭짓점을 찍기 위한 여백
CORNER_NAMES = ["TL", "TR", "BR", "BL"]
COLORS = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255)]


def display_scale(shape: tuple[int, ...], max_side: int = MAX_SIDE) -> float:
    return min(1.0, max_side / max(shape[:2]))


def to_original(pt: tuple[int, int], scale: float, margin: int = MARGIN) -> list[float]:
    """표시 좌표 (여백 포함) → 원본 이미지 좌표."""
    return [round((pt[0] - margin) / scale, 1), round((pt[1] - margin) / scale, 1)]


def to_display(pt: list[float], scale: float, margin: int = MARGIN) -> tuple[int, int]:
    """원본 이미지 좌표 → 표시 좌표 (여백 포함)."""
    return round(pt[0] * scale + margin), round(pt[1] * scale + margin)


def _render(base: np.ndarray, scale: float, quads: list, current: list, title: str) -> np.ndarray:
    canvas = base.copy()
    for quad in quads:
        pts = np.array([to_display(p, scale) for p in quad], np.int32)
        cv2.polylines(canvas, [pts], True, (0, 255, 255), 2)
    for i, p in enumerate(current):
        d = to_display(p, scale)
        cv2.circle(canvas, d, 6, COLORS[i], -1)
        cv2.putText(canvas, CORNER_NAMES[i], (d[0] + 8, d[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[i], 2)
    if len(current) > 1:
        pts = np.array([to_display(p, scale) for p in current], np.int32)
        cv2.polylines(canvas, [pts], len(current) == 4, (0, 0, 255), 1)
    nxt = CORNER_NAMES[len(current)] if len(current) < 4 else "Enter=save / a=add quad"
    cv2.putText(canvas, f"{title}  next: {nxt}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(canvas, f"{title}  next: {nxt}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return canvas


def annotate_one(row: dict, existing: list | None = None) -> list | None:
    """한 이미지를 표시하고 사각형 목록을 돌려준다. 건너뛰면 None, 종료하면 'quit'."""
    img = imread(image_path(row))
    scale = display_scale(img.shape)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    base = cv2.copyMakeBorder(small, MARGIN, MARGIN, MARGIN, MARGIN, cv2.BORDER_CONSTANT, value=(128, 128, 128))

    quads: list = [q for q in (existing or [])]
    current: list = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(current) < 4:
            current.append(to_original((x, y), scale))

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    title = f"{row['id']} [{row['group']}]"
    while True:
        cv2.imshow(WINDOW, _render(base, scale, quads, current, title))
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            continue
        if key == ord("u") and current:
            current.pop()
        elif key == ord("r"):
            quads, current = [], []
        elif key == ord("a") and len(current) == 4:
            quads.append(current[:])
            current.clear()
        elif key in (13, 10, ord("n")):
            if len(current) == 4:
                quads.append(current[:])
                current.clear()
            if quads and not current:
                return quads
            print("  꼭짓점 4개를 모두 찍어야 저장할 수 있습니다.")
        elif key == ord("s"):
            return None
        elif key in (ord("q"), 27):
            return "quit"


def run(only: list[str] | None = None, redo: bool = False) -> None:
    rows = load_metadata()
    gt = load_ground_truth()
    if only:
        rows = [r for r in rows if r["id"] in only]
    todo = [r for r in rows if redo or r["id"] not in gt]
    print(f"표시할 이미지 {len(todo)}장 (전체 {len(rows)}장, 완료 {len(gt)}장)")
    try:
        for row in todo:
            print(f"- {row['id']} {row['filename']}  ({row['note'] or row['group']})")
            existing = gt.get(row["id"], {}).get("quads") if redo else None
            result = annotate_one(row, existing)
            if result == "quit":
                break
            if result is None:
                print("  건너뜀")
                continue
            gt[row["id"]] = {"quads": result}
            save_ground_truth(gt)
            print(f"  저장: 사각형 {len(result)}개")
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    print(f"완료 {len(gt)}/{len(load_metadata())}장 → data/ground_truth.json")
