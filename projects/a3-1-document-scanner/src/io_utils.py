"""경로, 이미지 입출력, 메타데이터와 정답 꼭짓점 읽기/쓰기."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
METADATA_CSV = DATA_DIR / "metadata.csv"
GROUND_TRUTH_JSON = DATA_DIR / "ground_truth.json"
OUTPUT_DIR = PROJECT_DIR / "outputs"

GROUPS = {
    "easy": "단순 배경 + 정면",
    "shadow": "그림자 있음",
    "tilted": "강한 기울어짐",
    "complex": "복잡한 배경",
}


def imread(path: str | Path) -> np.ndarray:
    """한글 경로도 읽을 수 있게 바이트로 읽어 디코딩한다 (BGR)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray) -> None:
    """한글 경로에도 저장할 수 있게 인코딩 후 바이트로 쓴다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"이미지를 인코딩할 수 없습니다: {path}")
    buf.tofile(str(path))


def load_metadata(path: Path = METADATA_CSV) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["tags"] = [t for t in row["tags"].split(";") if t]
    return rows


def image_path(row: dict) -> Path:
    return IMAGE_DIR / row["filename"]


def load_ground_truth(path: Path = GROUND_TRUTH_JSON) -> dict:
    """{id: {"quads": [[[x, y] x 4], ...]}} 형태. 파일이 없으면 빈 dict."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_ground_truth(gt: dict, path: Path = GROUND_TRUTH_JSON) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(gt.items())), f, ensure_ascii=False, indent=2)
        f.write("\n")
