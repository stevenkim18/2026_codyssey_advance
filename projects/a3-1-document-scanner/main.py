"""A3-1 문서 스캐너 CLI.

예시 (프로젝트 폴더에서):
    uv run python main.py --mode annotate                 # 정답 꼭짓점 표시 (아직 안 한 이미지만)
    uv run python main.py --mode annotate --only img20    # 특정 이미지만
    uv run python main.py --mode annotate --redo          # 이미 표시한 것도 다시
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser(description="문서 스캐너 (A3-1)")
    ap.add_argument("--mode", choices=["annotate"], required=True)
    ap.add_argument("--only", nargs="+", help="처리할 이미지 id (예: img01 img20)")
    ap.add_argument("--redo", action="store_true", help="이미 표시한 이미지도 다시 표시")
    args = ap.parse_args()

    if args.mode == "annotate":
        from src.annotate import run

        run(only=args.only, redo=args.redo)


if __name__ == "__main__":
    main()
