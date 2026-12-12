"""A3-1 문서 스캐너 CLI.

예시 (프로젝트 폴더에서):
    uv run python main.py                                  # 이미지 경로를 물어본 뒤 창 5개 + 트랙바
    uv run python main.py --image data/images/xxx.png      # 경로 지정
    uv run python main.py --image img08                    # 테스트셋 id로 지정
    uv run python main.py --image img08 --no-gui           # 창 없이 단계별 이미지를 outputs/scans/에 저장
    uv run python main.py --image img08 --blur 7 --low 30 --high 90
    uv run python main.py --mode webcam                    # 웹캠 실시간 검출 (s 저장, q 종료)
    uv run python main.py --mode evaluate                  # 20장 평가 + 파라미터 그리드 + 규칙 실험 (약 30초)
    uv run python main.py --mode evaluate --no-grid        # 그리드 없이 빠르게 (outputs/eval/quick/)
    uv run python main.py --mode eda                       # 히스토그램 EDA 그래프
    uv run python main.py --mode annotate                  # 정답 꼭짓점 표시 (아직 안 한 이미지만)
    uv run python main.py --mode annotate --only img20 --redo
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def resolve_image(text: str) -> tuple[Path, str]:
    """경로 또는 테스트셋 id → (이미지 경로, 결과 폴더 이름)."""
    from src.gui import clean_path
    from src.io_utils import image_path, load_metadata

    text = clean_path(text)
    by_id = {r["id"]: r for r in load_metadata()}
    if text in by_id:
        return image_path(by_id[text]), text
    path = Path(text).expanduser()
    return path, path.stem.replace(" ", "_")


def build_params(args):
    from src.pipeline import Params

    p = Params()
    overrides = {
        "blur_ksize": args.blur,
        "canny_low": args.low,
        "canny_high": args.high,
        "block_size": args.block,
        "thresh_c": args.c,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(p, key, value)
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description="문서 스캐너 (A3-1)")
    ap.add_argument("--mode", choices=["scan", "webcam", "evaluate", "eda", "annotate"], default="scan")
    ap.add_argument("--camera", type=int, default=0, help="webcam: 카메라 번호")
    ap.add_argument("--no-grid", action="store_true", help="evaluate: 파라미터 그리드 생략")
    ap.add_argument("--image", help="이미지 경로 또는 테스트셋 id (생략하면 입력받음)")
    ap.add_argument("--no-gui", action="store_true", help="창 없이 단계별 결과를 파일로 저장")
    ap.add_argument("--blur", type=int, help="가우시안 커널 크기 (홀수로 맞춤)")
    ap.add_argument("--low", type=int, help="Canny 낮은 임계값")
    ap.add_argument("--high", type=int, help="Canny 높은 임계값")
    ap.add_argument("--block", type=int, help="적응형 이진화 블록 크기")
    ap.add_argument("--c", type=int, help="적응형 이진화 상수 C")
    ap.add_argument("--only", nargs="+", help="annotate: 처리할 이미지 id")
    ap.add_argument("--redo", action="store_true", help="annotate: 이미 표시한 이미지도 다시")
    args = ap.parse_args()

    if args.mode == "webcam":
        from src.webcam import WEBCAM_DIR, run_webcam

        saved = run_webcam(args.camera, build_params(args))
        print(f"저장 {len(saved)}개 → {WEBCAM_DIR}")
        return
    if args.mode == "evaluate":
        from src.evaluate import EVAL_DIR, run

        report = run(with_grid=not args.no_grid)
        out = EVAL_DIR if not args.no_grid else EVAL_DIR / "quick"
        for key in ("default", "tuned"):
            if key in report:
                total = report[key]["table"][-1]
                print(f"{report[key]['params']}: {total['success']}/{total['tests']} 성공 ({total['rate']:.0%})")
        print(f"결과 → {out / 'summary.md'}")
        return
    if args.mode == "eda":
        from src.eda import run as run_eda

        for path in run_eda():
            print(path)
        return
    if args.mode == "annotate":
        from src.annotate import run

        run(only=args.only, redo=args.redo)
        return

    from src.io_utils import OUTPUT_DIR, imread

    text = args.image or input("이미지 경로를 입력하세요: ")
    path, stem = resolve_image(text)
    if not path.is_file():
        ap.error(f"이미지 파일이 없습니다: {path}")
    img = imread(path)
    params = build_params(args)

    if args.no_gui:
        from src.gui import save_steps
        from src.pipeline import scan

        result = scan(img, params)
        out_dir = OUTPUT_DIR / "scans" / stem
        saved = save_steps(result, out_dir, stem)
        print(f"{'검출 성공' if result.found else '검출 실패'}: {result.detection.reason}")
        print(f"저장 {len(saved)}개 → {out_dir}")
    else:
        from src.gui import run_gui

        run_gui(img, stem, params)


if __name__ == "__main__":
    main()
