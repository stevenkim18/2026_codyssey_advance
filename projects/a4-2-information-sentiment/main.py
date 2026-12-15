"""A4-2 CLI 진입점.

사용 예시:
    uv run python projects/a4-2-information-sentiment/main.py \
        --text "문의: support@company.co.kr, 전화 02-1234-5678, 일시: 2024년 3월 15일, 참가비: 50,000원. 정말 재미있지 않았어요."

    uv run python projects/a4-2-information-sentiment/main.py \
        --text "Contact admin@cinema.org on March 15, 2024 ($15). An absolutely captivating masterpiece!"

    uv run python projects/a4-2-information-sentiment/main.py \
        --text "주민번호 900101-1234567, 주소 서울특별시 강남구 테헤란로 123" --mask

    uv run python projects/a4-2-information-sentiment/main.py --text "음식은 맛있는데 가격이 비싸요" --aspect

    uv run python projects/a4-2-information-sentiment/main.py --eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 프로젝트 디렉토리를 sys.path에 추가해 루트/서브디렉토리 어느 위치에서 실행해도 동작하게 함
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.pipeline import InformationSentimentPipeline, format_pipeline_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="A4-2 규칙 기반 정보 추출 및 한·영 감성 분석 CLI"
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="분석할 입력 텍스트 (정보 추출 + 감성 분석 동시 수행)",
    )
    parser.add_argument(
        "--lang",
        choices=["auto", "ko", "en"],
        default="auto",
        help="감성 분석 언어 지정 (기본값: auto)",
    )
    parser.add_argument(
        "--no-rules",
        action="store_true",
        help="부정어·강조어·이중부정 규칙을 끄고 단순 사전 합산으로만 분석",
    )
    parser.add_argument(
        "--mask",
        action="store_true",
        help="개인정보(주민번호·카드번호·주소·전화·이메일)를 탐지해 마스킹한 텍스트도 출력 (보너스 1)",
    )
    parser.add_argument(
        "--aspect",
        action="store_true",
        help="한국어 속성(Aspect)별 감성도 출력 (보너스 3)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="결과를 JSON 형식으로 출력",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="정보 추출, 한·영 감성 분석, 보너스 과제 전체 정량 평가 실행",
    )
    parser.add_argument(
        "--skip-bonus",
        action="store_true",
        help="--eval에서 보너스 과제 평가(규칙 vs TF-IDF 등)를 건너뜀",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.eval:
        from src.evaluate import run_full_evaluation

        run_full_evaluation(include_bonus=not args.skip_bonus)
        return 0

    if not args.text:
        sample_text = (
            "문의: support@company.co.kr, 전화 02-1234-5678, "
            "일시: 2024년 3월 15일, 참가비: 50,000원, "
            "링크: https://www.example.com/events?id=42. "
            "행사는 정말 재미있지 않았어요."
        )
        print("[안내] --text 인자가 없어 기본 데모 문장으로 실행합니다.\n")
        text = sample_text
    else:
        text = args.text

    pipeline = InformationSentimentPipeline()
    result = pipeline.run(
        text, lang=args.lang, use_rules=not args.no_rules, mask=args.mask, aspect=args.aspect
    )

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(format_pipeline_result(result))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
