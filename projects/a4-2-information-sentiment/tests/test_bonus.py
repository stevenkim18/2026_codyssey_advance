"""보너스 과제(개인정보 마스킹, Aspect 감성 분석) 단위 테스트."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.aspect import AspectSentimentAnalyzer
from src.privacy import detect_pii, luhn_valid, mask_text


def test_rrn_masking_and_date_validation() -> None:
    masked, ents = mask_text("주민번호 900101-1234567, 외국인 8507075123456")
    assert masked == "주민번호 900101-1******, 외국인 8507075******"
    assert [e.pii_type for e in ents] == ["rrn", "rrn"]
    # 없는 날짜(2월 30일)와 성별 자리 9는 주민번호가 아니다
    assert detect_pii("900230-1234567 / 900101-9234567") == []


def test_card_luhn_check() -> None:
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("1234567890123456")
    masked, ents = mask_text("카드 4111-1111-1111-1111, 임의 1234-5678-9012-3456")
    assert masked == "카드 4111-****-****-1111, 임의 1234-5678-9012-3456"
    assert [e.pii_type for e in ents] == ["card"]


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("배송지: 서울특별시 강남구 테헤란로 123", "배송지: 서울특별시 강남구 **** ***"),
        ("경기 수원시 팔달구 인계동 123-4번지", "경기 수원시 팔달구 *** *******"),
        ("서울에 살고 강남구에서 일해요.", "서울에 살고 강남구에서 일해요."),
    ],
)
def test_address_masking_keeps_region_only(text: str, masked: str) -> None:
    assert mask_text(text)[0] == masked


def test_phone_and_email_masking() -> None:
    masked, _ = mask_text("010-1234-5678, (02) 555-1234, hong.gildong@mail.com, ab@x.io")
    assert masked == "010-****-5678, (02) ***-1234, ho**********@mail.com, a*@x.io"


@pytest.fixture(scope="module")
def aspect_analyzer() -> AspectSentimentAnalyzer:
    return AspectSentimentAnalyzer()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("음식은 맛있는데 가격이 비싸요", {"음식": "positive", "가격": "negative"}),
        ("배우들 연기는 좋았지만 스토리가 너무 뻔했다", {"연기": "positive", "스토리": "negative"}),
        ("배송이 너무 느려서 짜증났어요", {"배송": "negative"}),
        ("정말 재미있는 영화였다", {"전체": "positive"}),
    ],
)
def test_aspect_sentiment(aspect_analyzer: AspectSentimentAnalyzer, text: str, expected: dict[str, str]) -> None:
    result = {k: v.label for k, v in aspect_analyzer.analyze(text).items() if v.label != "neutral"}
    assert result == expected


def test_aspect_polarity_depends_on_aspect(aspect_analyzer: AspectSentimentAnalyzer) -> None:
    # '빠르다'는 배송과 스토리 전개에서는 긍정, '비싸다'는 가격에서 부정이며 부정어가 붙으면 반전된다
    assert aspect_analyzer.analyze("배송이 빠르다")["배송"].label == "positive"
    assert aspect_analyzer.analyze("가격이 비싸지 않다")["가격"].label == "positive"
