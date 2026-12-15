"""정규표현식 기반 정보 추출 모듈 단위 테스트."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.data import load_ie_test_sentences
from src.extractor import (
    extract_all,
    extract_amounts,
    extract_dates,
    extract_emails,
    extract_phones,
    extract_urls,
)


def test_extract_emails_variants_and_normalization() -> None:
    text = (
        "Contact Admin (Sales.Team@Enterprise.ORG) or dev+tag@sub.domain.co.kr. "
        "Invalid @handle and local@localhost should be ignored."
    )
    results = [e.normalized for e in extract_emails(text)]
    assert results == ["sales.team@enterprise.org", "dev+tag@sub.domain.co.kr"]


def test_extract_phones_variants_and_normalization() -> None:
    text = (
        "휴대폰 010.1234.5678, 서울 (02) 555-1234, 국제 +82-10-8765-4321, "
        "붙여쓰기 01099998888, 대표번호 1588-1234, 미국 +1 (415) 555-0199. "
        "주문번호 202603159912는 제외."
    )
    results = [e.normalized for e in extract_phones(text)]
    assert results == [
        "010-1234-5678",
        "02-555-1234",
        "010-8765-4321",
        "010-9999-8888",
        "1588-1234",
        "+1-415-555-0199",
    ]


def test_extract_dates_variants_and_calendar_validation() -> None:
    text = (
        "2024년 3월 15일, 2024/01/05, 2024.11.9, 25.07.04, "
        "March 15, 2024, 5 Nov 2025, 08/25/2026. "
        "버전 3.13.2 및 잘못된 날짜 2024-02-30 제외."
    )
    results = [e.normalized for e in extract_dates(text)]
    assert results == [
        "2024-03-15",
        "2024-01-05",
        "2024-11-09",
        "2025-07-04",
        "2024-03-15",
        "2025-11-05",
        "2026-08-25",
    ]


def test_extract_amounts_korean_and_usd() -> None:
    text = (
        "참가비 50,000원, 제작비 1억 2천만원, 티켓 1만 5천원, "
        "매출 3.5억원, ₩35,000, KRW 29,900, $100, $1,250.50, 45 dollars. "
        "관객 1,200명은 제외."
    )
    entities = extract_amounts(text)
    assert [e.normalized for e in entities] == [
        "KRW:50000",
        "KRW:120000000",
        "KRW:15000",
        "KRW:350000000",
        "KRW:35000",
        "KRW:29900",
        "USD:100",
        "USD:1250.5",
        "USD:45",
    ]
    assert entities[0].value == 50000
    assert entities[1].value == 120000000
    assert entities[6].value == 100


def test_extract_urls_variants_and_korean_josa_boundary() -> None:
    text = (
        "링크: <https://www.example.com/path?q=1>, "
        "홈페이지 www.naver.com/news 에서 확인, "
        "https://movie.daum.net/ranking에서 순위 보기, "
        "HTTPS://WWW.IMDB.COM/title/tt0111161/ 및 "
        "이메일 admin@company.co.kr은 URL 아님."
    )
    results = [e.normalized for e in extract_urls(text)]
    assert results == [
        "https://www.example.com/path?q=1",
        "https://www.naver.com/news",
        "https://movie.daum.net/ranking",
        "https://www.imdb.com/title/tt0111161/",
    ]


def test_all_normal_ie_dataset_cases_pass() -> None:
    sentences = load_ie_test_sentences()
    assert len(sentences) >= 50
    normal_cases = [s for s in sentences if s["difficulty"] == "normal"]
    assert len(normal_cases) == 50

    for item in normal_cases:
        extracted = extract_all(item["text"])[item["pattern"]]
        preds = [e.normalized for e in extracted]
        assert preds == item["expected"], f"Failed on {item['id']}: {preds} != {item['expected']}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2천5백만원", 25_000_000),
        ("1억 2천5백만원", 125_000_000),
        ("1억 2천만원", 120_000_000),
        ("2천억원", 200_000_000_000),
        ("1조 2천억원", 1_200_000_000_000),
        ("1만 5천원", 15_000),
        ("3.5억원", 350_000_000),
    ],
)
def test_korean_unit_amount_hierarchical_parsing(text: str, expected: int) -> None:
    # 소단위(천/백)는 다음 대단위(만/억/조)에 곱해져야 한다: 2천5백만 = (2000 + 500) * 10^4
    entities = extract_amounts(text)
    assert [e.value for e in entities] == [expected]


@pytest.mark.parametrize("text", ["제3원칙에 따라 처리", "2원화 정책", "3원자 분자"])
def test_amount_rejects_won_prefixed_nouns(text: str) -> None:
    assert extract_amounts(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [("100원인데 비싸다", "KRW:100"), ("5만원정도 들었다", "KRW:50000"), ("가격,5000원", "KRW:5000")],
)
def test_amount_keeps_won_with_josa_or_suffix(text: str, expected: str) -> None:
    assert [e.normalized for e in extract_amounts(text)] == [expected]


# ---------------------------------------------------------------------------
# 2차 정규식 개선 (1차 검증셋 실패 유형을 일반화해 반영한 규칙)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("고객센터 (031)123-4567로", ["031-123-4567"]),
        ("예약 (010)3333-4444", ["010-3333-4444"]),
        ("해외 +82-(0)2-345-6789", ["02-345-6789"]),
        ("연락처는 공일공-일이삼사-오육칠팔입니다", ["010-1234-5678"]),
        ("계좌 110-123-456789", []),
    ],
)
def test_phone_second_round_variants(text: str, expected: list[str]) -> None:
    assert [e.normalized for e in extract_phones(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("마감일은 2025. 3. 31.입니다", ["2025-03-31"]),
        ("주문번호 2024-01-15-001 건이 2024년 1월 16일에", ["2024-01-16"]),
        ("Server 10.12.31.4 restarted", []),
    ],
)
def test_date_second_round_variants(text: str, expected: list[str]) -> None:
    assert [e.normalized for e in extract_dates(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The ticket costs 12.99 USD.", ["USD:12.99"]),
        ("Box office reached US$12,000", ["USD:12000"]),
        ("budget of $50K and $1.2M", ["USD:50000", "USD:1200000"]),
        ("가격은 삼만 오천원 정도", ["KRW:35000"]),
        ("금 일백만원정", ["KRW:1000000"]),
        ("천원짜리 팝콘", ["KRW:1000"]),
    ],
)
def test_amount_second_round_variants(text: str, expected: list[str]) -> None:
    assert [e.normalized for e in extract_amounts(text)] == expected


@pytest.mark.parametrize(
    "text, expected, value",
    [
        # 회귀: '{:g}' 형식이 유효숫자 6자리로 자르고 지수 표기로 바꾸던 버그, float 곱셈 오차
        ("deal worth $8.2M", "USD:8200000", 8200000),
        ("invoice $12,345.67", "USD:12345.67", 12345.67),
        ("total $1,234,567.89 paid", "USD:1234567.89", 1234567.89),
        ("결제 ₩1,234.5", "KRW:1234.5", 1234.5),
        ("1,250.50 dollars", "USD:1250.5", 1250.5),
    ],
)
def test_amount_large_and_decimal_values_are_not_truncated(text: str, expected: str, value: float) -> None:
    [entity] = extract_amounts(text)
    assert entity.normalized == expected
    assert entity.value == value


@pytest.mark.parametrize("text", ["회사원 3명", "조원들과 함께", "구원받았다", "공무원 시험"])
def test_hangul_amount_rejects_common_nouns(text: str) -> None:
    # 단위 글자(십/백/천/만/억/조)가 없거나 앞말에 붙은 '원'은 금액이 아니다
    assert extract_amounts(text) == []


def test_email_idn_and_obfuscated() -> None:
    assert [e.normalized for e in extract_emails("메일 주소: 홍길동@회사.한국으로")] == ["홍길동@회사.한국"]
    assert [e.normalized for e in extract_emails("help [at] service [dot] co [dot] kr")] == [
        "help@service.co.kr"
    ]
    # 공백만 넣은 표기와 SNS 멘션은 제외
    assert extract_emails("contact @ mycompany . com, @movie_fan") == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("https://ko.wikipedia.org/wiki/정규_표현식 참고", ["https://ko.wikipedia.org/wiki/정규_표현식"]),
        ("https://namu.wiki/w/기생충에서 확인", ["https://namu.wiki/w/기생충"]),
        ("https://movie.daum.net/ranking에서 순위", ["https://movie.daum.net/ranking"]),
        ("소스는 github.com/python/cpython 에", ["https://github.com/python/cpython"]),
        ("Open report.pdf and numpy v2.1.0", []),
    ],
)
def test_url_korean_path_and_bare_domain(text: str, expected: list[str]) -> None:
    assert [e.normalized for e in extract_urls(text)] == expected
