"""정규표현식 기반 정보 추출 모듈 단위 테스트."""

from __future__ import annotations

import sys
from pathlib import Path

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
