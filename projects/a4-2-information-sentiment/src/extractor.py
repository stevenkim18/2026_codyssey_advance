"""정규표현식(re) 기반 정보 추출 모듈.

지원 패턴 (5종, 각 패턴별 3가지 이상 변형 및 정규화 지원):
1. 이메일 주소 (email)  -> 소문자 통일 (예: support@company.co.kr)
2. 전화번호 (phone)     -> 하이픈 통일 (예: 010-1234-5678, +1-415-555-0199)
3. 날짜 (date)          -> ISO 8601 (예: 2024-03-15)
4. 금액 (amount)        -> 통화 + 정수/실수 정규화 (예: KRW:50000, USD:100)
5. URL (url)            -> 스킴·호스트 소문자화 및 끝 문장부호 제거
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit


@dataclass(frozen=True)
class ExtractedEntity:
    """추출된 개별 정보 엔티티."""

    entity_type: str
    raw: str
    normalized: str
    span: tuple[int, int]
    value: int | float | str | None = None
    currency: str | None = None


# ---------------------------------------------------------------------------
# 1. 이메일 주소 패턴
# 의도: 표준 RFC 형태의 로컬파트@도메인.TLD 구조 추출
# 매칭 범위:
#   - 로컬파트: 영문/숫자 및 . _ % + - 허용 (앞뒤 영문/숫자 경계)
#   - 도메인: 하나 이상의 서브도메인 레이블(영문/숫자/하이픈) + 점(.)
#   - 최상위 도메인(TLD): 영문 2~10자 (예: com, kr, co.kr, ac.uk)
#   - 제외: @username, local@localhost 등 TLD 없는 형식
# ---------------------------------------------------------------------------
EMAIL_PATTERN = re.compile(
    r"""
    (?<![A-Za-z0-9._%+-])                # 앞쪽에 이메일 문자 연속 금지
    (?P<local>[A-Za-z0-9][A-Za-z0-9._%+-]*)  # 로컬파트 (영문/숫자 시작)
    @
    (?P<domain>
        (?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+  # 1개 이상 도메인 레이블
        [A-Za-z]{2,10}                                   # 최상위 도메인(TLD)
    )
    (?![A-Za-z0-9_%+-])                  # 뒤쪽에 이메일 문자 연속 금지
    (?!(?:\.[A-Za-z0-9]))                # 문장 끝 마침표(.)는 허용하되 추가 도메인 레이블은 금지
    """,
    re.VERBOSE,
)


# ---------------------------------------------------------------------------
# 2. 전화번호 패턴 (한국 + 북미 국제번호)
# 의도: 한국 휴대전화/유선/인터넷/대표번호 및 +82/+1 국제번호 변형 추출
# 매칭 범위:
#   - 북미 국제번호: +1 (415) 555-0199, +1-415-555-0199
#   - 한국 국제번호: +82-10-1234-5678, +82 2 123 4567
#   - 한국 지역/이동/인터넷전화: (02) 555-1234, 010-1234-5678, 010.2222.3333, 031 1234 5678
#   - 구분자 없는 한국 휴대전화 11자리: 01099998888
#   - 한국 대표번호: 1588-1234, 1577-1234, 1544-1234, 1644-1234, 1800-1234
#   - 제외: 주문번호(202603159912) 등 앞뒤 숫자가 이어지는 일반 숫자열
# ---------------------------------------------------------------------------
PHONE_PATTERN = re.compile(
    r"""
    (?<!\d)                              # 앞쪽에 숫자 연속 금지
    (?:
        # 변형 A: 북미 국제번호 (+1-XXX-XXX-XXXX, +1 (XXX) XXX-XXXX)
        (?P<us_cc>\+1)[\s.-]*
        \(?(?P<us_area>[2-9]\d{2})\)?[\s.-]*
        (?P<us_mid>\d{3})[\s.-]*
        (?P<us_last>\d{4})
    |
        # 변형 B: 한국 국제번호 (+82-10-1234-5678, +82 2 123 4567)
        (?P<kr_cc>\+82)[\s.-]*
        (?P<kr_area>1[016789]|2|[3-6][1-5]|70)[\s.-]+
        (?P<kr_mid>\d{3,4})[\s.-]+
        (?P<kr_last>\d{4})
    |
        # 변형 C: 한국 국내번호 (구분자 있음: 하이픈/점/공백/괄호)
        \(?(?P<dom_area>01[016789]|02|0[3-6][1-5]|070)\)?[\s.-]+
        (?P<dom_mid>\d{3,4})[\s.-]+
        (?P<dom_last>\d{4})
    |
        # 변형 D: 구분자 없는 한국 휴대전화 11자리 (01099998888)
        (?P<compact_area>01[016789])
        (?P<compact_mid>\d{4})
        (?P<compact_last>\d{4})
    |
        # 변형 E: 한국 대표번호 (1588-1234 등)
        (?P<rep_head>15[4678]\d|16[04678]\d|18[03579]\d)[\s.-]+
        (?P<rep_tail>\d{4})
    )
    (?!\d)                               # 뒤쪽에 숫자 연속 금지
    """,
    re.VERBOSE,
)


# ---------------------------------------------------------------------------
# 3. 날짜 패턴 (한국어 / ISO / 슬래시 / 점 / 영문 월)
# 의도: 다양한 표기의 연-월-일 날짜를 추출하고 ISO 8601(YYYY-MM-DD)로 정규화
# 매칭 범위:
#   - 변형 A: 한국어 년월일 (2024년 3월 15일, 2023년10월3일)
#   - 변형 B: 4자리 연도 구분자 형식 (2024-03-15, 2024/01/05, 2024.11.9)
#   - 변형 C: 영문 Month DD(st|nd|rd|th)?, YYYY (March 15, 2024 / December 1st, 2022)
#   - 변형 D: 영문 DD Mon YYYY (5 Nov 2025)
#   - 변형 E: 미국식 MM/DD/YYYY (08/25/2026)
#   - 변형 F: 2자리 연도 점/슬래시 구분 (25.07.04) — 2000년대(20YY)로 해석
#   - 검증: datetime.date 유효성 검사를 통과하지 못하면 제외 (예: 버전번호 3.13.2)
# ---------------------------------------------------------------------------
_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_MONTH_NAMES_RE = (
    r"January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec"
)

DATE_PATTERN = re.compile(
    rf"""
    (?:
        # 변형 A: 한국어 년월일 (예: 2024년 3월 15일, 2023년10월3일)
        (?<!\d)(?P<ko_y>(?:19|20)\d{{2}})\s*년\s*
        (?P<ko_m>1[0-2]|0?[1-9])\s*월\s*
        (?P<ko_d>3[01]|[12]\d|0?[1-9])\s*일
    |
        # 변형 B: YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD
        (?<!\d)(?P<iso_y>(?:19|20)\d{{2}})(?P<iso_sep>[-/.])
        (?P<iso_m>1[0-2]|0?[1-9])(?P=iso_sep)
        (?P<iso_d>3[01]|[12]\d|0?[1-9])(?!\d)
    |
        # 변형 C: 영문 Month DD(st|nd|rd|th)?, YYYY
        \b(?P<en1_m>{_MONTH_NAMES_RE})\.?\s+
        (?P<en1_d>3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?,?\s+
        (?P<en1_y>(?:19|20)\d{{2}})\b
    |
        # 변형 D: 영문 DD Mon YYYY
        \b(?P<en2_d>3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?\s+
        (?P<en2_m>{_MONTH_NAMES_RE})\.?,?\s+
        (?P<en2_y>(?:19|20)\d{{2}})\b
    |
        # 변형 E: 미국식 MM/DD/YYYY
        (?<!\d)(?P<us_m>1[0-2]|0?[1-9])/
        (?P<us_d>3[01]|[12]\d|0?[1-9])/
        (?P<us_y>(?:19|20)\d{{2}})(?!\d)
    |
        # 변형 F: 2자리 연도 YY.MM.DD 또는 YY/MM/DD (버전번호 3.13.2 제외를 위해 2자리 연도 필수)
        (?<![\d.])(?P<short_y>[0-9]{{2}})(?P<short_sep>[./])
        (?P<short_m>1[0-2]|0[1-9])(?P=short_sep)
        (?P<short_d>3[01]|[12]\d|0[1-9])(?![\d.])
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 4. 금액 패턴 (원화 한글단위 / 숫자+원 / 통화기호 / 달러)
# 의도: 한국 원화 및 미국 달러의 다양한 표기를 추출하고 (통화, 정수/실수)로 정규화
# 매칭 범위:
#   - 변형 A: 한글 단위 복합 원화 (1억 2천만원, 1만 5천원, 8천원, 3.5억원, 500만원)
#   - 변형 B: 원화 기호/코드 선행 (₩35,000, KRW 29,900)
#   - 변형 C: 숫자 + 원 (50,000원, 1000원)
#   - 변형 D: 달러 기호/코드 선행 ($100, $1,250.50, USD 45)
#   - 변형 E: 숫자 + dollars/dollar (45 dollars)
#   - 제외: "관객 1,200명", "3시간" 등 통화 표지가 없는 일반 숫자
# ---------------------------------------------------------------------------
AMOUNT_PATTERN = re.compile(
    r"""
    (?:
        # 변형 A: 한글 단위 복합 원화 (조/억/만/천/백 단위 + 원)
        # 예: 1억 2천만원, 1만 5천원, 8천원, 3.5억원, 500만원
        (?<!\d)(?P<kr_unit_expr>
            (?:
                \d+(?:,\d{3})*(?:\.\d+)?\s*(?:조|억|천만|백만|십만|만|천|백)
                (?:\s*\d+(?:,\d{3})*(?:\.\d+)?\s*(?:억|천만|백만|십만|만|천|백))*
            )
            \s*원
        )
    |
        # 변형 B: 원화 기호(₩) 또는 통화코드(KRW) 선행
        (?P<kr_prefix>(?:₩|KRW)\s*)(?P<kr_prefix_num>\d+(?:,\d{3})*(?:\.\d+)?)(?!\d)
    |
        # 변형 C: 일반 숫자 + 원 (예: 50,000원, 1000원)
        (?<!\d)(?P<kr_num>\d+(?:,\d{3})*(?:\.\d+)?)\s*원
    |
        # 변형 D: 달러 기호($) 또는 통화코드(USD) 선행 (단, $50K처럼 K 접미사는 미지원으로 한계 유지)
        (?P<usd_prefix>(?:\$|USD\s+))(?P<usd_prefix_num>\d+(?:,\d{3})*(?:\.\d+)?)(?![\dA-Za-z])
    |
        # 변형 E: 숫자 + dollar(s)
        (?<!\d)(?P<usd_num>\d+(?:,\d{3})*(?:\.\d+)?)\s*dollars?\b
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 5. URL 패턴
# 의도: http/https 프로토콜 URL 및 www.로 시작하는 URL 추출
# 매칭 범위:
#   - 스킴: http:// 또는 https:// (대소문자 무관) 또는 www.
#   - 호스트: 영문/숫자/하이픈/점으로 구성된 도메인 + 선택적 포트(:8080)
#   - 경로/쿼리/프래그먼트: ASCII URL 허용 문자만 매칭 (한국어 조사 '에서' 등 자동 분리)
#   - 제외: 이메일 주소(admin@company.co.kr), 공백/꺾쇠/괄호 등 구분 문자
# ---------------------------------------------------------------------------
URL_PATTERN = re.compile(
    r"""
    (?<![A-Za-z0-9@._-])                 # 이메일(@)이나 영숫자 바로 뒤 매칭 방지
    (?P<url>
        (?:https?://|www\.)              # http://, https:// 또는 www. 시작
        [A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+  # 도메인 (최소 1개의 점 포함)
        (?::\d{1,5})?                    # 선택적 포트 번호
        (?:/[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]*)?  # 경로/쿼리/프래그먼트 (ASCII만)
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)


def extract_emails(text: str) -> list[ExtractedEntity]:
    """텍스트에서 이메일 주소를 추출하고 소문자로 정규화한다."""
    results: list[ExtractedEntity] = []
    for match in EMAIL_PATTERN.finditer(text):
        raw = match.group(0)
        normalized = raw.lower()
        results.append(
            ExtractedEntity(
                entity_type="email",
                raw=raw,
                normalized=normalized,
                span=match.span(),
                value=normalized,
            )
        )
    return results


def extract_phones(text: str) -> list[ExtractedEntity]:
    """텍스트에서 전화번호를 추출하고 하이픈 통일 형식으로 정규화한다."""
    results: list[ExtractedEntity] = []
    for match in PHONE_PATTERN.finditer(text):
        raw = match.group(0)
        groups = match.groupdict()

        if groups["us_cc"]:
            normalized = f"+1-{groups['us_area']}-{groups['us_mid']}-{groups['us_last']}"
        elif groups["kr_cc"]:
            area = groups["kr_area"]
            if not area.startswith("0"):
                area = "0" + area
            normalized = f"{area}-{groups['kr_mid']}-{groups['kr_last']}"
        elif groups["dom_area"]:
            normalized = f"{groups['dom_area']}-{groups['dom_mid']}-{groups['dom_last']}"
        elif groups["compact_area"]:
            normalized = (
                f"{groups['compact_area']}-{groups['compact_mid']}-{groups['compact_last']}"
            )
        else:
            normalized = f"{groups['rep_head']}-{groups['rep_tail']}"

        results.append(
            ExtractedEntity(
                entity_type="phone",
                raw=raw,
                normalized=normalized,
                span=match.span(),
                value=normalized,
            )
        )
    return results


def extract_dates(text: str) -> list[ExtractedEntity]:
    """텍스트에서 날짜를 추출하고 ISO 8601(YYYY-MM-DD)로 정규화한다."""
    results: list[ExtractedEntity] = []
    for match in DATE_PATTERN.finditer(text):
        groups = match.groupdict()
        if groups["ko_y"]:
            year, month, day = int(groups["ko_y"]), int(groups["ko_m"]), int(groups["ko_d"])
        elif groups["iso_y"]:
            year, month, day = int(groups["iso_y"]), int(groups["iso_m"]), int(groups["iso_d"])
        elif groups["en1_y"]:
            year = int(groups["en1_y"])
            month = _MONTH_MAP[groups["en1_m"].lower()]
            day = int(groups["en1_d"])
        elif groups["en2_y"]:
            year = int(groups["en2_y"])
            month = _MONTH_MAP[groups["en2_m"].lower()]
            day = int(groups["en2_d"])
        elif groups["us_y"]:
            year, month, day = int(groups["us_y"]), int(groups["us_m"]), int(groups["us_d"])
        else:
            year = 2000 + int(groups["short_y"])
            month = int(groups["short_m"])
            day = int(groups["short_d"])

        # 실제 달력상 유효한 날짜인지 검증 (예: 2월 30일 등 거짓 매칭 차단)
        try:
            iso_date = datetime.date(year, month, day).isoformat()
        except ValueError:
            continue

        results.append(
            ExtractedEntity(
                entity_type="date",
                raw=match.group(0),
                normalized=iso_date,
                span=match.span(),
                value=iso_date,
            )
        )
    return results


def _parse_korean_unit_amount(expr: str) -> int:
    """'1억 2천만원', '1만 5천원', '3.5억원' 등 한글 단위 금액을 정수로 변환한다."""
    unit_multipliers = {
        "조": 10**12,
        "억": 10**8,
        "천만": 10**7,
        "백만": 10**6,
        "십만": 10**5,
        "만": 10**4,
        "천": 10**3,
        "백": 10**2,
    }
    token_re = re.compile(
        r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(조|억|천만|백만|십만|만|천|백)"
    )
    total = 0.0
    for num_str, unit in token_re.findall(expr):
        total += float(num_str.replace(",", "")) * unit_multipliers[unit]
    return round(total)


def _format_number(num: float) -> tuple[int | float, str]:
    """소수부가 0이면 정수로, 아니면 소수로 반환한다."""
    if float(num).is_integer():
        int_val = round(num)
        return int_val, str(int_val)
    return num, f"{num:g}"


def extract_amounts(text: str) -> list[ExtractedEntity]:
    """텍스트에서 금액을 추출하고 통화·정수(또는 소수)로 정규화한다."""
    results: list[ExtractedEntity] = []
    for match in AMOUNT_PATTERN.finditer(text):
        groups = match.groupdict()
        raw = match.group(0)

        if groups["kr_unit_expr"]:
            val_int = _parse_korean_unit_amount(groups["kr_unit_expr"])
            value: int | float = val_int
            currency = "KRW"
            normalized = f"KRW:{val_int}"
        elif groups["kr_prefix_num"] or groups["kr_num"]:
            num_str = groups["kr_prefix_num"] or groups["kr_num"]
            value, val_str = _format_number(float(num_str.replace(",", "")))
            currency = "KRW"
            normalized = f"KRW:{val_str}"
        else:
            num_str = groups["usd_prefix_num"] or groups["usd_num"]
            value, val_str = _format_number(float(num_str.replace(",", "")))
            currency = "USD"
            normalized = f"USD:{val_str}"

        results.append(
            ExtractedEntity(
                entity_type="amount",
                raw=raw,
                normalized=normalized,
                span=match.span(),
                value=value,
                currency=currency,
            )
        )
    return results


def _normalize_url(raw_url: str) -> str:
    """URL 끝 문장부호/닫는 괄호를 정리하고 스킴·호스트를 소문자로 통일한다."""
    cleaned = raw_url.rstrip(".,;:!?'\">]}")
    # 여는 괄호보다 닫는 괄호가 많으면 뒤쪽 닫는 괄호 제거 (예: (https://example.com))
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1]

    if cleaned.lower().startswith("www."):
        cleaned = "https://" + cleaned

    parts = urlsplit(cleaned)
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path,
            parts.query,
            parts.fragment,
        )
    )


def extract_urls(text: str) -> list[ExtractedEntity]:
    """텍스트에서 URL을 추출하고 정규화한다."""
    results: list[ExtractedEntity] = []
    for match in URL_PATTERN.finditer(text):
        raw_matched = match.group("url")
        # 끝 문장부호 제거 시 span도 실제 추출 범위에 맞게 조정
        stripped = raw_matched.rstrip(".,;:!?'\">]}")
        while stripped.endswith(")") and stripped.count(")") > stripped.count("("):
            stripped = stripped[:-1]
        start = match.start("url")
        end = start + len(stripped)
        normalized = _normalize_url(stripped)

        results.append(
            ExtractedEntity(
                entity_type="url",
                raw=stripped,
                normalized=normalized,
                span=(start, end),
                value=normalized,
            )
        )
    return results


EXTRACTORS = {
    "email": extract_emails,
    "phone": extract_phones,
    "date": extract_dates,
    "amount": extract_amounts,
    "url": extract_urls,
}


def extract_all(text: str) -> dict[str, list[ExtractedEntity]]:
    """입력 텍스트에서 5가지 패턴(이메일, 전화번호, 날짜, 금액, URL)을 모두 추출한다."""
    return {name: fn(text) for name, fn in EXTRACTORS.items()}


def format_extraction_result(extracted: dict[str, list[ExtractedEntity]]) -> str:
    """추출 결과를 사람이 읽기 쉬운 문자열로 포맷한다."""
    label_map = {
        "email": "이메일",
        "phone": "전화",
        "date": "날짜",
        "amount": "금액",
        "url": "URL",
    }
    lines: list[str] = []
    for key, label in label_map.items():
        items = extracted.get(key, [])
        if not items:
            continue
        for item in items:
            suffix = "" if item.raw == item.normalized else f" (원문: {item.raw})"
            if key == "amount" and item.currency == "KRW":
                lines.append(f"- {label}: {item.value}원 [{item.normalized}]{suffix}")
            else:
                lines.append(f"- {label}: {item.normalized}{suffix}")
    return "\n".join(lines) if lines else "- 추출된 정보가 없습니다."


def quick_eval_summary() -> dict[str, Any]:
    """60개 테스트 문장에 대해 패턴별 추출 결과를 빠르게 점검한다."""
    from src.data import load_ie_test_sentences

    sentences = load_ie_test_sentences()
    summary: dict[str, dict[str, int]] = {
        k: {"tp": 0, "fp": 0, "fn": 0} for k in EXTRACTORS
    }
    failures: list[dict[str, Any]] = []

    for item in sentences:
        pat = item["pattern"]
        preds = [e.normalized for e in EXTRACTORS[pat](item["text"])]
        golds = list(item["expected"])

        remaining_golds = list(golds)
        tp = 0
        for p in preds:
            if p in remaining_golds:
                tp += 1
                remaining_golds.remove(p)
        fp = len(preds) - tp
        fn = len(remaining_golds)

        summary[pat]["tp"] += tp
        summary[pat]["fp"] += fp
        summary[pat]["fn"] += fn
        if fp > 0 or fn > 0:
            failures.append(
                {
                    "id": item["id"],
                    "pattern": pat,
                    "difficulty": item["difficulty"],
                    "variant": item["variant"],
                    "text": item["text"],
                    "expected": golds,
                    "predicted": preds,
                }
            )
    return {"summary": summary, "failures": failures}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    res = quick_eval_summary()
    for pat, m in res["summary"].items():
        tp, fp, fn = m["tp"], m["fp"], m["fn"]
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        print(f"{pat:7s} | TP={tp:2d} FP={fp:2d} FN={fn:2d} | P={prec:.3f} R={rec:.3f}")
    print(f"\n총 실패 케이스: {len(res['failures'])}건")
    for f in res["failures"]:
        print(f"  - [{f['id']}][{f['difficulty']}] {f['variant']}: pred={f['predicted']} vs gold={f['expected']}")
