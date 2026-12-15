"""개인정보 탐지 및 마스킹 모듈 (보너스 과제 1).

지원 항목과 마스킹 방식:
- 주민등록번호 (rrn)   900101-1234567  -> 900101-1******   (생년월일 + 성별 자리만 남김)
- 카드번호 (card)      1234-5678-9012-3456 -> 1234-****-****-3456 (앞 4자리, 뒤 4자리만 남김)
- 주소 (address)       서울특별시 강남구 테헤란로 123 -> 서울특별시 강남구 ****  (시·군·구까지만 남김)
- 전화번호 (phone)     010-1234-5678 -> 010-****-5678       (가운데 국번 마스킹)
- 이메일 (email)       hong.gildong@mail.com -> ho**********@mail.com (로컬파트 앞 2자만 남김, 3자 이하는 1자)

전화번호와 이메일은 src/extractor.py의 정규식을 그대로 재사용한다.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass

from src.extractor import extract_emails, extract_phones


@dataclass(frozen=True)
class PiiEntity:
    """탐지된 개인정보 한 건."""

    pii_type: str
    raw: str
    masked: str
    span: tuple[int, int]


# ---------------------------------------------------------------------------
# 1. 주민등록번호 (외국인등록번호 포함)
# 의도: YYMMDD-GNNNNNN 형식(하이픈 선택)에서 생년월일이 실제 날짜이고 성별 자리가 1~8인 경우만 추출
# 매칭 범위:
#   - 900101-1234567, 9001011234567, 020315-4123456(2000년대생), 850707-5123456(외국인)
#   - 성별 자리: 1·2(1900년대), 3·4(2000년대), 5·6(외국인 1900년대), 7·8(외국인 2000년대)
#   - 검증: 생년월일 달력 유효성 검사. 2020년 10월 이후 발급 번호는 마지막 검증 숫자가 없어졌으므로
#     체크섬은 검사하지 않는다.
#   - 제외: 앞뒤로 숫자가 이어지는 긴 숫자열(주문번호 등), 2월 30일 같은 없는 날짜
# ---------------------------------------------------------------------------
RRN_PATTERN = re.compile(
    r"""
    (?<!\d)
    (?P<yy>\d{2})(?P<mm>0[1-9]|1[0-2])(?P<dd>0[1-9]|[12]\d|3[01])
    (?P<sep>-?)
    (?P<gender>[1-8])(?P<rest>\d{6})
    (?!\d)
    """,
    re.VERBOSE,
)

# ---------------------------------------------------------------------------
# 2. 카드번호
# 의도: 4-4-4-4(16자리), 4-6-5(AMEX 15자리) 묶음 또는 구분자 없는 13~19자리 숫자 중 Luhn 검사 통과만 추출
# 매칭 범위:
#   - 1234-5678-9012-3456, 1234 5678 9012 3456, 3782-822463-10005, 4111111111111111
#   - 구분자는 하이픈 또는 공백이며 한 번호 안에서 같은 구분자만 허용 (역참조)
#   - 검증: Luhn(mod 10) 체크섬. 임의의 16자리 숫자(계좌·주문번호)는 대부분 탈락한다.
# ---------------------------------------------------------------------------
CARD_PATTERN = re.compile(
    r"""
    (?<![\d-])
    (?:
        \d{4}(?P<s1>[-\s])\d{4}(?P=s1)\d{4}(?P=s1)\d{4}   # 4-4-4-4
    |
        \d{4}(?P<s2>[-\s])\d{6}(?P=s2)\d{5}               # 4-6-5 (AMEX)
    |
        \d{13,19}                                         # 구분자 없음
    )
    (?![\d-])
    """,
    re.VERBOSE,
)

# ---------------------------------------------------------------------------
# 3. 주소 (도로명 / 지번)
# 의도: 광역 지자체 + 시·군·구로 시작하는 주소를 찾아 상세 부분(도로명·건물번호·동·호)을 마스킹
# 매칭 범위:
#   - 도로명: 서울특별시 강남구 테헤란로 123, 경기도 성남시 분당구 판교역로 235, 부산 해운대구 센텀중앙로 55
#            세종특별자치시 한누리대로 2130 (세종은 시·군·구 없음)
#   - 지번:  서울 마포구 상암동 1600, 경기 수원시 팔달구 인계동 123-4번지
#   - 뒤에 붙는 상세 주소: '101동 1203호', '3층', '(역삼동)'
#   - 제외: '서울에 살아요'처럼 도로명·지번 숫자가 없는 지역 언급
# ---------------------------------------------------------------------------
_SIDO = (
    r"(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주"
    r"|충청북|충청남|전라북|전라남|경상북|경상남)"
    r"(?:특별시|광역시|특별자치시|특별자치도|시|도)?"   # '서울시'처럼 줄인 표기 포함
)
ADDRESS_PATTERN = re.compile(
    rf"""
    (?<![가-힣])
    (?P<region>
        {_SIDO}
        (?:\s+[가-힣]{{1,6}}(?:시|군|구)){{0,2}}       # 시·군·구 (최대 2단계: 성남시 분당구)
    )
    (?P<detail>
        \s+
        (?:
            [가-힣0-9]{{1,10}}(?:로|길)\s*\d{{1,4}}(?:-\d{{1,4}})?(?:번길\s*\d{{1,4}}(?:-\d{{1,4}})?)?   # 도로명 + 건물번호
        |
            [가-힣0-9]{{1,8}}(?:동|읍|면|리|가)\s+\d{{1,5}}(?:-\d{{1,5}})?(?:번지)?                     # 지번
        )
        (?:\s*,?\s*(?:\d{{1,4}}동\s*)?\d{{1,5}}호)?                                                  # 동·호수
        (?:\s*\d{{1,3}}층)?
        (?:\s*\([가-힣0-9,\s]{{1,20}}\))?                                                              # (역삼동)
    )
    """,
    re.VERBOSE,
)


def _valid_rrn(match: re.Match[str]) -> bool:
    """주민등록번호 생년월일이 실제 날짜인지 검사한다."""
    gender = int(match.group("gender"))
    century = 1900 if gender in (1, 2, 5, 6) else 2000
    try:
        datetime.date(century + int(match.group("yy")), int(match.group("mm")), int(match.group("dd")))
    except ValueError:
        return False
    return True


def luhn_valid(digits: str) -> bool:
    """Luhn(mod 10) 체크섬을 검사한다. 오른쪽에서 두 번째 자리부터 한 자리 건너 2배."""
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _mask_digits_keep(raw: str, keep_head: int, keep_tail: int) -> str:
    """숫자만 세어 앞 keep_head개, 뒤 keep_tail개를 남기고 나머지 숫자를 '*'로 바꾼다 (구분자는 유지)."""
    total = sum(ch.isdigit() for ch in raw)
    out, seen = [], 0
    for ch in raw:
        if ch.isdigit():
            seen += 1
            out.append(ch if seen <= keep_head or seen > total - keep_tail else "*")
        else:
            out.append(ch)
    return "".join(out)


def detect_pii(text: str) -> list[PiiEntity]:
    """텍스트에서 개인정보를 모두 찾아 위치 순으로 반환한다 (겹치면 먼저 찾은 항목 우선)."""
    found: list[PiiEntity] = []

    def add(entity: PiiEntity) -> None:
        if not any(entity.span[0] < e.span[1] and e.span[0] < entity.span[1] for e in found):
            found.append(entity)

    for m in RRN_PATTERN.finditer(text):
        if _valid_rrn(m):
            raw = m.group(0)
            masked = raw[:6] + m.group("sep") + m.group("gender") + "*" * 6
            add(PiiEntity("rrn", raw, masked, m.span()))

    for m in CARD_PATTERN.finditer(text):
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            add(PiiEntity("card", raw, _mask_digits_keep(raw, 4, 4), m.span()))

    for m in ADDRESS_PATTERN.finditer(text):
        detail = m.group("detail")
        masked = m.group("region") + re.sub(r"\S", "*", detail)
        add(PiiEntity("address", m.group(0), masked, m.span()))

    for e in extract_phones(text):
        # 정규화 결과(010-1234-5678)의 마지막 묶음만 남기고 바로 앞 묶음(국번)을 가린다.
        # 원문 표기((02) 555-1234, 010.1234.5678, +82-10-...)의 구분자는 그대로 둔다.
        groups = e.normalized.split("-")
        tail, mid = groups[-1], (groups[-2] if len(groups) >= 2 else "")
        total = sum(c.isdigit() for c in e.raw)
        if total == 0 or not mid.isdigit():  # 한글 숫자 표기(공일공-...) 등은 통째로 가림
            add(PiiEntity("phone", e.raw, re.sub(r"[^\s-]", "*", e.raw), e.span))
            continue
        masked = _mask_digits_keep(e.raw, total - len(mid) - len(tail), len(tail))
        add(PiiEntity("phone", e.raw, masked, e.span))

    for e in extract_emails(text):
        local, _, domain = e.raw.partition("@")
        if not domain:  # 난독화 표기 등은 통째로 마스킹
            add(PiiEntity("email", e.raw, "*" * len(e.raw), e.span))
            continue
        keep = 2 if len(local) > 3 else 1  # 짧은 로컬파트도 최소 1자 이상 가린다
        add(PiiEntity("email", e.raw, local[:keep] + "*" * (len(local) - keep) + "@" + domain, e.span))

    return sorted(found, key=lambda e: e.span[0])


def mask_text(text: str) -> tuple[str, list[PiiEntity]]:
    """개인정보를 마스킹한 텍스트와 탐지 목록을 반환한다."""
    entities = detect_pii(text)
    out, cursor = [], 0
    for e in entities:
        out.append(text[cursor : e.span[0]])
        out.append(e.masked)
        cursor = e.span[1]
    out.append(text[cursor:])
    return "".join(out), entities


def evaluate_pii(sentences: list[dict] | None = None) -> dict:
    """개인정보 평가 문장으로 유형별 Precision/Recall과 실패 사례를 계산한다 (유형과 원문이 모두 같아야 정답)."""
    import json
    from pathlib import Path

    if sentences is None:
        path = Path(__file__).resolve().parent.parent / "data" / "pii_test_sentences.json"
        sentences = json.loads(path.read_text(encoding="utf-8"))["sentences"]

    types = ["rrn", "card", "address", "phone", "email"]
    counts = {t: {"tp": 0, "fp": 0, "fn": 0} for t in types}
    failures = []
    for item in sentences:
        preds = [(e.pii_type, e.raw) for e in detect_pii(item["text"])]
        golds = [tuple(g) for g in item["expected"]]
        remaining = list(golds)
        sentence_fp = 0
        for pred in preds:
            if pred in remaining:
                counts[pred[0]]["tp"] += 1
                remaining.remove(pred)
            else:
                counts[pred[0]]["fp"] += 1
                sentence_fp += 1
        for gold in remaining:
            counts[gold[0]]["fn"] += 1
        if remaining or sentence_fp:
            failures.append(
                {
                    "id": item["id"],
                    "text": item["text"],
                    "expected": [list(g) for g in golds],
                    "predicted": [list(p) for p in preds],
                    "masked": mask_text(item["text"])[0],
                }
            )

    def prf(c: dict) -> dict:
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 1.0
        r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 1.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {**c, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}

    total = {k: sum(c[k] for c in counts.values()) for k in ("tp", "fp", "fn")}
    return {
        "total_sentences": len(sentences),
        "per_type": {t: prf(c) for t, c in counts.items()},
        "overall_micro": prf(total),
        "failures": failures,
    }
