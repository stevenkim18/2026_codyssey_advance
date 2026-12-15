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
# 보조 패턴(아래 EMAIL_IDN_PATTERN, EMAIL_OBFUSCATED_PATTERN):
#   - 한글 국제화 이메일(홍길동@회사.한국): 최상위 도메인이 한글 ccTLD '한국'일 때만 허용
#   - 난독화 이메일(help [at] service [dot] co [dot] kr): 괄호로 감싼 at/dot 치환만 허용
#     ('contact @ mycompany . com'처럼 공백만 넣은 표기는 SNS 멘션과 구분이 어려워 제외)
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

# 한글 국제화 이메일: 로컬파트는 한글/영숫자, 도메인 레이블은 한글/영숫자, TLD는 '한국'으로 고정.
# 앞에는 공백·문장 시작·여는 괄호·콜론만 허용해 '담당자메일홍길동@...'처럼 앞말이 섞이는 것을 막는다.
# TLD 뒤에 붙는 조사('회사.한국으로')는 매칭에 포함되지 않는다.
EMAIL_IDN_PATTERN = re.compile(
    r"""
    (?:(?<=^)|(?<=[\s:<(\[,;'"]))                        # 앞쪽 경계: 문장 시작 또는 구분자 뒤만 허용
    (?P<local>[가-힣A-Za-z0-9][가-힣A-Za-z0-9._-]*)       # 캡처(local): 한글/영숫자 시작 + 0회 이상 반복
    @
    (?P<domain>                                          # 캡처(domain): 도메인 레이블 1회 이상(+) + '한국' TLD
        (?:[가-힣A-Za-z0-9](?:[가-힣A-Za-z0-9-]*[가-힣A-Za-z0-9])?\.)+한국
    )
    """,
    re.VERBOSE,
)

# 난독화 이메일: '[at]', '(at)', '[dot]', '(dot)'처럼 괄호로 감싼 치환어만 인정한다.
EMAIL_OBFUSCATED_PATTERN = re.compile(
    r"""
    (?<![A-Za-z0-9._%+-])                                # 앞쪽 경계: 이메일 문자 연속 금지
    (?P<local>[A-Za-z0-9][A-Za-z0-9._%+-]*)              # 캡처(local): 로컬파트 (1자 + 0회 이상 반복)
    \s*[\[(]\s*at\s*[\])]\s*                             # 괄호로 감싼 'at' 치환자 + 선택 공백(\s*)
    (?P<domain>                                          # 캡처(domain): 레이블 + ('[dot]'|'.' + 레이블) 1회 이상(+)
        [A-Za-z0-9-]+
        (?:\s*(?:[\[(]\s*dot\s*[\])]|\.)\s*[A-Za-z0-9-]+)+
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)
_OBFUSCATED_DOT_RE = re.compile(r"\s*(?:[\[(]\s*dot\s*[\])]|\.)\s*", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 2. 전화번호 패턴 (한국 + 북미 국제번호)
# 의도: 한국 휴대전화/유선/인터넷/대표번호 및 +82/+1 국제번호 변형 추출
# 매칭 범위:
#   - 북미 국제번호: +1 (415) 555-0199, +1-415-555-0199
#   - 한국 국제번호: +82-10-1234-5678, +82 2 123 4567
#   - 한국 국제번호 + 국내 0 표기: +82-(0)2-345-6789
#   - 한국 지역/이동/인터넷전화: (02) 555-1234, (031)123-4567, 010-1234-5678, 010.2222.3333, 031 1234 5678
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
        (?P<kr_cc>\+82)[\s.-]*(?:\(0\)[\s.-]*)?
        (?P<kr_area>1[016789]|2|[3-6][1-5]|70)[\s.-]+
        (?P<kr_mid>\d{3,4})[\s.-]+
        (?P<kr_last>\d{4})
    |
        # 변형 C: 한국 국내번호 (구분자 있음: 하이픈/점/공백/괄호)
        # 국번 뒤는 '구분자 1개 이상' 또는 '닫는 괄호 + 구분자 0개 이상' ((031)123-4567)
        \(?(?P<dom_area>01[016789]|02|0[3-6][1-5]|070)(?:\)[\s.-]*|[\s.-]+)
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

# 한글 숫자 전화번호: '공일공-일이삼사-오육칠팔'처럼 하이픈으로 3-4-4(또는 2-3/4-4) 묶음이 나뉜 경우만 인정.
# 한 글자 숫자(영/공/일/이/삼/사/오/육/륙/칠/팔/구)로만 이루어진 묶음이어야 하므로 일반 단어와 겹치지 않는다.
_KO_DIGIT_MAP: dict[str, str] = {
    "공": "0", "영": "0", "일": "1", "이": "2", "삼": "3", "사": "4",
    "오": "5", "육": "6", "륙": "6", "칠": "7", "팔": "8", "구": "9",
}
_KO_DIGIT_CLASS = "[공영일이삼사오육륙칠팔구]"
PHONE_HANGUL_PATTERN = re.compile(
    rf"""
    (?<![가-힣])                          # 앞쪽 경계: 일반 한글 단어 내부 매칭 금지
    (?P<a>{_KO_DIGIT_CLASS}{{2,3}})-      # 캡처(a): 지역/식별번호 2~3자리({{2,3}})
    (?P<b>{_KO_DIGIT_CLASS}{{3,4}})-      # 캡처(b): 국번 3~4자리({{3,4}})
    (?P<c>{_KO_DIGIT_CLASS}{{4}})         # 캡처(c): 가입자번호 정확히 4자리({{4}})
    (?![가-힣]*\d)                        # 뒤쪽 경계: 한글+숫자 결합 식별자 제외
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
#   - 변형 G: 공문서식 점+공백 (2025. 3. 31., 2024. 7. 1)
#   - 변형 B 경계: 날짜 뒤에 같은 구분자+숫자가 이어지면(주문번호 2024-01-15-001) 날짜가 아닌 식별자로 보고 제외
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
        (?P<iso_d>3[01]|[12]\d|0?[1-9])(?!\d)(?!(?P=iso_sep)\d)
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
    |
        # 변형 G: 공문서식 YYYY. M. D(.) — 점 뒤 공백을 1개 이상 요구해 변형 B(2024.11.9)와 구분
        (?<!\d)(?P<dot_y>(?:19|20)\d{{2}})\.\s+
        (?P<dot_m>1[0-2]|0?[1-9])\.\s+
        (?P<dot_d>3[01]|[12]\d|0?[1-9])(?!\d)
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 4. 금액 패턴 (원화 한글단위 / 숫자+원 / 통화기호 / 달러)
# 의도: 한국 원화 및 미국 달러의 다양한 표기를 추출하고 (통화, 정수/실수)로 정규화
# 매칭 범위:
#   - 변형 A: 한글 단위 복합 원화 (1억 2천만원, 2천5백만원, 1만 5천원, 3.5억원, 2천억원)
#     단위 = [천|백|십]? + [조|억|만] 또는 단독 [천|백|십] (예: 천만, 5백만, 2천억)
#   - 변형 B: 원화 기호/코드 선행 (₩35,000, KRW 29,900)
#   - 변형 C: 숫자 + 원 (50,000원, 1000원)
#   - 변형 D: 달러 기호/코드 선행 ($100, $1,250.50, USD 45, US$12,000) + K/M/B 약어 ($50K, $1.2M)
#   - 변형 E: 숫자 + dollars/dollar/USD 후행 (45 dollars, 12.99 USD)
#   - 보조 패턴(AMOUNT_HANGUL_PATTERN): 순한글 수사 금액 (삼만 오천원, 일백만원정)
#   - 제외: "관객 1,200명", "3시간" 등 통화 표지가 없는 일반 숫자
#   - 제외: '원'으로 시작하는 일반 명사 ("제3원칙", "2원화 정책", "원자", "원리") 및 서수 '제N'
#     ('원' 뒤 칙/화/자/장/래/본/리/작/형/점/소 금지, 숫자 앞 '제' 금지)
#     단, "100원인데", "5만원정도", "3천원짜리"처럼 조사·어미·의존명사가 붙는 경우는 허용
# ---------------------------------------------------------------------------
# 한글 금액 단위: 소단위(천/백/십) + 대단위(조/억/만) 결합 또는 소단위 단독
_KR_UNIT_RE = r"(?:[천백십]?[조억만]|[천백십])"
# '원' 뒤에 오면 금액이 아니라 일반 명사(원칙, 원화, 원자, 원장, 원래, 원본, 원리, 원작, 원형, 원점, 원소)로 보는 글자
_WON_TAIL_GUARD = r"(?![칙화자장래본리작형점소])"

AMOUNT_PATTERN = re.compile(
    rf"""
    (?:
        # 변형 A: 한글 단위 복합 원화 (조/억/만 대단위 + 천/백/십 소단위 + 원)
        # 예: 1억 2천만원, 2천5백만원, 1만 5천원, 8천원, 3.5억원, 500만원
        (?<![\d제])(?P<kr_unit_expr>
            (?:
                \d+(?:,\d{{3}})*(?:\.\d+)?\s*{_KR_UNIT_RE}
                (?:\s*\d+(?:,\d{{3}})*(?:\.\d+)?\s*{_KR_UNIT_RE})*
            )
            \s*원{_WON_TAIL_GUARD}
        )
    |
        # 변형 B: 원화 기호(₩) 또는 통화코드(KRW) 선행
        (?P<kr_prefix>(?:₩|KRW)\s*)(?P<kr_prefix_num>\d+(?:,\d{{3}})*(?:\.\d+)?)(?!\d)
    |
        # 변형 C: 일반 숫자 + 원 (예: 50,000원, 1000원), 서수 '제3원칙' 등은 제외
        (?<![\d제])(?P<kr_num>\d+(?:,\d{{3}})*(?:\.\d+)?)\s*원{_WON_TAIL_GUARD}
    |
        # 변형 D: 달러 기호($, US$) 또는 통화코드(USD) 선행 + 선택적 약어 K(천)/M(백만)/B(십억)
        (?P<usd_prefix>(?:(?:US)?\$|USD\s+))(?P<usd_prefix_num>\d+(?:,\d{{3}})*(?:\.\d+)?)
        (?P<usd_suffix>[KMB](?![A-Za-z]))?(?![\dA-Za-z])
    |
        # 변형 E: 숫자 + dollar(s) 또는 통화코드 USD 후행
        (?<![\d.])(?P<usd_num>\d+(?:,\d{{3}})*(?:\.\d+)?)\s*(?:dollars?|USD)\b
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)

# 순한글 수사 금액: '삼만 오천원', '일백만원정', '천원'.
# 오탐 방지: (1) 단위 글자(십/백/천/만/억/조)가 최소 1개 있어야 함 — '사원', '구원', '이원' 제외
#            (2) '조원'(팀원), '억원'처럼 대단위 한 글자만 있는 경우 제외
#            (3) 앞 글자가 한글이면 제외 — '회사원', '공무원' 등 단어 내부 매칭 방지
#            (4) '원' 뒤 일반 명사 글자 금지(_WON_TAIL_GUARD)
_KO_NUM_DIGITS: dict[str, int] = {
    "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "륙": 6, "칠": 7, "팔": 8, "구": 9,
}
_KO_NUM_CHARS = "[일이삼사오육륙칠팔구십백천만억조]"
AMOUNT_HANGUL_PATTERN = re.compile(
    rf"""
    (?<![가-힣])                                          # 앞쪽 경계: '회사원'·'공무원' 등 단어 내부 매칭 금지
    (?P<expr>                                             # 캡처(expr): 순한글 수사 금액 본문
        (?!(?:조|억)\s*원)                                 # 부정 전방탐색: '조원', '억원' 단독 제외
        {_KO_NUM_CHARS}*[십백천만억조]{_KO_NUM_CHARS}*      # 단위 글자 최소 1개 포함(*로 앞뒤 수사 허용)
        (?:\s+{_KO_NUM_CHARS}*[십백천만억조]{_KO_NUM_CHARS}*)*  # 공백 구분 추가 단위 구간 0회 이상(*)
    )
    \s*원{_WON_TAIL_GUARD}                                # '원' + 뒤쪽 일반명사 금지 부정 전방탐색
    """,
    re.VERBOSE,
)


# ---------------------------------------------------------------------------
# 5. URL 패턴
# 의도: http/https 프로토콜 URL 및 www.로 시작하는 URL 추출
# 매칭 범위:
#   - 스킴: http:// 또는 https:// (대소문자 무관) 또는 www.
#   - 호스트: 영문/숫자/하이픈/점으로 구성된 도메인 + 선택적 포트(:8080)
#   - 경로/쿼리/프래그먼트: ASCII URL 허용 문자 + 한글
#     한글은 경로 조각의 시작('/', '=', '_', '-', '&', '#' 바로 뒤)에서만 허용하고, 영숫자 바로 뒤에 붙은
#     한글('/ranking에서')은 조사로 보고 잘라낸다. 한글 조각 끝의 2글자 이상 조사(에서/으로 등)와
#     목적격 조사(을/를)도 제거한다. (예: https://namu.wiki/w/기생충에서 -> .../w/기생충)
#   - 프로토콜·www 없는 도메인(github.com/python/cpython): 알려진 TLD + '/' 경로가 있을 때만 인정
#     (report.pdf, v2.1.0 같은 파일명·버전과 구분하기 위함)
#   - 제외: 이메일 주소(admin@company.co.kr), 공백/꺾쇠/괄호 등 구분 문자
# ---------------------------------------------------------------------------
URL_PATTERN = re.compile(
    r"""
    (?<![A-Za-z0-9@._-])                 # 이메일(@)이나 영숫자 바로 뒤 매칭 방지
    (?P<url>
        (?:
            (?:https?://|www\.)          # http://, https:// 또는 www. 시작
            [A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+  # 도메인 (최소 1개의 점 포함)
            (?::\d{1,5})?                # 선택적 포트 번호
            (?:/[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%가-힣]*)?  # 경로/쿼리/프래그먼트
        |
            # 프로토콜 생략 도메인: 알려진 TLD로 끝나고 '/' 경로가 반드시 이어져야 함
            (?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+
            (?:com|net|org|io|dev|ai|edu|gov|co\.kr|or\.kr|go\.kr|ac\.kr|kr|me|app|wiki|tv)
            (?=/)
            /[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%가-힣]*
        )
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
    for match in EMAIL_IDN_PATTERN.finditer(text):
        if _overlaps(match.span(), results):
            continue
        normalized = match.group(0).lower()
        results.append(
            ExtractedEntity("email", match.group(0), normalized, match.span(), normalized)
        )
    for match in EMAIL_OBFUSCATED_PATTERN.finditer(text):
        if _overlaps(match.span(), results):
            continue
        domain = _OBFUSCATED_DOT_RE.sub(".", match.group("domain"))
        # 난독화 표기도 최종적으로 표준 이메일 형식(TLD 2자 이상)이어야 인정
        if not re.fullmatch(r"(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,10}", domain):
            continue
        normalized = f"{match.group('local')}@{domain}".lower()
        results.append(
            ExtractedEntity("email", match.group(0), normalized, match.span(), normalized)
        )
    return sorted(results, key=lambda e: e.span[0])


def _overlaps(span: tuple[int, int], entities: list[ExtractedEntity]) -> bool:
    """span이 이미 추출된 엔티티 범위와 겹치는지 확인한다 (보조 패턴의 중복 추출 방지)."""
    return any(span[0] < e.span[1] and e.span[0] < span[1] for e in entities)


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

    # 한글 숫자 표기 전화번호: 숫자로 바꾼 뒤 같은 국번 규칙(PHONE_PATTERN)을 통과해야 인정
    for match in PHONE_HANGUL_PATTERN.finditer(text):
        if _overlaps(match.span(), results):
            continue
        digits = "-".join(
            "".join(_KO_DIGIT_MAP[ch] for ch in match.group(g)) for g in ("a", "b", "c")
        )
        converted = PHONE_PATTERN.fullmatch(digits)
        if not converted:
            continue
        results.append(
            ExtractedEntity("phone", match.group(0), digits, match.span(), digits)
        )
    return sorted(results, key=lambda e: e.span[0])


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
        elif groups["dot_y"]:
            year, month, day = int(groups["dot_y"]), int(groups["dot_m"]), int(groups["dot_d"])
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
    """'1억 2천만원', '2천5백만원', '3.5억원' 등 한글 단위 금액을 정수로 변환한다.

    한국어 수사는 대단위(조/억/만) 사이를 소단위(천/백/십)로 채우는 구조이므로,
    소단위 값은 구간(section)에 누적했다가 대단위를 만나면 곱해서 총액에 더한다.
      2천5백만 -> (2*1000 + 5*100) * 10^4 = 25,000,000
      1억 2천만 -> 1 * 10^8 + (2*1000) * 10^4 = 120,000,000
    """
    big_units = {"조": 10**12, "억": 10**8, "만": 10**4}
    small_units = {"천": 10**3, "백": 10**2, "십": 10}
    token_re = re.compile(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*([천백십]?[조억만]|[천백십])")

    total = 0.0
    section = 0.0
    for num_str, unit in token_re.findall(expr):
        num = float(num_str.replace(",", ""))
        small = small_units.get(unit[0], 1)
        section += num * small
        if unit[-1] in big_units:
            total += section * big_units[unit[-1]]
            section = 0.0
    total += section
    return round(total)


def _format_number(num: float) -> tuple[int | float, str]:
    """금액을 센트 단위(소수 둘째 자리)로 반올림해 정수 또는 소수로 반환한다.

    float 곱셈 오차($8.2M -> 8199999.999...)를 반올림으로 정리하고, 문자열은 고정소수점으로 만든다.
    '{:g}'는 유효숫자 6자리만 남기고 큰 값을 지수로 바꾸므로 쓰지 않는다 ($12,345.67 -> 12345.7, $8.2M -> 8.2e+06).
    """
    num = round(float(num), 2)
    if num.is_integer():
        int_val = int(num)
        return int_val, str(int_val)
    text = f"{num:.2f}".rstrip("0").rstrip(".")
    return float(text), text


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
            multiplier = {None: 1, "K": 10**3, "M": 10**6, "B": 10**9}[
                (groups["usd_suffix"] or "").upper() or None
            ]
            value, val_str = _format_number(float(num_str.replace(",", "")) * multiplier)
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

    for match in AMOUNT_HANGUL_PATTERN.finditer(text):
        if _overlaps(match.span(), results):
            continue
        val_int = _parse_hangul_number(match.group("expr"))
        if val_int <= 0:
            continue
        results.append(
            ExtractedEntity(
                entity_type="amount",
                raw=match.group(0),
                normalized=f"KRW:{val_int}",
                span=match.span(),
                value=val_int,
                currency="KRW",
            )
        )
    return sorted(results, key=lambda e: e.span[0])


def _parse_hangul_number(expr: str) -> int:
    """'삼만 오천', '일백만', '천' 같은 순한글 수사를 정수로 바꾼다.

    _parse_korean_unit_amount와 같은 구간 누적 방식이다. 숫자 글자 없이 단위만 오면 1로 본다(천 = 1000).
      삼만 오천 -> 3 * 10^4 + 5 * 10^3 = 35,000
      일백만    -> (1 * 100) * 10^4     = 1,000,000
    """
    big_units = {"조": 10**12, "억": 10**8, "만": 10**4}
    small_units = {"천": 10**3, "백": 10**2, "십": 10}
    total = section = 0
    digit: int | None = None
    for ch in expr.replace(" ", ""):
        if ch in _KO_NUM_DIGITS:
            digit = _KO_NUM_DIGITS[ch]
        elif ch in small_units:
            section += (digit if digit is not None else 1) * small_units[ch]
            digit = None
        elif ch in big_units:
            section += digit or 0
            total += (section or 1) * big_units[ch]
            section, digit = 0, None
    return total + section + (digit or 0)


_URL_JOSA_SUFFIX_RE = re.compile(r"(?<=[가-힣])(?:에서|에게|으로|부터|까지|에는|에선|을|를)$")
_URL_KO_SEGMENT_START = set("/=_-&#")


def _trim_url(raw_url: str) -> str:
    """URL 원문에서 끝 문장부호·닫는 괄호·한국어 조사를 잘라 실제 URL 범위를 구한다."""
    # 1) 영숫자 바로 뒤에 붙은 한글은 조사로 보고 그 앞에서 자름 ('/ranking에서' -> '/ranking')
    for idx, ch in enumerate(raw_url):
        if "가" <= ch <= "힣":
            prev = raw_url[idx - 1]
            if prev not in _URL_KO_SEGMENT_START and not ("가" <= prev <= "힣"):
                raw_url = raw_url[:idx]
                break

    cleaned = raw_url
    while True:
        before = cleaned
        cleaned = cleaned.rstrip(".,;:!?'\">]}")
        # 여는 괄호보다 닫는 괄호가 많으면 뒤쪽 닫는 괄호 제거 (예: (https://example.com))
        while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
            cleaned = cleaned[:-1]
        # 2) 한글 조각 끝의 조사 제거 ('/w/기생충에서' -> '/w/기생충')
        cleaned = _URL_JOSA_SUFFIX_RE.sub("", cleaned)
        if cleaned == before:
            return cleaned


def _normalize_url(raw_url: str) -> str:
    """URL 범위를 정리하고 스킴·호스트를 소문자로 통일한다. 스킴이 없으면 https://를 붙인다."""
    cleaned = _trim_url(raw_url)

    if not re.match(r"(?i)https?://", cleaned):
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
        # 끝 문장부호·조사 제거 시 span도 실제 추출 범위에 맞게 조정
        stripped = _trim_url(raw_matched)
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
