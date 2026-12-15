"""감성 사전 기반 한·영 감성 분석 모듈.

지원 기능:
- 한국어: KoNLPy Okt(stem=True) + KNU 감성사전 + 영화 리뷰 도메인 특화 단어 81개 (신규 63 + 재정의 18)
- 영어: NLTK RegexpTokenizer + VADER 감성사전 + 영화 리뷰 도메인 특화 단어 40개
- 규칙 엔진:
  1. 감성 사전 점수 합산 (baseline)
  2. 부정어 탐지 및 극성 반전 (선행/후행 부정어, 절 경계 고려)
  3. 강조어/약화어 가중치 적용
  4. 이중부정 단일 패턴 처리 (부정어 2중 출현 상쇄 및 부정어+부정어휘 완화 반전)
  5. 한국어 2차 규칙 (KoreanRuleOptions): 최근접 부정어 연결, 부정 일치(NPI), 단독 부정어, 말줄임표 건너뛰기,
     강조 관용구, 동음이의 한 글자 표제어 제외, 대조 후행절 가중치, 평점 표현
  6. 영어 장문 문서 단위 규칙 (EnglishDocumentOptions): 결론부 가중치, 100토큰당 판정 기준점
- 분석 과정 추적(trace) 출력 및 규칙 적용 전/후(ablation) 비교 지원
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from konlpy.tag import Okt
from nltk.tokenize import RegexpTokenizer

from src.data import ensure_nltk_resources, load_knu_lexicon, load_vader_lexicon

# ---------------------------------------------------------------------------
# 한국어 규칙 사전 (부정어 / 강조어 / 약화어 / 절 경계)
# ---------------------------------------------------------------------------
KO_PRE_NEGATORS: set[str] = {
    "안",
    "못",
    "전혀",
    "결코",
    "별로",
    "그다지",
    "그닥",
    "아니",
    "절대",
}

KO_POST_NEGATORS: set[str] = {
    "않다",
    "없다",
    "아니다",
    "못하다",
    "말다",
}

KO_INTENSIFIERS: dict[str, float] = {
    "매우": 1.5,
    "정말": 1.5,
    "너무": 1.5,
    "진짜": 1.5,
    "아주": 1.4,
    "완전": 1.6,
    "엄청": 1.5,
    "굉장히": 1.5,
    "대단히": 1.5,
    "무척": 1.4,
    "가장": 1.4,
    "참": 1.3,
    "되게": 1.4,
    "겁나": 1.5,
    "진짜로": 1.5,
    "제일": 1.4,
    "무지": 1.5,
    "훨씬": 1.4,
    "지독히": 1.5,
    "정말로": 1.5,
    # 통신체 강조어: Okt는 '넘 재밌다'의 '넘'(너무)을 '넘다'로 복원한다.
    # 강조어는 바로 뒤 2토큰 안의 감성어에만 작용하므로 동사 '넘다'와의 충돌은 제한적이다.
    "넘다": 1.5,
    "개": 1.5,
    "핵": 1.5,
    "존나": 1.5,
    # 약화어
    "조금": 0.6,
    "약간": 0.6,
    "살짝": 0.6,
    "좀": 0.7,
    "다소": 0.7,
    "그냥": 0.7,
}

KO_CLAUSE_BREAKS: set[str] = {",", ".", "!", "?", ";", "는데", "인데", "지만", "으나", "그러나", "하지만", "그런데"}

# 한국어 감성사전 탐색 시 부정어·강조어 자체가 독립 감성어로 중복 계산되지 않도록 제외
KO_RULE_TOKENS: set[str] = KO_PRE_NEGATORS | KO_POST_NEGATORS | set(KO_INTENSIFIERS.keys())

# --- 2차 규칙(KoreanRuleOptions)에서 쓰는 사전 ---
# 부정극어(NPI): '별로', '전혀'는 혼자 쓰이면 부정을 뜻하지만('별로다'), 뒤에 부정 서술어가 오면
# ('별로 좋지 않다') 새 부정을 더하는 것이 아니라 같은 부정을 강조할 뿐이다(부정 일치, negative concord).
KO_NPI_NEGATORS: set[str] = {"전혀", "결코", "별로", "그다지", "그닥", "절대"}
# 진짜 선행 부정어: 후행 부정어와 함께 쓰이면 이중부정이 된다 ('안 좋지 않다').
KO_TRUE_PRE_NEGATORS: set[str] = KO_PRE_NEGATORS - KO_NPI_NEGATORS
# '없다' 앞에 오면 부정이 아니라 강조가 되는 관용구 ('유치하기 짝이 없다' = 매우 유치하다)
KO_EMPHATIC_NEG_IDIOMS: set[str] = {"짝", "그지"}
KO_EMPHATIC_IDIOM_WEIGHT = 1.5
# 수식할 감성어 없이 혼자 쓰인 부정어의 점수 ('잘 만든 작품은 아닙니다', '별로임', '볼 게 없다')
KO_STANDALONE_NEG_SCORES: dict[str, float] = {
    "없다": -1.0,
    "아니다": -1.0,
    "별로": -1.0,
    "그닥": -1.0,
    "못하다": -1.0,
}
# 후행 부정어 탐색 때 건너뛸 수 있는 말줄임 토큰 ('재미가... 없다')
_KO_ELLIPSIS_RE = re.compile(r"^(?:\.{2,}|…+|~+)$")
# 대조 연결 표지: 이 뒤의 절이 화자의 결론인 경우가 많다 ('소재는 좋았지만 재미가 없다')
KO_CONTRAST_MARKERS: set[str] = {"지만", "으나", "그러나", "하지만"}
# 평점 표현: Okt는 '1점도 아깝다'를 ['1', '점도', '아깝다']로 나눈다. 10점 척도의 숫자를 감성 점수로 바꾼다.
# '10점 만점에 7점'의 앞 숫자처럼 바로 뒤에 '만점'이 오는 숫자는 척도이므로 건너뛴다.
def _rating_score(value: int) -> float:
    """10점 척도 평점을 -2 ~ +2 감성 점수로 바꾼다 (5~6점은 0)."""
    if value <= 2:
        return -2.0
    if value <= 4:
        return -1.0
    if value <= 6:
        return 0.0
    if value <= 8:
        return 1.0
    return 2.0


# 한 글자 KNU 표제어 중 동음이의어로 오매칭되는 단어. 예: '해'(해로움 -2)는 동사 '해', '화'(분노 -2)는
# 회차 '10화'와, '정'(+1)은 '정 없다', '죄'(-2)는 '죄송'의 일부와 겹친다. 탐색용 데이터에서 사전 극성과
# 실제 리뷰 극성이 어긋나거나 중립에 가까운 단어만 골랐다 ('잘', '멋', '욕', '병'처럼 극성이 맞는 단어는 유지).
KO_SINGLE_CHAR_HOMONYMS: set[str] = {"해", "화", "죄", "짐", "정", "운", "벌", "덕", "빚", "쉰", "깝", "썸", "벗"}


@dataclass(frozen=True)
class KoreanRuleOptions:
    """한국어 2차 규칙 개선 항목. 각 항목을 끄고 켜며 효과를 따로 측정할 수 있다.

    - nearest_only: 부정어 하나는 가장 가까운 감성어 하나만 반전 (1차: 창 안의 감성어 전부 반전)
    - npi_concord: '별로/전혀 ... 않다'는 부정 1회로 계산 (1차: 이중부정으로 상쇄)
    - standalone_negator: 수식 대상이 없는 '없다/아니다/별로/못하다'에 부정 점수 부여 (1차: 점수에서 빠짐)
    - ellipsis_bridge: 후행 부정어는 말줄임표('...', '~~')를 건너 감성어를 찾음 (1차: 말줄임표에서 중단)
    - emphatic_idiom: '짝이 없다', '그지없다'는 부정이 아니라 강조(x1.5)로 처리
    - homonym_filter: 동음이의어로 오매칭되는 한 글자 표제어(해, 화, 정 ...) 매칭 제외
    - contrast_weight: '지만/으나/하지만' 뒤 절의 점수 가중치 (1.0이면 끔)
    - rating_expression: '1점도 아깝다', '10점 만점에 9점' 같은 평점 표현을 감성 점수로 변환
    """

    nearest_only: bool = True
    npi_concord: bool = True
    standalone_negator: bool = True
    ellipsis_bridge: bool = True
    emphatic_idiom: bool = True
    homonym_filter: bool = True
    contrast_weight: float = 1.5
    rating_expression: bool = True

    @classmethod
    def legacy(cls) -> KoreanRuleOptions:
        """1차 규칙(개선 전)과 같은 동작."""
        return cls(False, False, False, False, False, False, 1.0, False)

# ---------------------------------------------------------------------------
# 영어 규칙 사전 (부정어 / 강조어 / 약화어 / 절 경계)
# ---------------------------------------------------------------------------
EN_PRE_NEGATORS: set[str] = {
    "not",
    "no",
    "never",
    "none",
    "nobody",
    "nothing",
    "neither",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
    "cannot",
    "can't",
    "won't",
    "wouldn't",
    "don't",
    "doesn't",
    "didn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "haven't",
    "hasn't",
    "hadn't",
    "shouldn't",
    "couldn't",
    "without",
}

EN_INTENSIFIERS: dict[str, float] = {
    "very": 1.5,
    "really": 1.5,
    "extremely": 1.7,
    "incredibly": 1.6,
    "absolutely": 1.6,
    "completely": 1.5,
    "totally": 1.5,
    "utterly": 1.6,
    "truly": 1.5,
    "deeply": 1.4,
    "highly": 1.4,
    "super": 1.5,
    "so": 1.4,
    "too": 1.3,
    "quite": 1.2,
    "remarkably": 1.5,
    "exceptionally": 1.6,
    "most": 1.3,
    "especially": 1.4,
    # 약화어
    "slightly": 0.6,
    "somewhat": 0.7,
    "mildly": 0.6,
    "fairly": 0.8,
    "rather": 0.8,
    "almost": 0.7,
    "little": 0.7,
}

EN_CLAUSE_BREAKS: set[str] = {",", ".", "!", "?", ";", "but", "however", "although", "though", "yet"}

EN_RULE_TOKENS: set[str] = EN_PRE_NEGATORS | set(EN_INTENSIFIERS.keys())


@dataclass(frozen=True)
class EnglishDocumentOptions:
    """영어 장문 리뷰(토큰 min_tokens개 이상)에만 쓰는 문서 단위 규칙.

    - tail_fraction / tail_weight: 문서 끝부분(결론부) 감성어 점수 가중치.
      영화 리뷰는 앞부분이 줄거리 요약이고 평가는 끝에 오는 경우가 많다.
    - density_threshold: 판정 기준점(100토큰당 점수). VADER 표제어는 부정어가 더 많지만, 실제 글에서는
      긍정어가 더 자주 쓰여(Pollyanna 효과, movie_reviews 본문 출현 1.45배) 줄거리 서술이나 혹평 리뷰도
      점수가 양수로 쏠리므로, 0 대신 이 값보다 클 때만 긍정으로 판정한다.
    값은 평가 샘플과 겹치지 않는 movie_reviews 1,500건에서 격자 탐색으로 정했다.
    """

    min_tokens: int = 100
    tail_fraction: float = 0.2
    tail_weight: float = 2.0
    density_threshold: float = 3.5

# 한국어 문자 판별 정규식 (언어 자동 감지용)
_HANGUL_RE = re.compile(r"[가-힣]")


@dataclass
class TokenMatch:
    """개별 감성 단어 탐지 및 규칙 적용 내역."""

    word: str
    index: int
    base_score: float
    negators: list[str] = field(default_factory=list)
    intensifiers: list[tuple[str, float]] = field(default_factory=list)
    double_negation: bool = False
    final_score: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class SentimentResult:
    """감성 분석 최종 결과 및 단계별 추적 정보."""

    text: str
    language: str
    tokens: list[str]
    matches: list[TokenMatch]
    score: float
    label: str  # "positive" | "negative" | "neutral"
    binary_label: int  # 1 (positive) | 0 (negative)
    use_negation: bool
    use_intensifier: bool
    use_double_negation: bool
    decision_note: str = ""


def _is_clause_break(token: str, breaks: set[str]) -> bool:
    """절 경계 토큰 또는 연속 구두점('..', '...', '!!', '??') 여부를 판별한다."""
    return token in breaks or (bool(token) and all(ch in ".!?,;" for ch in token))


# 대조·나열 연결어미 (표면형 끝부분 기준). '예쁜데'·'큰데'처럼 받침 ㄴ + '데'는 아래 함수에서 별도 판별
_KO_CONNECTIVE_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("지만", "지만"),
    ("는데", "는데"),
    ("은데", "는데"),
    ("던데", "는데"),
    ("인데", "는데"),
    ("으나", "으나"),
)


def _has_final_nieun(syllable: str) -> bool:
    """한글 음절의 받침이 'ㄴ'인지 판별한다 (예: '쁜', '큰')."""
    code = ord(syllable) - 0xAC00
    return 0 <= code < 11172 and code % 28 == 4


def _korean_connective_boundary(surface: str, tag: str) -> str | None:
    """용언/조사 표면형이 대조 연결어미로 끝나면 삽입할 절 경계 토큰을 반환한다.

    예: '좋은데'(Adjective) -> '는데', '재미있지만' -> '지만', '배우인데'의 '인데'(Josa) -> '는데'
    """
    if tag not in {"Verb", "Adjective", "Josa"}:
        return None
    for suffix, marker in _KO_CONNECTIVE_SUFFIXES:
        if surface.endswith(suffix) and (tag != "Josa" or len(surface) <= len(suffix) + 1):
            return marker
    if tag != "Josa" and len(surface) >= 2 and surface.endswith("데") and _has_final_nieun(surface[-2]):
        return "는데"
    return None


def detect_language(text: str) -> str:
    """텍스트에 한글이 포함되어 있으면 'ko', 아니면 'en'을 반환한다."""
    return "ko" if _HANGUL_RE.search(text) else "en"


class RuleBasedSentimentAnalyzer:
    """한·영 감성 사전 + 부정어/강조어/이중부정 규칙 기반 감성 분석기."""

    def __init__(
        self,
        lang: str = "ko",
        include_domain_lexicon: bool = True,
        neutral_threshold: float = 0.0,
        ko_options: KoreanRuleOptions | None = None,
        en_doc_options: EnglishDocumentOptions | None = None,
    ) -> None:
        if lang not in {"ko", "en"}:
            raise ValueError(f"Unsupported language: {lang!r}. Expected 'ko' or 'en'.")
        self.lang = lang
        self.include_domain_lexicon = include_domain_lexicon
        self.neutral_threshold = neutral_threshold
        self.ko_options = ko_options if ko_options is not None else KoreanRuleOptions()
        self.en_doc_options = en_doc_options if en_doc_options is not None else EnglishDocumentOptions()

        if lang == "ko":
            self._okt = Okt()
            self.lexicon = load_knu_lexicon(include_domain=include_domain_lexicon)
            self._en_tokenizer = None
        else:
            self._okt = None
            self.lexicon = load_vader_lexicon(include_domain=include_domain_lexicon)
            # 축약형(don't, isn't)과 하이픈 결합 도메인어(must-see, well-acted)를 하나의 토큰으로 유지
            self._en_tokenizer = RegexpTokenizer(r"[A-Za-z]+(?:[-'][A-Za-z]+)*|[!?.,;]")

    def tokenize(self, text: str) -> list[str]:
        """언어에 맞는 토크나이저로 문장을 토큰화한다."""
        if self.lang == "ko":
            assert self._okt is not None
            pos_tokens = self._okt.pos(text, norm=True, stem=True)
            # stem=True는 '좋은데' -> '좋다'처럼 연결어미를 원형에 흡수하므로,
            # 표면형(stem=False)을 함께 받아 연결어미 뒤에 절 경계 토큰을 삽입한다.
            surface_tokens = self._okt.pos(text, norm=True, stem=False)
            aligned = len(surface_tokens) == len(pos_tokens)
            tokens: list[str] = []
            prev_tag = ""
            skip_next_hada = False
            for idx, (word, tag) in enumerate(pos_tokens):
                surface = surface_tokens[idx][0] if aligned else word
                # '-지 못하다' 구문: Okt는 '재미있지 못했다'를 ['재미있다', '못', '하다']로 나눈다.
                # 용언 바로 뒤의 '못'은 후행 부정어 '못하다'로 합치고 이어지는 '하다'는 버린다.
                # (그대로 두면 '못'+'하다' 바이그램이 KNU '못하다'(-2) 감성어로 매칭되어 반전 대신 상쇄가 일어난다)
                if word == "못" and prev_tag in {"Verb", "Adjective"}:
                    tokens.append("못하다")
                    prev_tag, skip_next_hada = "Verb", True
                    continue
                if skip_next_hada and word == "하다":
                    skip_next_hada = False
                    continue
                skip_next_hada = False
                boundary = _korean_connective_boundary(surface, tag)
                # 조사(Josa)는 감성 판단 노이즈가 크므로 제외하되, 쉼표/구두점은 절 경계로 보존
                if tag == "Josa":
                    if boundary:
                        tokens.append(boundary)
                    continue
                if tag == "Punctuation" and not _is_clause_break(word, KO_CLAUSE_BREAKS):
                    continue
                prev_tag = tag
                tokens.append(word)
                if boundary:
                    tokens.append(boundary)
            return tokens

        assert self._en_tokenizer is not None
        return self._en_tokenizer.tokenize(text.lower())

    def analyze(
        self,
        text: str,
        *,
        use_negation: bool = True,
        use_intensifier: bool = True,
        use_double_negation: bool = True,
        use_document_rules: bool = True,
    ) -> SentimentResult:
        """문장의 감성 점수를 계산하고 단계별 적용 내역을 반환한다.

        use_document_rules는 영어 장문(EnglishDocumentOptions.min_tokens 이상)에만 영향을 준다.
        """
        return self.analyze_tokens(
            text,
            self.tokenize(text),
            use_negation=use_negation,
            use_intensifier=use_intensifier,
            use_double_negation=use_double_negation,
            use_document_rules=use_document_rules,
        )

    def analyze_tokens(
        self,
        text: str,
        tokens: list[str],
        *,
        use_negation: bool = True,
        use_intensifier: bool = True,
        use_double_negation: bool = True,
        use_document_rules: bool = True,
    ) -> SentimentResult:
        """이미 토큰화한 결과로 감성 점수를 계산한다 (평가 시 설정별 재토큰화를 피하기 위함)."""
        if self.lang == "ko":
            matches = self._score_korean(
                tokens,
                use_negation=use_negation,
                use_intensifier=use_intensifier,
                use_double_negation=use_double_negation,
            )
        else:
            matches = self._score_english(
                tokens,
                use_negation=use_negation,
                use_intensifier=use_intensifier,
                use_double_negation=use_double_negation,
            )

        doc = self.en_doc_options
        doc_rules = use_document_rules and self.lang == "en" and len(tokens) >= doc.min_tokens
        if doc_rules and doc.tail_weight != 1.0:
            tail_start = len(tokens) * (1 - doc.tail_fraction)
            for m in matches:
                if m.index >= tail_start:
                    m.final_score = round(m.final_score * doc.tail_weight, 4)
                    m.notes.append(f"결론부 x{doc.tail_weight}")

        total_score = round(sum(m.final_score for m in matches), 4)
        decision_note = ""
        if doc_rules and total_score != 0.0:
            density = total_score / len(tokens) * 100
            label = "positive" if density > doc.density_threshold else "negative"
            binary_label = 1 if label == "positive" else 0
            decision_note = (
                f"장문 판정: 100토큰당 {density:+.2f} "
                f"{'>' if label == 'positive' else '<='} 기준점 {doc.density_threshold}"
            )
        elif total_score > self.neutral_threshold:
            label = "positive"
            binary_label = 1
        elif total_score < -self.neutral_threshold:
            label = "negative"
            binary_label = 0
        else:
            label = "neutral"
            # 이진 분류 평가 시 중립(0점)은 기본값 0(부정) 또는 별도 집계 가능
            binary_label = 0

        return SentimentResult(
            text=text,
            language=self.lang,
            tokens=tokens,
            matches=matches,
            score=total_score,
            label=label,
            binary_label=binary_label,
            use_negation=use_negation,
            use_intensifier=use_intensifier,
            use_double_negation=use_double_negation,
            decision_note=decision_note,
        )

    def _score_korean(
        self,
        tokens: list[str],
        *,
        use_negation: bool,
        use_intensifier: bool,
        use_double_negation: bool,
    ) -> list[TokenMatch]:
        """한국어 토큰 시퀀스에 감성사전 및 부정어/강조어/이중부정 규칙을 적용한다."""
        opt = self.ko_options
        n = len(tokens)
        is_break = [_is_clause_break(t, KO_CLAUSE_BREAKS) for t in tokens]

        # 1) 감성어 후보 탐지: (시작 인덱스, 끝 인덱스, 표제어, 사전 점수)
        spans: list[tuple[int, int, str, float]] = []
        skip_indices: set[int] = set()
        for i, tok in enumerate(tokens):
            if i in skip_indices or is_break[i]:
                continue

            # 복합 도메인어(예: '인생' + '영화' -> '인생영화', '시간' + '낭비' -> '시간낭비') 우선 매칭
            if i + 1 < n and not is_break[i + 1]:
                bigram = tok + tokens[i + 1]
                if self.lexicon.get(bigram, 0.0) != 0.0:
                    spans.append((i, i + 1, bigram, self.lexicon[bigram]))
                    skip_indices.add(i + 1)
                    continue

            # 평점 표현: 숫자 + '점…' 토큰 ('1' + '점도'), 뒤에 '만점'이 오면 척도이므로 제외
            if (
                opt.rating_expression
                and tok.isdigit()
                and int(tok) <= 10
                and i + 1 < n
                and tokens[i + 1].startswith("점")
                and not (i + 2 < n and tokens[i + 2].startswith("만점"))
            ):
                rating = _rating_score(int(tok))
                if rating != 0.0:
                    spans.append((i, i + 1, f"{tok}점", rating))
                skip_indices.add(i + 1)
                continue

            # 규칙어(부정어/강조어)가 감성사전에 중복 등록된 경우 독립 점수 계산 제외
            if use_negation and tok in (KO_PRE_NEGATORS | KO_POST_NEGATORS):
                continue
            if use_intensifier and tok in KO_INTENSIFIERS:
                continue
            if self.lexicon.get(tok, 0.0) == 0.0:
                continue
            if opt.homonym_filter and tok in KO_SINGLE_CHAR_HOMONYMS:
                continue
            spans.append((i, i, tok, self.lexicon[tok]))

        negs: list[list[str]] = [[] for _ in spans]
        ints: list[list[tuple[str, float]]] = [[] for _ in spans]
        notes: list[list[str]] = [[] for _ in spans]
        standalone: list[TokenMatch] = []

        # 2) 강조어: 감성어 앞 2토큰 안 (절 경계에서 중단) — 1차/2차 공통
        if use_intensifier:
            for k, (start, _, _, _) in enumerate(spans):
                for j in range(start - 1, max(-1, start - 3), -1):
                    if is_break[j]:
                        break
                    if tokens[j] in KO_INTENSIFIERS:
                        ints[k].append((tokens[j], KO_INTENSIFIERS[tokens[j]]))

        # 3) 부정어 연결
        if use_negation:
            if opt.nearest_only:
                self._attach_negators_nearest(tokens, is_break, spans, negs, ints, notes, standalone)
            else:
                # 1차 규칙: 감성어마다 앞 2토큰의 선행 부정어와 뒤 2토큰의 후행 부정어를 모두 수집
                for k, (start, end, _, _) in enumerate(spans):
                    for j in range(start - 1, max(-1, start - 3), -1):
                        if is_break[j]:
                            break
                        if tokens[j] in KO_PRE_NEGATORS:
                            negs[k].append(tokens[j])
                    for j in range(end + 1, min(n, end + 3)):
                        if is_break[j]:
                            break
                        if tokens[j] in KO_POST_NEGATORS:
                            negs[k].append(tokens[j])

        # 4) 대조 후행절 가중치: 마지막 대조 표지('지만', '하지만' 등) 뒤의 감성어
        last_contrast = max(
            (idx for idx, t in enumerate(tokens) if t in KO_CONTRAST_MARKERS), default=-1
        )

        matches: list[TokenMatch] = []
        for k, (start, end, word, base_score) in enumerate(spans):
            effective = negs[k]
            if opt.npi_concord:
                strong = [w for w in negs[k] if w not in KO_NPI_NEGATORS]
                npis = [w for w in negs[k] if w in KO_NPI_NEGATORS]
                # NPI는 다른 부정어가 없을 때만 부정 1회로 센다 ('별로 좋지 않다' = 부정 1회)
                effective = strong if strong else npis[:1]
                if strong and npis:
                    notes[k].append(f"부정 일치: '{npis[0]}'는 '{strong[-1]}'와 같은 부정 1회")
            if end > start and word.endswith("점") and tokens[start].isdigit():
                # 평점은 사실 진술이므로 부정어로 반전하지 않는다 ('왜 0점 없음?'은 0점을 주고 싶다는 뜻)
                if negs[k]:
                    notes[k].append(f"평점 표현은 부정어('{negs[k][0]}') 반전 제외")
                effective = []
            score, is_double_neg = self._apply_modifiers(
                base_score, effective, ints[k], use_double_negation=use_double_negation
            )
            if use_negation and opt.contrast_weight != 1.0 and 0 <= last_contrast < start:
                score *= opt.contrast_weight
                notes[k].append(f"대조 후행절 x{opt.contrast_weight}")
            matches.append(
                TokenMatch(
                    word=word,
                    index=start,
                    base_score=base_score,
                    negators=negs[k],
                    intensifiers=ints[k],
                    double_negation=is_double_neg,
                    final_score=round(score, 4),
                    notes=notes[k],
                )
            )

        matches.extend(standalone)
        matches.sort(key=lambda m: m.index)
        return matches

    def _attach_negators_nearest(
        self,
        tokens: list[str],
        is_break: list[bool],
        spans: list[tuple[int, int, str, float]],
        negs: list[list[str]],
        ints: list[list[tuple[str, float]]],
        notes: list[list[str]],
        standalone: list[TokenMatch],
    ) -> None:
        """2차 규칙: 부정어 하나를 가장 가까운 감성어 하나에만 연결하고, 못 찾으면 단독 부정어로 처리한다."""
        opt = self.ko_options
        start_of = {sp[0]: k for k, sp in enumerate(spans)}
        end_of = {sp[1]: k for k, sp in enumerate(spans)}
        # 바이그램 감성어('재미'+'없다' -> '재미없다')에 이미 포함된 토큰은 부정어로 다시 쓰지 않는다
        covered = {idx for sp in spans for idx in range(sp[0], sp[1] + 1)}
        n = len(tokens)
        unattached_npi: list[int] = []

        for j, tok in enumerate(tokens):
            target: int | None = None
            if j in covered:
                continue

            if tok in KO_PRE_NEGATORS:
                # 선행 부정어: 뒤 2토큰 안의 가장 가까운 감성어 (절 경계에서 중단)
                for m in range(j + 1, min(n, j + 3)):
                    if is_break[m]:
                        break
                    if m in start_of:
                        target = start_of[m]
                        break
                if target is not None:
                    negs[target].append(tok)
                elif tok in KO_NPI_NEGATORS:
                    unattached_npi.append(j)
                continue

            if tok not in KO_POST_NEGATORS:
                continue

            # '짝이 없다', '그지없다': 부정이 아니라 앞 감성어 강조
            if opt.emphatic_idiom and tok == "없다" and j >= 1 and tokens[j - 1] in KO_EMPHATIC_NEG_IDIOMS:
                for m in range(j - 2, max(-1, j - 4), -1):
                    if is_break[m]:
                        break
                    if m in end_of:
                        k = end_of[m]
                        ints[k].append((f"{tokens[j - 1]} 없다", KO_EMPHATIC_IDIOM_WEIGHT))
                        notes[k].append(f"강조 관용구 '{tokens[j - 1]} 없다'")
                        break
                continue

            # 후행 부정어: 앞 2토큰 안의 가장 가까운 감성어. 말줄임표는 건너뛸 수 있음
            steps, m = 0, j - 1
            while m >= 0 and steps < 2:
                if opt.ellipsis_bridge and _KO_ELLIPSIS_RE.match(tokens[m]):
                    m -= 1
                    continue
                if is_break[m]:
                    break
                if m in end_of:
                    target = end_of[m]
                    break
                steps += 1
                m -= 1
            if target is not None:
                negs[target].append(tok)
                continue

            # 수식할 감성어가 없는 후행 부정어 -> 단독 부정어
            if opt.standalone_negator and tok in KO_STANDALONE_NEG_SCORES:
                self._add_standalone(tokens, is_break, j, standalone)
                # 같은 절의 앞선 NPI('별로 볼 게 없다')는 이 부정과 같은 부정이므로 따로 세지 않음
                unattached_npi = [
                    p for p in unattached_npi if any(is_break[q] for q in range(p + 1, j))
                ]

        if opt.standalone_negator:
            for j in unattached_npi:
                if tokens[j] in KO_STANDALONE_NEG_SCORES:
                    self._add_standalone(tokens, is_break, j, standalone)

    @staticmethod
    def _add_standalone(
        tokens: list[str], is_break: list[bool], j: int, standalone: list[TokenMatch]
    ) -> None:
        """단독 부정어를 부정 감성어로 추가한다. 앞 2토큰 안의 강조어 가중치는 그대로 적용한다."""
        score = KO_STANDALONE_NEG_SCORES[tokens[j]]
        intensifiers: list[tuple[str, float]] = []
        for m in range(j - 1, max(-1, j - 3), -1):
            if is_break[m]:
                break
            if tokens[m] in KO_INTENSIFIERS:
                intensifiers.append((tokens[m], KO_INTENSIFIERS[tokens[m]]))
                score *= KO_INTENSIFIERS[tokens[m]]
        standalone.append(
            TokenMatch(
                word=tokens[j],
                index=j,
                base_score=KO_STANDALONE_NEG_SCORES[tokens[j]],
                intensifiers=intensifiers,
                final_score=round(score, 4),
                notes=["단독 부정어 (수식할 감성어 없음)"],
            )
        )

    def _score_english(
        self,
        tokens: list[str],
        *,
        use_negation: bool,
        use_intensifier: bool,
        use_double_negation: bool,
    ) -> list[TokenMatch]:
        """영어 토큰 시퀀스에 VADER+도메인 사전 및 부정어/강조어/이중부정 규칙을 적용한다."""
        matches: list[TokenMatch] = []

        for i, tok in enumerate(tokens):
            if tok in EN_CLAUSE_BREAKS:
                continue
            if use_negation and tok in EN_PRE_NEGATORS:
                continue
            if use_intensifier and tok in EN_INTENSIFIERS:
                continue
            if tok not in self.lexicon:
                continue

            base_score = self.lexicon[tok]
            if base_score == 0.0:
                continue

            negators: list[str] = []
            intensifiers: list[tuple[str, float]] = []

            # 선행 윈도우 탐색 (최대 3토큰 앞, 절 경계에서 중단)
            for j in range(i - 1, max(-1, i - 4), -1):
                prev_tok = tokens[j]
                if prev_tok in EN_CLAUSE_BREAKS:
                    break
                if use_negation and prev_tok in EN_PRE_NEGATORS:
                    negators.append(prev_tok)
                if use_intensifier and prev_tok in EN_INTENSIFIERS and (i - j) <= 2:
                    intensifiers.append((prev_tok, EN_INTENSIFIERS[prev_tok]))

            score, is_double_neg = self._apply_modifiers(
                base_score,
                negators,
                intensifiers,
                use_double_negation=use_double_negation,
            )
            matches.append(
                TokenMatch(
                    word=tok,
                    index=i,
                    base_score=base_score,
                    negators=negators,
                    intensifiers=intensifiers,
                    double_negation=is_double_neg,
                    final_score=round(score, 4),
                )
            )

        return matches

    @staticmethod
    def _apply_modifiers(
        base_score: float,
        negators: list[str],
        intensifiers: list[tuple[str, float]],
        *,
        use_double_negation: bool,
    ) -> tuple[float, bool]:
        """부정어·강조어·이중부정 가중치를 조합해 최종 단어 점수를 계산한다."""
        score = base_score
        is_double_neg = False

        # 강조어/약화어 가중치 곱셈
        for _, weight in intensifiers:
            score *= weight

        # 부정어 및 이중부정 처리
        neg_count = len(negators)
        if neg_count == 1:
            if use_double_negation and base_score < 0:
                # 부정어 + 부정 감성어 (예: "나쁘지 않다", "not bad") -> 완화된 긍정으로 반전
                score *= -0.7
                is_double_neg = True
            else:
                score *= -1.0
        elif neg_count >= 2:
            if use_double_negation:
                # 이중부정 (예: "안 좋지 않다", "never not good") -> 부정 상쇄 + 약한 감쇠
                sign = 1.0 if neg_count % 2 == 0 else -1.0
                score *= sign * 0.75
                is_double_neg = True
            else:
                score *= -1.0

        return score, is_double_neg


def analyze_with_vader_builtin(text: str) -> dict[str, Any]:
    """참고 비교용: NLTK VADER 내장 SentimentIntensityAnalyzer 점수 반환."""
    ensure_nltk_resources()
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    sia = SentimentIntensityAnalyzer()
    scores = sia.polarity_scores(text)
    compound = float(scores["compound"])
    if compound > 0.05:
        label, binary = "positive", 1
    elif compound < -0.05:
        label, binary = "negative", 0
    else:
        label, binary = "neutral", 0
    return {
        "compound": compound,
        "scores": scores,
        "label": label,
        "binary_label": binary,
    }


def format_sentiment_trace(result: SentimentResult) -> str:
    """감성 분석 단계별 계산 과정을 사람이 읽기 쉬운 형식으로 포맷한다."""
    label_ko = {"positive": "긍정", "negative": "부정", "neutral": "중립"}[result.label]
    lines = [
        f"언어: {result.language.upper()}",
        f"1. 토큰화: {result.tokens}",
    ]
    if not result.matches:
        lines.append("2. 감성 단어 탐지: 없음")
        lines.append(f"최종 점수: {result.score:+.2f} → 판정: {label_ko}")
        return "\n".join(lines)

    detected = ", ".join(f"{m.word}({m.base_score:+.1f})" for m in result.matches)
    lines.append(f"2. 감성 단어 탐지: {detected}")

    neg_notes = [
        f"'{', '.join(m.negators)}' + '{m.word}' → "
        + ("이중부정 완화/상쇄" if m.double_negation else "감성 반전")
        for m in result.matches
        if m.negators
    ]
    lines.append(f"3. 부정어 탐지: {'; '.join(neg_notes) if neg_notes else '없음'}")

    int_notes = [
        f"'{w}' (×{mult}) → '{m.word}'"
        for m in result.matches
        for w, mult in m.intensifiers
    ]
    lines.append(f"4. 강조어/약화어 탐지: {'; '.join(int_notes) if int_notes else '없음'}")

    extra_notes = [f"'{m.word}': {note}" for m in result.matches for note in m.notes]
    if extra_notes:
        lines.append(f"5. 추가 규칙: {'; '.join(extra_notes)}")

    calc_parts = [f"{m.word}:{m.final_score:+.2f}" for m in result.matches]
    lines.append(f"계산 합계: {' + '.join(calc_parts)} = {result.score:+.2f}")
    if result.decision_note:
        lines.append(result.decision_note)
    lines.append(f"최종 판정: {label_ko} ({result.label})")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    ko_analyzer = RuleBasedSentimentAnalyzer(lang="ko")
    en_analyzer = RuleBasedSentimentAnalyzer(lang="en")

    samples = [
        (ko_analyzer, "이 영화는 정말 재미있지 않았어요"),
        (ko_analyzer, "연기력이 정말 훌륭하고 완전 꿀잼 인생영화입니다!"),
        (ko_analyzer, "생각보다 나쁘지 않았어요"),
        (ko_analyzer, "안 좋지 않아서 볼만했다"),
        (en_analyzer, "This movie was really not good at all."),
        (en_analyzer, "An absolutely captivating masterpiece, truly unforgettable!"),
        (en_analyzer, "The plot was not bad, actually fairly entertaining."),
    ]
    for analyzer, sent in samples:
        print("=" * 60)
        print(f"문장: {sent}")
        print(format_sentiment_trace(analyzer.analyze(sent)))
