"""감성 사전 기반 한·영 감성 분석 모듈.

지원 기능:
- 한국어: KoNLPy Okt(stem=True) + KNU 감성사전 + 영화 리뷰 도메인 특화 단어 40개
- 영어: NLTK RegexpTokenizer + VADER 감성사전 + 영화 리뷰 도메인 특화 단어 40개
- 규칙 엔진:
  1. 감성 사전 점수 합산 (baseline)
  2. 부정어 탐지 및 극성 반전 (선행/후행 부정어, 절 경계 고려)
  3. 강조어/약화어 가중치 적용
  4. 이중부정 단일 패턴 처리 (부정어 2중 출현 상쇄 및 부정어+부정어휘 완화 반전)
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
    # 약화어
    "조금": 0.6,
    "약간": 0.6,
    "살짝": 0.6,
    "좀": 0.7,
    "다소": 0.7,
    "그냥": 0.7,
}

KO_CLAUSE_BREAKS: set[str] = {",", ".", "!", "?", ";", "는데", "지만", "으나", "그러나", "하지만"}

# 한국어 감성사전 탐색 시 부정어·강조어 자체가 독립 감성어로 중복 계산되지 않도록 제외
KO_RULE_TOKENS: set[str] = KO_PRE_NEGATORS | KO_POST_NEGATORS | set(KO_INTENSIFIERS.keys())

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


def _is_clause_break(token: str, breaks: set[str]) -> bool:
    """절 경계 토큰 또는 연속 구두점('..', '...', '!!', '??') 여부를 판별한다."""
    return token in breaks or (bool(token) and all(ch in ".!?,;" for ch in token))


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
    ) -> None:
        if lang not in {"ko", "en"}:
            raise ValueError(f"Unsupported language: {lang!r}. Expected 'ko' or 'en'.")
        self.lang = lang
        self.include_domain_lexicon = include_domain_lexicon
        self.neutral_threshold = neutral_threshold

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
            tokens: list[str] = []
            for word, tag in pos_tokens:
                # 조사(Josa)는 감성 판단 노이즈가 크므로 제외하되, 쉼표/구두점은 절 경계로 보존
                if tag == "Josa":
                    continue
                if tag == "Punctuation" and not _is_clause_break(word, KO_CLAUSE_BREAKS):
                    continue
                tokens.append(word)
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
    ) -> SentimentResult:
        """문장의 감성 점수를 계산하고 단계별 적용 내역을 반환한다."""
        tokens = self.tokenize(text)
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

        total_score = round(sum(m.final_score for m in matches), 4)
        if total_score > self.neutral_threshold:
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
        matches: list[TokenMatch] = []
        n = len(tokens)
        skip_indices: set[int] = set()

        for i, tok in enumerate(tokens):
            if i in skip_indices or _is_clause_break(tok, KO_CLAUSE_BREAKS):
                continue

            # 복합 도메인어(예: '인생' + '영화' -> '인생영화', '시간' + '낭비' -> '시간낭비') 우선 매칭
            matched_word: str | None = None
            end_idx = i
            if i + 1 < n and not _is_clause_break(tokens[i + 1], KO_CLAUSE_BREAKS):
                bigram = tok + tokens[i + 1]
                if bigram in self.lexicon and self.lexicon[bigram] != 0.0:
                    matched_word = bigram
                    end_idx = i + 1
                    skip_indices.add(i + 1)

            if matched_word is None:
                # 규칙어(부정어/강조어)가 감성사전에 중복 등록된 경우 독립 점수 계산 제외
                if use_negation and tok in (KO_PRE_NEGATORS | KO_POST_NEGATORS):
                    continue
                if use_intensifier and tok in KO_INTENSIFIERS:
                    continue
                if tok not in self.lexicon or self.lexicon[tok] == 0.0:
                    continue
                matched_word = tok

            base_score = self.lexicon[matched_word]

            negators: list[str] = []
            intensifiers: list[tuple[str, float]] = []

            # 1) 선행 윈도우 탐색 (최대 2토큰 앞, 절 경계에서 중단)
            for j in range(i - 1, max(-1, i - 3), -1):
                prev_tok = tokens[j]
                if _is_clause_break(prev_tok, KO_CLAUSE_BREAKS):
                    break
                if use_negation and prev_tok in KO_PRE_NEGATORS:
                    negators.append(prev_tok)
                if use_intensifier and prev_tok in KO_INTENSIFIERS:
                    intensifiers.append((prev_tok, KO_INTENSIFIERS[prev_tok]))

            # 2) 후행 윈도우 탐색 (최대 2토큰 뒤, 절 경계에서 중단 — 예: 맛있 + 지 + 않다)
            if use_negation:
                for j in range(end_idx + 1, min(n, end_idx + 3)):
                    next_tok = tokens[j]
                    if _is_clause_break(next_tok, KO_CLAUSE_BREAKS):
                        break
                    if next_tok in KO_POST_NEGATORS:
                        negators.append(next_tok)

            score, is_double_neg = self._apply_modifiers(
                base_score,
                negators,
                intensifiers,
                use_double_negation=use_double_negation,
            )
            matches.append(
                TokenMatch(
                    word=matched_word,
                    index=i,
                    base_score=base_score,
                    negators=negators,
                    intensifiers=intensifiers,
                    double_negation=is_double_neg,
                    final_score=round(score, 4),
                )
            )

        return matches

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

    calc_parts = [f"{m.word}:{m.final_score:+.2f}" for m in result.matches]
    lines.append(f"계산 합계: {' + '.join(calc_parts)} = {result.score:+.2f}")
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
