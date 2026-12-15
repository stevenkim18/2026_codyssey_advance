"""규칙 기반 Aspect(속성) 감성 분석 모듈 (보너스 과제 3, 한국어).

예: "음식은 맛있는데 가격이 비싸요" -> 음식(긍정), 가격(부정)

처리 순서:
1. RuleBasedSentimentAnalyzer.tokenize로 토큰화한다. 연결어미('는데', '지만')도 절 경계 토큰으로 나온다.
2. 절 경계에서 문장을 절로 나눈다.
3. 절마다 속성어(ASPECT_TERMS)와 암시 속성어(IMPLICIT_ASPECT_CUES: '비싸다' -> 가격)를 찾는다.
   Okt가 쪼갠 복합명사('영' + '상미')는 인접 토큰을 이어 붙여 다시 확인한다.
4. 절의 감성 점수 = 일반 감성 점수(_score_korean, 부정어·강조어 규칙 포함)
                   + 그 절에 있는 속성에서만 의미가 정해지는 단어 점수(ASPECT_POLARITY: 가격+'비싸다' = -1)
5. 속성이 있는 절의 점수는 그 속성에 준다. 속성이 없는 절의 감성은 바로 앞 절에 속성만 있고 감성이 없었으면
   그 속성에 주고('연기는, 정말 좋았다'), 아니면 '전체'에 준다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.sentiment import (
    KO_CLAUSE_BREAKS,
    KO_POST_NEGATORS,
    KO_PRE_NEGATORS,
    RuleBasedSentimentAnalyzer,
    _is_clause_break,
)

# 속성어 -> 속성 이름 (Okt 원형 기준)
ASPECT_TERMS: dict[str, str] = {
    # 영화
    **dict.fromkeys(["연기", "연기력", "배우", "열연", "발연기", "명연기", "캐스팅", "주연", "조연", "배우들"], "연기"),
    **dict.fromkeys(["스토리", "줄거리", "내용", "전개", "결말", "개연", "개연성", "각본", "시나리오", "반전", "플롯", "소재"], "스토리"),
    **dict.fromkeys(["연출", "감독", "편집", "구성"], "연출"),
    **dict.fromkeys(["영상", "영상미", "화면", "CG", "cg", "액션", "촬영", "미장센", "색감", "장면"], "영상"),
    **dict.fromkeys(["음악", "OST", "ost", "노래", "사운드", "배경음악"], "음악"),
    # 음식점 / 쇼핑
    **dict.fromkeys(["음식", "맛", "요리", "메뉴"], "음식"),
    **dict.fromkeys(["가격", "값", "가성비", "비용", "요금"], "가격"),
    **dict.fromkeys(["서비스", "직원", "직원들", "응대", "사장", "사장님", "알바생"], "서비스"),
    **dict.fromkeys(["배송", "택배", "포장"], "배송"),
    **dict.fromkeys(["분위기", "인테리어"], "분위기"),
    **dict.fromkeys(["양"], "양"),
}

# 속성어가 없어도 속성을 드러내는 단어 ('비싸기만 하고' -> 가격, '맛없다' -> 음식)
IMPLICIT_ASPECT_CUES: dict[str, str] = {
    **dict.fromkeys(["비싸다", "싸다", "저렴하다"], "가격"),
    **dict.fromkeys(["맛있다", "맛없다", "맛나다"], "음식"),
    **dict.fromkeys(["친절하다", "불친절하다"], "서비스"),
}

# 특정 속성과 함께일 때만 극성이 정해지는 단어 (일반 감성사전으로는 판단 불가)
#   '비싸다'는 가격에서는 부정, '빠르다'는 배송에서는 긍정이지만 '전개가 빠르다'는 스토리에서도 긍정,
#   '많다'는 양에서는 긍정이지만 '광고가 많다'에서는 부정이다.
ASPECT_POLARITY: dict[str, dict[str, float]] = {
    "가격": {"비싸다": -1.0, "싸다": 1.0, "저렴하다": 1.0, "착하다": 1.0},
    "배송": {"빠르다": 1.0, "느리다": -1.0, "늦다": -1.0, "꼼꼼하다": 1.0},
    "양": {"많다": 1.0, "적다": -1.0, "푸짐하다": 1.0},
    "음식": {"늦다": -1.0, "깔끔하다": 1.0, "맛있다": 2.0, "맛없다": -2.0},
    "스토리": {"빠르다": 1.0, "없다": -1.0, "놀랍다": 1.0},
    "분위기": {"아늑하다": 1.0},
    "서비스": {"친절하다": 1.0, "불친절하다": -2.0},
}

ASPECT_NAMES = sorted(set(ASPECT_TERMS.values()) | {"전체"})


@dataclass
class AspectResult:
    """속성 하나의 감성 판정 결과."""

    aspect: str
    score: float
    label: str
    evidence: list[str] = field(default_factory=list)


def _label(score: float) -> str:
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


class AspectSentimentAnalyzer:
    """절 단위 규칙으로 속성별 감성을 판정한다."""

    def __init__(self, analyzer: RuleBasedSentimentAnalyzer | None = None) -> None:
        self.analyzer = analyzer or RuleBasedSentimentAnalyzer(lang="ko")
        if self.analyzer.lang != "ko":
            raise ValueError("Aspect 감성 분석은 한국어만 지원한다.")

    def _split_clauses(self, tokens: list[str]) -> list[list[str]]:
        clauses, cur = [], []
        for tok in tokens:
            if _is_clause_break(tok, KO_CLAUSE_BREAKS):
                if cur:
                    clauses.append(cur)
                cur = []
            else:
                cur.append(tok)
        if cur:
            clauses.append(cur)
        return clauses

    def _clause_score(self, clause: list[str], aspects: list[str]) -> tuple[float, list[str]]:
        """절의 일반 감성 점수 + 속성 한정 극성 단어 점수를 계산한다."""
        matches = self.analyzer._score_korean(
            clause, use_negation=True, use_intensifier=True, use_double_negation=True
        )
        # 속성 한정 사전이 다시 계산할 단어와, 속성어 자체가 중립적으로 쓰인 경우는 일반 점수에서 뺀다
        aspect_words = {w for a in aspects for w in ASPECT_POLARITY.get(a, {})}
        score = 0.0
        evidence = []
        for m in matches:
            if m.word in aspect_words:
                continue
            score += m.final_score
            evidence.append(f"{m.word}({m.final_score:+.1f})")

        for idx, tok in enumerate(clause):
            for aspect in aspects:
                value = ASPECT_POLARITY.get(aspect, {}).get(tok)
                if not value:
                    continue
                # 같은 절 안의 부정어로 반전 ('안 비싸다', '느리지 않다')
                negated = any(w in KO_PRE_NEGATORS for w in clause[max(0, idx - 2) : idx]) or any(
                    w in KO_POST_NEGATORS for w in clause[idx + 1 : idx + 3]
                )
                if negated:
                    value = -value
                score += value
                evidence.append(f"{aspect}:{tok}({value:+.1f})")
        return score, evidence

    def analyze(self, text: str) -> dict[str, AspectResult]:
        """텍스트의 속성별 감성을 반환한다. 점수가 0인 속성은 'neutral'로 남는다."""
        tokens = self.analyzer.tokenize(text)
        results: dict[str, AspectResult] = {}
        pending: list[str] = []  # 속성어만 있고 감성이 없던 바로 앞 절의 속성

        for clause in self._split_clauses(tokens):
            aspects: list[str] = []
            for idx, tok in enumerate(clause):
                # Okt가 쪼갠 복합명사는 인접 토큰을 이어 붙여 확인 ('영' + '상미' -> '영상미', '가성' + '비' -> '가성비')
                joined = tok + clause[idx + 1] if idx + 1 < len(clause) else ""
                name = (
                    ASPECT_TERMS.get(tok)
                    or IMPLICIT_ASPECT_CUES.get(tok)
                    or ASPECT_TERMS.get(joined)
                )
                if name and name not in aspects:
                    aspects.append(name)
            score, evidence = self._clause_score(clause, aspects)

            if aspects:
                targets = aspects
                pending = aspects if score == 0 else []
            elif score != 0:
                targets = pending or ["전체"]
                pending = []
            else:
                continue

            for name in targets:
                res = results.setdefault(name, AspectResult(name, 0.0, "neutral"))
                res.score = round(res.score + score, 4)
                res.label = _label(res.score)
                res.evidence.append(f"[{' '.join(clause)}] " + ", ".join(evidence))
        return results


def format_aspect_result(results: dict[str, AspectResult]) -> str:
    """속성별 결과를 사람이 읽기 쉬운 문자열로 만든다."""
    if not results:
        return "- 속성 감성 없음"
    label_ko = {"positive": "긍정", "negative": "부정", "neutral": "중립"}
    return "\n".join(
        f"- {r.aspect}: {label_ko[r.label]} ({r.score:+.2f})  근거: {' / '.join(r.evidence)}"
        for r in results.values()
    )


def evaluate_aspect(sentences: list[dict] | None = None) -> dict:
    """속성 검출 Precision/Recall과 극성 정확도를 계산한다 (중립 판정 속성은 검출하지 않은 것으로 본다)."""
    import json
    from pathlib import Path

    if sentences is None:
        path = Path(__file__).resolve().parent.parent / "data" / "aspect_test_sentences.json"
        sentences = json.loads(path.read_text(encoding="utf-8"))["sentences"]

    analyzer = AspectSentimentAnalyzer()
    tp = fp = fn = polarity_correct = exact = 0
    failures = []
    for item in sentences:
        pred = {a: r.label for a, r in analyzer.analyze(item["text"]).items() if r.label != "neutral"}
        gold = item["expected"]
        common = set(pred) & set(gold)
        tp += len(common)
        fp += len(set(pred) - set(gold))
        fn += len(set(gold) - set(pred))
        polarity_correct += sum(pred[a] == gold[a] for a in common)
        if pred == gold:
            exact += 1
        else:
            failures.append({"id": item["id"], "text": item["text"], "expected": gold, "predicted": pred})

    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        "total_sentences": len(sentences),
        "aspect_detection": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        },
        "polarity_accuracy_on_detected": round(polarity_correct / tp, 4) if tp else 0.0,
        "sentence_exact_match": round(exact / len(sentences), 4),
        "failures": failures,
    }
