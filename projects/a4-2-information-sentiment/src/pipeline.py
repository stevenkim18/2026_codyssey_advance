"""정보 추출 + 감성 분석 통합 파이프라인 모듈."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.extractor import ExtractedEntity, extract_all, format_extraction_result
from src.privacy import PiiEntity, mask_text
from src.sentiment import (
    RuleBasedSentimentAnalyzer,
    SentimentResult,
    detect_language,
    format_sentiment_trace,
)


@dataclass
class PipelineResult:
    """통합 파이프라인 실행 결과."""

    text: str
    language: str
    entities: dict[str, list[ExtractedEntity]]
    sentiment: SentimentResult
    masked_text: str | None = None
    pii: list[PiiEntity] | None = None
    aspects: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON 직렬화 가능한 딕셔너리로 변환한다."""
        return {
            "text": self.text,
            "language": self.language,
            "entities": {
                k: [asdict(e) for e in v] for k, v in self.entities.items()
            },
            "sentiment": {
                "language": self.sentiment.language,
                "tokens": self.sentiment.tokens,
                "score": self.sentiment.score,
                "label": self.sentiment.label,
                "binary_label": self.sentiment.binary_label,
                "matches": [asdict(m) for m in self.sentiment.matches],
                "decision_note": self.sentiment.decision_note,
            },
            "masked_text": self.masked_text,
            "pii": [asdict(e) for e in self.pii] if self.pii is not None else None,
            "aspects": {k: asdict(v) for k, v in self.aspects.items()} if self.aspects is not None else None,
        }


class InformationSentimentPipeline:
    """입력 텍스트에서 핵심 정보 추출과 감성 분석을 순차 수행하는 통합 파이프라인."""

    def __init__(self, include_domain_lexicon: bool = True) -> None:
        self.include_domain_lexicon = include_domain_lexicon
        self._analyzers: dict[str, RuleBasedSentimentAnalyzer] = {}
        self._aspect_analyzer: Any = None

    def _get_analyzer(self, lang: str) -> RuleBasedSentimentAnalyzer:
        if lang not in self._analyzers:
            self._analyzers[lang] = RuleBasedSentimentAnalyzer(
                lang=lang,
                include_domain_lexicon=self.include_domain_lexicon,
            )
        return self._analyzers[lang]

    def run(
        self,
        text: str,
        *,
        lang: str = "auto",
        use_rules: bool = True,
        mask: bool = False,
        aspect: bool = False,
    ) -> PipelineResult:
        """텍스트를 분석해 정보 추출 결과와 감성 분석 결과를 반환한다.

        mask=True면 개인정보 마스킹 결과를, aspect=True면(한국어) 속성별 감성을 함께 반환한다.
        """
        resolved_lang = detect_language(text) if lang == "auto" else lang
        entities = extract_all(text)
        analyzer = self._get_analyzer(resolved_lang)
        sentiment = analyzer.analyze(
            text,
            use_negation=use_rules,
            use_intensifier=use_rules,
            use_double_negation=use_rules,
            use_document_rules=use_rules,
        )
        masked_text, pii = mask_text(text) if mask else (None, None)
        aspects = None
        if aspect and resolved_lang == "ko":
            from src.aspect import AspectSentimentAnalyzer

            if self._aspect_analyzer is None:
                self._aspect_analyzer = AspectSentimentAnalyzer(self._get_analyzer("ko"))
            aspects = self._aspect_analyzer.analyze(text)
        return PipelineResult(
            text=text,
            language=resolved_lang,
            entities=entities,
            sentiment=sentiment,
            masked_text=masked_text,
            pii=pii,
            aspects=aspects,
        )


def format_pipeline_result(result: PipelineResult) -> str:
    """통합 파이프라인 결과를 보기 좋게 포맷한다."""
    sections = [
        "=== 입력 텍스트 ===",
        result.text,
        "",
        "=== 정보 추출 결과 ===",
        format_extraction_result(result.entities),
        "",
        "=== 감성 분석 과정 ===",
        format_sentiment_trace(result.sentiment),
    ]
    if result.masked_text is not None:
        found = ", ".join(f"{e.pii_type}:{e.masked}" for e in result.pii or []) or "없음"
        sections += ["", "=== 개인정보 마스킹 ===", result.masked_text, f"탐지: {found}"]
    if result.aspects is not None:
        from src.aspect import format_aspect_result

        sections += ["", "=== 속성(Aspect)별 감성 ===", format_aspect_result(result.aspects)]
    return "\n".join(sections)
