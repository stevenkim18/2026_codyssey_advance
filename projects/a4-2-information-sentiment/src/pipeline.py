"""정보 추출 + 감성 분석 통합 파이프라인 모듈."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.extractor import ExtractedEntity, extract_all, format_extraction_result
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
            },
        }


class InformationSentimentPipeline:
    """입력 텍스트에서 핵심 정보 추출과 감성 분석을 순차 수행하는 통합 파이프라인."""

    def __init__(self, include_domain_lexicon: bool = True) -> None:
        self.include_domain_lexicon = include_domain_lexicon
        self._analyzers: dict[str, RuleBasedSentimentAnalyzer] = {}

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
    ) -> PipelineResult:
        """텍스트를 분석해 정보 추출 결과와 감성 분석 결과를 반환한다."""
        resolved_lang = detect_language(text) if lang == "auto" else lang
        entities = extract_all(text)
        analyzer = self._get_analyzer(resolved_lang)
        sentiment = analyzer.analyze(
            text,
            use_negation=use_rules,
            use_intensifier=use_rules,
            use_double_negation=use_rules,
        )
        return PipelineResult(
            text=text,
            language=resolved_lang,
            entities=entities,
            sentiment=sentiment,
        )


def format_pipeline_result(result: PipelineResult) -> str:
    """통합 파이프라인 결과를 보기 좋게 포맷한다."""
    return "\n".join(
        [
            "=== 입력 텍스트 ===",
            result.text,
            "",
            "=== 정보 추출 결과 ===",
            format_extraction_result(result.entities),
            "",
            "=== 감성 분석 과정 ===",
            format_sentiment_trace(result.sentiment),
        ]
    )
