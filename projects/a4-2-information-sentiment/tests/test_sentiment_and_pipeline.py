"""한·영 감성 분석 모듈 및 통합 파이프라인 단위 테스트."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from main import main as cli_main
from src.data import load_domain_lexicon, load_knu_lexicon, load_vader_lexicon
from src.pipeline import InformationSentimentPipeline
from src.sentiment import RuleBasedSentimentAnalyzer, detect_language


@pytest.fixture(scope="module")
def ko_analyzer() -> RuleBasedSentimentAnalyzer:
    return RuleBasedSentimentAnalyzer(lang="ko")


@pytest.fixture(scope="module")
def en_analyzer() -> RuleBasedSentimentAnalyzer:
    return RuleBasedSentimentAnalyzer(lang="en")


def test_lexicon_size_and_domain_words_requirements() -> None:
    ko_domain = load_domain_lexicon("ko")
    en_domain = load_domain_lexicon("en")
    assert len(ko_domain) >= 30
    assert len(en_domain) >= 30

    knu = load_knu_lexicon(include_domain=True)
    vader = load_vader_lexicon(include_domain=True)
    assert len(knu) >= 200
    assert len(vader) >= 200


def test_korean_negation_intensifier_and_double_negation(
    ko_analyzer: RuleBasedSentimentAnalyzer,
) -> None:
    pos = ko_analyzer.analyze("이 영화는 재미있다")
    strong_pos = ko_analyzer.analyze("이 영화는 정말 재미있다")
    neg = ko_analyzer.analyze("이 영화는 정말 재미있지 않았어요")
    double_neg = ko_analyzer.analyze("생각보다 나쁘지 않았어요")
    double_neg_two = ko_analyzer.analyze("안 좋지 않았다")

    assert pos.score > 0
    assert strong_pos.score > pos.score
    assert neg.score < 0
    assert neg.label == "negative"
    assert double_neg.score > 0
    assert any(m.double_negation for m in double_neg.matches)
    assert double_neg_two.score > 0
    assert any(m.double_negation for m in double_neg_two.matches)


def test_korean_clause_boundary_stops_negation_leak(
    ko_analyzer: RuleBasedSentimentAnalyzer,
) -> None:
    res = ko_analyzer.analyze("안볼래요..실망이에요..")
    # '안'이 '..' 경계를 넘어 '실망'을 반전시키지 않아야 함
    assert res.score < 0
    assert res.label == "negative"


def test_english_negation_intensifier_and_double_negation(
    en_analyzer: RuleBasedSentimentAnalyzer,
) -> None:
    pos = en_analyzer.analyze("This movie is good.")
    strong_pos = en_analyzer.analyze("This movie is extremely good.")
    neg = en_analyzer.analyze("This movie was really not good at all.")
    double_neg = en_analyzer.analyze("The plot was not bad.")

    assert pos.score > 0
    assert strong_pos.score > pos.score
    assert neg.score < 0
    assert neg.label == "negative"
    assert double_neg.score > 0
    assert any(m.double_negation for m in double_neg.matches)


def test_detect_language_and_pipeline_integration() -> None:
    assert detect_language("안녕하세요 hello") == "ko"
    assert detect_language("Hello world!") == "en"

    pipeline = InformationSentimentPipeline()
    ko_res = pipeline.run(
        "문의: help@cinema.co.kr, 일시: 2024년 3월 15일, 가격 15,000원. 완전 꿀잼 명작!"
    )
    assert ko_res.language == "ko"
    assert ko_res.entities["email"][0].normalized == "help@cinema.co.kr"
    assert ko_res.entities["date"][0].normalized == "2024-03-15"
    assert ko_res.entities["amount"][0].normalized == "KRW:15000"
    assert ko_res.sentiment.label == "positive"

    en_res = pipeline.run(
        "Booked on March 15, 2024 for $20 at https://cinema.org. Really not good."
    )
    assert en_res.language == "en"
    assert en_res.entities["date"][0].normalized == "2024-03-15"
    assert en_res.entities["amount"][0].normalized == "USD:20"
    assert en_res.entities["url"][0].normalized == "https://cinema.org"
    assert en_res.sentiment.label == "negative"


def test_cli_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(
        ["--text", "Email test@example.com ($100). A truly captivating masterpiece!", "--json"]
    )
    assert code == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["language"] == "en"
    assert payload["entities"]["email"][0]["normalized"] == "test@example.com"
    assert payload["entities"]["amount"][0]["normalized"] == "USD:100"
    assert payload["sentiment"]["label"] == "positive"
