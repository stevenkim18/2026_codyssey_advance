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
from src.sentiment import KoreanRuleOptions, RuleBasedSentimentAnalyzer, detect_language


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

    # '직접 추가' 요건은 기존 사전에 없던 신규 단어 기준으로 확인한다 (점수 재정의 단어 제외)
    knu_base = load_knu_lexicon(include_domain=False)
    vader_base = load_vader_lexicon(include_domain=False)
    assert sum(1 for w in ko_domain if w not in knu_base) >= 30
    assert sum(1 for w in en_domain if w.lower() not in vader_base) >= 30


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


@pytest.mark.parametrize(
    "text",
    ["연기는 좋은데 스토리가 없다", "재미있지만 감동은 없다", "배우인데 연기가 좋다"],
)
def test_korean_connective_ending_blocks_post_negator(
    ko_analyzer: RuleBasedSentimentAnalyzer, text: str
) -> None:
    # Okt(stem=True)가 흡수한 연결어미(는데/지만/인데)를 절 경계로 복원해,
    # 뒤 절의 '없다'가 앞 절 감성어('좋다', '재미있다')를 반전시키지 않아야 한다.
    res = ko_analyzer.analyze(text)
    assert any(tok in {"는데", "지만"} for tok in res.tokens)
    first = res.matches[0]
    assert first.negators == []
    assert first.final_score > 0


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


# ---------------------------------------------------------------------------
# 2차 규칙 (KoreanRuleOptions) — 1차 규칙(legacy)과 결과가 달라지는 대표 사례
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ko_legacy() -> RuleBasedSentimentAnalyzer:
    return RuleBasedSentimentAnalyzer(lang="ko", ko_options=KoreanRuleOptions.legacy())


@pytest.mark.parametrize(
    ("text", "legacy_label"),
    [
        ("별로 좋은 모습은 아니다", "positive"),  # NPI '별로' + '아니다'를 이중부정으로 상쇄하던 문제
        ("재미가... 없다", "positive"),  # 말줄임표가 후행 부정어를 끊던 문제
        ("유치하기 짝이 없다", "positive"),  # 강조 관용구를 부정으로 처리하던 문제
        ("잘 만든 작품은 절대로 아닙니다", "neutral"),  # 단독 부정어가 점수에서 빠지던 문제
        ("소재는 좋았지만 재미가 없다", "neutral"),  # 대조 후행절 가중치
    ],
)
def test_korean_v2_rules_fix_legacy_errors(
    ko_analyzer: RuleBasedSentimentAnalyzer,
    ko_legacy: RuleBasedSentimentAnalyzer,
    text: str,
    legacy_label: str,
) -> None:
    assert ko_legacy.analyze(text).label == legacy_label
    assert ko_analyzer.analyze(text).label == "negative"


def test_korean_post_negator_inside_bigram_is_not_reused(ko_analyzer: RuleBasedSentimentAnalyzer) -> None:
    # '재미'+'없다'는 바이그램 감성어 '재미없다'가 되므로, 그 '없다'가 앞의 '더럽다'를 다시 반전하면 안 된다
    res = ko_analyzer.analyze("진짜 더럽게 재미 없더만")
    assert all(m.final_score < 0 for m in res.matches)


@pytest.mark.parametrize("text", ["재미있지 못했다", "영화의 장점을 살리지 못했다."])
def test_korean_ji_mot_hada_merged_as_post_negator(ko_analyzer: RuleBasedSentimentAnalyzer, text: str) -> None:
    res = ko_analyzer.analyze(text)
    assert "못하다" in res.tokens
    assert res.label == "negative"


@pytest.mark.parametrize(
    ("text", "label"),
    [("평점 1점도 아깝다", "negative"), ("10점 만점에 10점", "positive"), ("왜 0점없음?", "negative")],
)
def test_korean_rating_expression(ko_analyzer: RuleBasedSentimentAnalyzer, text: str, label: str) -> None:
    assert ko_analyzer.analyze(text).label == label


def test_english_document_rules_apply_only_to_long_text(en_analyzer: RuleBasedSentimentAnalyzer) -> None:
    short = en_analyzer.analyze("The plot was not bad.")
    assert short.decision_note == ""
    long_text = ("the story follows a family that moves to a new town . " * 15) + "overall it is a dull and boring film ."
    long_res = en_analyzer.analyze(long_text)
    assert long_res.decision_note.startswith("장문 판정")
    assert long_res.label == "negative"
    assert any("결론부" in note for m in long_res.matches for note in m.notes)
