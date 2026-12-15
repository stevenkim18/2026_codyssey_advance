"""데이터셋 및 감성 사전 다운로드/로더 모듈.

외부 데이터 출처:
- KNU 한국어 감성사전: https://github.com/park1200656/KnuSentiLex (라이선스 명시 없음, 출처 표기 후 학습·연구 목적 사용)
- NSMC (Naver Sentiment Movie Corpus): https://github.com/e9t/nsmc (CC0 1.0)
- NLTK VADER Lexicon & movie_reviews corpus: https://www.nltk.org/
"""

from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path
from typing import Any

import nltk
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

KNU_URL = (
    "https://raw.githubusercontent.com/park1200656/KnuSentiLex/master/data/SentiWord_info.json"
)
NSMC_TEST_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_test.txt"
NSMC_TRAIN_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_train.txt"


def _download_if_missing(url: str, dest: Path) -> Path:
    """파일이 없으면 원격 URL에서 다운로드한다."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest


def ensure_nltk_resources() -> None:
    """영어 감성 분석 및 평가에 필요한 NLTK 리소스를 준비한다."""
    resources = [
        ("sentiment/vader_lexicon.zip", "vader_lexicon"),
        ("corpora/movie_reviews.zip", "movie_reviews"),
        ("tokenizers/punkt_tab.zip", "punkt_tab"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def load_domain_lexicon(lang: str) -> dict[str, float]:
    """직접 구축한 도메인 특화 감성 사전을 로드한다."""
    path = DATA_DIR / f"domain_lexicon_{lang}.json"
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    return {str(k): float(v) for k, v in payload["words"].items()}


def load_knu_lexicon(include_domain: bool = True) -> dict[str, float]:
    """KNU 한국어 감성사전을 로드하고 선택적으로 도메인 특화 단어를 병합한다.

    출처: 군산대학교 소프트웨어융합공학과 Data Intelligence Lab (KnuSentiLex)
    """
    raw_path = _download_if_missing(KNU_URL, RAW_DIR / "SentiWord_info.json")
    with raw_path.open(encoding="utf-8") as f:
        entries: list[dict[str, Any]] = json.load(f)

    lexicon: dict[str, float] = {}
    for item in entries:
        word = str(item.get("word", "")).strip()
        word_root = str(item.get("word_root", "")).strip()
        try:
            polarity = float(item.get("polarity", 0))
        except (TypeError, ValueError):
            continue
        if word:
            lexicon[word] = polarity
        # 어간(word_root)이 별도로 있으면 Okt(stem=True) 매칭 보조를 위해 미등록 어간만 보강
        if word_root and len(word_root) >= 2 and word_root not in lexicon:
            lexicon[word_root] = polarity

    if include_domain:
        lexicon.update(load_domain_lexicon("ko"))

    return lexicon


def load_vader_lexicon(include_domain: bool = True) -> dict[str, float]:
    """NLTK VADER 감성 사전을 로드하고 선택적으로 영어 영화 도메인 단어를 병합한다.

    출처: Hutto, C.J. & Gilbert, E.E. (2014). VADER (NLTK vader_lexicon)
    """
    ensure_nltk_resources()
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    sia = SentimentIntensityAnalyzer()
    lexicon: dict[str, float] = {k.lower(): float(v) for k, v in sia.lexicon.items()}

    if include_domain:
        for k, v in load_domain_lexicon("en").items():
            lexicon[k.lower()] = float(v)

    return lexicon


def load_nsmc_sample(n_total: int = 500, seed: int = 42) -> pd.DataFrame:
    """NSMC 테스트셋에서 긍정/부정 1:1 균형 샘플을 로드한다.

    출처: https://github.com/e9t/nsmc (ratings_test.txt)
    """
    raw_path = _download_if_missing(NSMC_TEST_URL, RAW_DIR / "nsmc_ratings_test.txt")
    df = pd.read_csv(raw_path, sep="\t")
    df = df.dropna(subset=["document", "label"]).copy()
    df["document"] = df["document"].astype(str).str.strip()
    df = df[df["document"].str.len() >= 5]
    df["label"] = df["label"].astype(int)

    half = n_total // 2
    pos = df[df["label"] == 1].sample(n=half, random_state=seed)
    neg = df[df["label"] == 0].sample(n=n_total - half, random_state=seed)
    sample = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed)
    sample = sample.reset_index(drop=True)
    return sample[["id", "document", "label"]]


def load_nsmc_dev_sample(
    n_total: int = 1000, seed: int = 2026, eval_n: int = 500, eval_seed: int = 42
) -> pd.DataFrame:
    """규칙 조정용 NSMC 개발 샘플을 로드한다 (평가 샘플과 겹치지 않음).

    2차 규칙(부정어 연결 방식, 대조 가중치 등)은 이 샘플에서만 결과를 보고 정했다.
    평가 샘플(load_nsmc_sample)의 id는 모두 제외하므로 평가 점수에 규칙 조정이 새지 않는다.
    """
    raw_path = _download_if_missing(NSMC_TEST_URL, RAW_DIR / "nsmc_ratings_test.txt")
    eval_ids = set(load_nsmc_sample(n_total=eval_n, seed=eval_seed)["id"])
    df = pd.read_csv(raw_path, sep="\t")
    df = df.dropna(subset=["document", "label"]).copy()
    df["document"] = df["document"].astype(str).str.strip()
    df = df[(df["document"].str.len() >= 5) & (~df["id"].isin(eval_ids))]
    df["label"] = df["label"].astype(int)

    half = n_total // 2
    pos = df[df["label"] == 1].sample(n=half, random_state=seed)
    neg = df[df["label"] == 0].sample(n=n_total - half, random_state=seed)
    sample = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed)
    return sample.reset_index(drop=True)[["id", "document", "label"]]


def load_nsmc_train_pool() -> pd.DataFrame:
    """NSMC 학습셋(ratings_train.txt, 15만 건)을 로드한다. 규칙 vs TF-IDF 비교 실험의 학습 데이터 풀.

    평가 샘플은 ratings_test.txt에서 뽑으므로 이 풀과 겹치지 않는다.
    """
    raw_path = _download_if_missing(NSMC_TRAIN_URL, RAW_DIR / "nsmc_ratings_train.txt")
    df = pd.read_csv(raw_path, sep="\t")
    df = df.dropna(subset=["document", "label"]).copy()
    df["document"] = df["document"].astype(str).str.strip()
    df = df[df["document"].str.len() >= 5]
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)[["id", "document", "label"]]


def load_en_movie_reviews_pool(eval_n: int = 500, eval_seed: int = 42) -> pd.DataFrame:
    """movie_reviews 2,000건 중 평가 샘플을 뺀 나머지(1,500건)를 로드한다. 영어 규칙 조정·학습 데이터 풀."""
    ensure_nltk_resources()
    from nltk.corpus import movie_reviews

    eval_ids = set(load_en_movie_reviews_sample(n_total=eval_n, seed=eval_seed)["id"])
    rows = [
        {"id": fid, "document": movie_reviews.raw(fid).strip(), "label": 1 if cat == "pos" else 0}
        for cat in ("pos", "neg")
        for fid in movie_reviews.fileids(cat)
        if fid not in eval_ids
    ]
    return pd.DataFrame(rows)


def load_en_movie_reviews_sample(n_total: int = 500, seed: int = 42) -> pd.DataFrame:
    """NLTK movie_reviews 코퍼스에서 긍정/부정 1:1 균형 샘플을 로드한다.

    출처: Pang & Lee (2004), NLTK movie_reviews corpus
    """
    ensure_nltk_resources()
    from nltk.corpus import movie_reviews

    rng = random.Random(seed)
    pos_ids = list(movie_reviews.fileids("pos"))
    neg_ids = list(movie_reviews.fileids("neg"))
    rng.shuffle(pos_ids)
    rng.shuffle(neg_ids)

    half = n_total // 2
    selected = [(fid, 1) for fid in pos_ids[:half]] + [
        (fid, 0) for fid in neg_ids[: n_total - half]
    ]
    rng.shuffle(selected)

    rows = [
        {
            "id": fid,
            "document": movie_reviews.raw(fid).strip(),
            "label": label,
        }
        for fid, label in selected
    ]
    return pd.DataFrame(rows)


def load_ie_test_sentences() -> list[dict[str, Any]]:
    """정보 추출 평가용 테스트 문장(60문장, 패턴별 12문장)을 로드한다."""
    path = DATA_DIR / "ie_test_sentences.json"
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    return list(payload["sentences"])


def load_ie_holdout_sentences() -> list[dict[str, Any]]:
    """정규식 개발 후 작성한 정보 추출 추가 검증셋(15문장, 패턴별 3문장)을 로드한다."""
    path = DATA_DIR / "ie_holdout_sentences.json"
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    return list(payload["sentences"])


def load_ie_holdout2_sentences() -> list[dict[str, Any]]:
    """정규식 2차 개선 전에 작성·고정한 정보 추출 2차 검증셋(25문장, 패턴별 5문장)을 로드한다."""
    path = DATA_DIR / "ie_holdout2_sentences.json"
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    return list(payload["sentences"])


if __name__ == "__main__":
    knu = load_knu_lexicon(include_domain=True)
    vader = load_vader_lexicon(include_domain=True)
    nsmc = load_nsmc_sample(500)
    en_reviews = load_en_movie_reviews_sample(500)
    ie_data = load_ie_test_sentences()

    print(f"KNU + 도메인 감성사전: {len(knu):,}개 단어")
    print(f"VADER + 도메인 감성사전: {len(vader):,}개 단어")
    print(f"NSMC 샘플: {len(nsmc)}건 (긍정={(nsmc['label'] == 1).sum()}, 부정={(nsmc['label'] == 0).sum()})")
    print(
        f"영어 movie_reviews 샘플: {len(en_reviews)}건 "
        f"(긍정={(en_reviews['label'] == 1).sum()}, 부정={(en_reviews['label'] == 0).sum()})"
    )
    print(f"정보 추출 테스트 문장: {len(ie_data)}문장")
