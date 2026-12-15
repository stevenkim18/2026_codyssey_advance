"""규칙 기반 vs TF-IDF 기반 감성 분류 비교 실험 (보너스 과제 2).

- 평가 데이터: 규칙 기반 평가와 같은 샘플 (NSMC 500건, movie_reviews 500건)
- 학습 데이터 크기: 한국어 10 / 100 / 1,000 / 10,000건, 영어 10 / 100 / 1,000건 (긍정·부정 1:1)
  크기마다 서로 다른 시드 5개로 학습 샘플을 다시 뽑아 평균과 표준편차를 보고한다.
- 모델
  1. 규칙 기반: 학습 없음 (2차 규칙 전체)
  2. TF-IDF + 로지스틱 회귀: 한국어는 형태소 분석 없이 글자 n-gram(1~3, char_wb), 영어는 단어 1~2-gram
  3. 하이브리드: TF-IDF 특징 + 규칙 기반 감성 점수 2개(100토큰당 점수, 규칙 판정)를 함께 학습
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.data import (
    load_en_movie_reviews_pool,
    load_en_movie_reviews_sample,
    load_nsmc_sample,
    load_nsmc_train_pool,
)
from src.sentiment import RuleBasedSentimentAnalyzer

SEEDS = (0, 1, 2, 3, 4)
KO_SIZES = (10, 100, 1000, 10000)
EN_SIZES = (10, 100, 1000)
HYBRID_MAX_SIZE = 1000  # 하이브리드는 학습 문서마다 형태소 분석이 필요해 1,000건까지만 실험


def _balanced_sample(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    half = n // 2
    pos = pool[pool["label"] == 1].sample(n=half, random_state=seed)
    neg = pool[pool["label"] == 0].sample(n=n - half, random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1.0, random_state=seed)


class _RuleFeatureCache:
    """문서 id별 규칙 기반 점수를 캐시한다 (시드마다 겹치는 문서를 다시 분석하지 않기 위함)."""

    def __init__(self, analyzer: RuleBasedSentimentAnalyzer) -> None:
        self.analyzer = analyzer
        self.cache: dict[Any, tuple[float, float]] = {}

    def features(self, ids: list[Any], texts: list[str]) -> np.ndarray:
        rows = []
        for doc_id, text in zip(ids, texts):
            if doc_id not in self.cache:
                res = self.analyzer.analyze(text)
                density = res.score / max(len(res.tokens), 1) * 100
                # 짧은 문장은 밀도가 매우 커지므로 부호를 유지한 로그 압축
                squashed = math.copysign(math.log1p(abs(density)), density)
                self.cache[doc_id] = (squashed, float(res.binary_label) * 2 - 1)
            rows.append(self.cache[doc_id])
        return np.asarray(rows)


def _make_vectorizer(lang: str) -> TfidfVectorizer:
    if lang == "ko":
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), sublinear_tf=True, min_df=1)
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, stop_words="english")


def _metrics(y_true: list[int], y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _run_language(
    lang: str,
    pool: pd.DataFrame,
    eval_df: pd.DataFrame,
    sizes: tuple[int, ...],
) -> dict[str, Any]:
    analyzer = RuleBasedSentimentAnalyzer(lang=lang)
    cache = _RuleFeatureCache(analyzer)
    y_eval = eval_df["label"].tolist()
    eval_rule = cache.features(eval_df["id"].tolist(), eval_df["document"].tolist())
    rule_pred = (eval_rule[:, 1] > 0).astype(int)
    rule_metrics = _metrics(y_eval, rule_pred)

    results: dict[str, Any] = {"rule_based": rule_metrics, "by_size": {}}
    for n in sizes:
        runs: dict[str, list[dict[str, float]]] = {"tfidf": [], "hybrid": []}
        for seed in SEEDS:
            train = _balanced_sample(pool, n, seed)
            vec = _make_vectorizer(lang)
            x_train = vec.fit_transform(train["document"])
            x_eval = vec.transform(eval_df["document"])
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(x_train, train["label"])
            runs["tfidf"].append(_metrics(y_eval, clf.predict(x_eval)))

            if n <= HYBRID_MAX_SIZE:
                tr_rule = cache.features(train["id"].tolist(), train["document"].tolist())
                xh_train = hstack([x_train, csr_matrix(tr_rule)]).tocsr()
                xh_eval = hstack([x_eval, csr_matrix(eval_rule)]).tocsr()
                hclf = LogisticRegression(max_iter=2000, C=1.0)
                hclf.fit(xh_train, train["label"])
                runs["hybrid"].append(_metrics(y_eval, hclf.predict(xh_eval)))

        summary: dict[str, Any] = {}
        for model, vals in runs.items():
            if not vals:
                continue
            acc = [v["accuracy"] for v in vals]
            f1 = [v["f1_macro"] for v in vals]
            summary[model] = {
                "accuracy_mean": round(float(np.mean(acc)), 4),
                "accuracy_std": round(float(np.std(acc)), 4),
                "f1_macro_mean": round(float(np.mean(f1)), 4),
                "f1_macro_std": round(float(np.std(f1)), 4),
                "runs": len(vals),
            }
        results["by_size"][str(n)] = summary
    return results


def run_rule_vs_tfidf(n_eval: int = 500) -> dict[str, Any]:
    """한국어·영어에서 규칙 기반, TF-IDF, 하이브리드를 학습 데이터 크기별로 비교한다."""
    ko = _run_language("ko", load_nsmc_train_pool(), load_nsmc_sample(n_total=n_eval, seed=42), KO_SIZES)
    en = _run_language(
        "en", load_en_movie_reviews_pool(), load_en_movie_reviews_sample(n_total=n_eval, seed=42), EN_SIZES
    )
    return {"ko": ko, "en": en, "seeds": list(SEEDS)}


def plot_rule_vs_tfidf(result: dict[str, Any], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, lang, title in [
        (axes[0], "ko", "한국어 (NSMC 평가 500건)"),
        (axes[1], "en", "영어 (movie_reviews 평가 500건)"),
    ]:
        res = result[lang]
        sizes = [int(s) for s in res["by_size"]]
        for model, color, label in [("tfidf", "#2563EB", "TF-IDF + LR"), ("hybrid", "#10B981", "하이브리드 (TF-IDF + 규칙 점수)")]:
            xs = [s for s in sizes if model in res["by_size"][str(s)]]
            if not xs:
                continue
            mean = [res["by_size"][str(s)][model]["accuracy_mean"] for s in xs]
            std = [res["by_size"][str(s)][model]["accuracy_std"] for s in xs]
            ax.errorbar(xs, mean, yerr=std, marker="o", capsize=4, color=color, label=label)
            offset = (0, 8) if model == "tfidf" else (0, -14)  # 두 선의 라벨이 겹치지 않게 위/아래로 나눔
            for x, m in zip(xs, mean):
                ax.annotate(f"{m:.3f}", (x, m), textcoords="offset points", xytext=offset, ha="center",
                            fontsize=8, color=color)
        rule_acc = res["rule_based"]["accuracy"]
        ax.axhline(rule_acc, color="#F59E0B", linestyle="--", label=f"규칙 기반 (학습 없음) {rule_acc:.3f}")
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s:,}" for s in sizes])
        ax.set_xlabel("학습 데이터 크기 (건, 로그 축)")
        ax.set_title(title)
        ax.set_ylim(0.4, 0.9)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("Accuracy (시드 5개 평균 ± 표준편차)")
    fig.suptitle("규칙 기반 vs TF-IDF: 학습 데이터 크기별 정확도", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
