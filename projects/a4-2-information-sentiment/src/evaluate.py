"""정보 추출 및 한·영 감성 분석 정량 평가·오류 분석·시각화 모듈."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.data import (
    load_en_movie_reviews_sample,
    load_ie_test_sentences,
    load_nsmc_sample,
)
from src.extractor import EXTRACTORS
from src.sentiment import (
    EN_INTENSIFIERS,
    EN_PRE_NEGATORS,
    KO_INTENSIFIERS,
    KO_POST_NEGATORS,
    KO_PRE_NEGATORS,
    RuleBasedSentimentAnalyzer,
    analyze_with_vader_builtin,
)

matplotlib.use("Agg")

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"


def _configure_matplotlib_font() -> None:
    """운영체제에 맞는 한글 폰트를 설정해 그래프 한글 깨짐을 방지한다."""
    system = platform.system()
    if system == "Darwin":
        plt.rcParams["font.family"] = "AppleGothic"
    elif system == "Windows":
        plt.rcParams["font.family"] = "Malgun Gothic"
    else:
        plt.rcParams["font.family"] = "NanumGothic"
    plt.rcParams["axes.unicode_minus"] = False


def _calc_prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_information_extraction() -> dict[str, Any]:
    """60개 테스트 문장에 대해 패턴별 Precision/Recall/F1과 실패 사례를 산출한다."""
    sentences = load_ie_test_sentences()
    per_pattern: dict[str, dict[str, int]] = {k: {"tp": 0, "fp": 0, "fn": 0} for k in EXTRACTORS}
    normal_only: dict[str, dict[str, int]] = {k: {"tp": 0, "fp": 0, "fn": 0} for k in EXTRACTORS}
    failures: list[dict[str, Any]] = []

    for item in sentences:
        pat = item["pattern"]
        preds = [e.normalized for e in EXTRACTORS[pat](item["text"])]
        golds = list(item["expected"])

        remaining = list(golds)
        tp = 0
        for p in preds:
            if p in remaining:
                tp += 1
                remaining.remove(p)
        fp = len(preds) - tp
        fn = len(remaining)

        per_pattern[pat]["tp"] += tp
        per_pattern[pat]["fp"] += fp
        per_pattern[pat]["fn"] += fn

        if item["difficulty"] == "normal":
            normal_only[pat]["tp"] += tp
            normal_only[pat]["fp"] += fp
            normal_only[pat]["fn"] += fn

        if fp > 0 or fn > 0:
            failures.append(
                {
                    "id": item["id"],
                    "pattern": pat,
                    "language": item["language"],
                    "variant": item["variant"],
                    "difficulty": item["difficulty"],
                    "text": item["text"],
                    "expected": golds,
                    "predicted": preds,
                }
            )

    pattern_metrics = {
        pat: _calc_prf(m["tp"], m["fp"], m["fn"]) for pat, m in per_pattern.items()
    }
    normal_metrics = {
        pat: _calc_prf(m["tp"], m["fp"], m["fn"]) for pat, m in normal_only.items()
    }

    total_tp = sum(m["tp"] for m in per_pattern.values())
    total_fp = sum(m["fp"] for m in per_pattern.values())
    total_fn = sum(m["fn"] for m in per_pattern.values())
    overall_micro = _calc_prf(total_tp, total_fp, total_fn)

    norm_tp = sum(m["tp"] for m in normal_only.values())
    norm_fp = sum(m["fp"] for m in normal_only.values())
    norm_fn = sum(m["fn"] for m in normal_only.values())
    normal_micro = _calc_prf(norm_tp, norm_fp, norm_fn)

    return {
        "total_sentences": len(sentences),
        "per_pattern": pattern_metrics,
        "overall_micro": overall_micro,
        "normal_only_per_pattern": normal_metrics,
        "normal_only_micro": normal_micro,
        "failure_count": len(failures),
        "failures": failures,
    }


def _compute_cls_metrics(y_true: list[int], y_pred: list[int], labels: list[str]) -> dict[str, float]:
    neutral_rate = sum(1 for lbl in labels if lbl == "neutral") / len(labels)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_binary": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "neutral_rate": round(neutral_rate, 4),
    }


def _evaluate_sentiment_for_lang(
    lang: str,
    texts: list[str],
    y_true: list[int],
    ids: list[Any],
) -> dict[str, Any]:
    """단일 언어 데이터셋에 대해 규칙 적용 전/후 Ablation 평가와 오분류 사례를 수집한다."""
    analyzer_base = RuleBasedSentimentAnalyzer(lang=lang, include_domain_lexicon=False)
    analyzer_full = RuleBasedSentimentAnalyzer(lang=lang, include_domain_lexicon=True)

    configs = [
        ("1_base_lexicon_only", analyzer_base, False, False, False),
        ("2_plus_domain_no_rules", analyzer_full, False, False, False),
        ("3_plus_negation", analyzer_full, True, False, True),
        ("4_full_rules", analyzer_full, True, True, True),
    ]

    ablation: dict[str, dict[str, float]] = {}
    all_results: dict[str, list[Any]] = {}

    for name, analyzer, use_neg, use_int, use_dneg in configs:
        results = [
            analyzer.analyze(
                t,
                use_negation=use_neg,
                use_intensifier=use_int,
                use_double_negation=use_dneg,
            )
            for t in texts
        ]
        preds = [r.binary_label for r in results]
        labels = [r.label for r in results]
        ablation[name] = _compute_cls_metrics(y_true, preds, labels)
        all_results[name] = results

    # 영어의 경우 참고용으로 VADER 내장 분석기 성능 추가
    if lang == "en":
        vader_res = [analyze_with_vader_builtin(t) for t in texts]
        ablation["5_ref_vader_builtin"] = _compute_cls_metrics(
            y_true,
            [r["binary_label"] for r in vader_res],
            [r["label"] for r in vader_res],
        )

    # 부정어 또는 강조어가 실제 등장한 부분집합에서의 규칙 적용 전/후 비교
    full_res = all_results["4_full_rules"]
    no_rule_res = all_results["2_plus_domain_no_rules"]

    neg_vocab = (KO_PRE_NEGATORS | KO_POST_NEGATORS) if lang == "ko" else EN_PRE_NEGATORS
    int_vocab = set(KO_INTENSIFIERS.keys()) if lang == "ko" else set(EN_INTENSIFIERS.keys())

    mod_indices = [
        idx
        for idx, r in enumerate(full_res)
        if any(tok in neg_vocab or tok in int_vocab for tok in r.tokens)
    ]
    modifier_subset: dict[str, Any] = {"count": len(mod_indices)}
    if mod_indices:
        y_sub = [y_true[i] for i in mod_indices]
        modifier_subset["before_rules"] = _compute_cls_metrics(
            y_sub,
            [no_rule_res[i].binary_label for i in mod_indices],
            [no_rule_res[i].label for i in mod_indices],
        )
        modifier_subset["after_rules"] = _compute_cls_metrics(
            y_sub,
            [full_res[i].binary_label for i in mod_indices],
            [full_res[i].label for i in mod_indices],
        )

    # 최종 규칙(4_full_rules) 기준 오분류 사례 수집 (최대 30건 저장, 리포트에는 10건+ 상세 분석)
    errors: list[dict[str, Any]] = []
    for idx, res in enumerate(full_res):
        if res.binary_label != y_true[idx]:
            snippet = texts[idx] if len(texts[idx]) <= 240 else texts[idx][:240] + "..."
            errors.append(
                {
                    "id": str(ids[idx]),
                    "text": snippet,
                    "gold": int(y_true[idx]),
                    "pred": int(res.binary_label),
                    "pred_label": res.label,
                    "score": res.score,
                    "matched_words": [
                        {
                            "word": m.word,
                            "base": m.base_score,
                            "final": m.final_score,
                            "negators": m.negators,
                            "intensifiers": [w for w, _ in m.intensifiers],
                        }
                        for m in res.matches[:8]
                    ],
                }
            )

    return {
        "language": lang,
        "sample_size": len(texts),
        "ablation": ablation,
        "modifier_subset": modifier_subset,
        "error_count": len(errors),
        "errors": errors[:30],
    }


def _plot_ie_metrics(ie_result: dict[str, Any], out_path: Path) -> None:
    _configure_matplotlib_font()
    patterns = list(ie_result["per_pattern"].keys())
    precision_vals = [ie_result["per_pattern"][p]["precision"] for p in patterns]
    recall_vals = [ie_result["per_pattern"][p]["recall"] for p in patterns]
    f1_vals = [ie_result["per_pattern"][p]["f1"] for p in patterns]

    x = np.arange(len(patterns))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - width, precision_vals, width, label="Precision", color="#2563EB")
    b2 = ax.bar(x, recall_vals, width, label="Recall", color="#10B981")
    b3 = ax.bar(x + width, f1_vals, width, label="F1", color="#F59E0B")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("Score")
    ax.set_title("정규표현식 기반 정보 추출 패턴별 성능 (60문장, 한계 케이스 포함)")
    ax.set_xticks(x)
    ax.set_xticklabels([p.upper() for p in patterns])
    ax.set_ylim(0, 1.15)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sentiment_ablation(
    ko_res: dict[str, Any], en_res: dict[str, Any], out_path: Path
) -> None:
    _configure_matplotlib_font()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

    ko_labels = ["KNU 기본", "+도메인 40어", "+부정어/이중부정", "+강조어(전체)"]
    ko_keys = [
        "1_base_lexicon_only",
        "2_plus_domain_no_rules",
        "3_plus_negation",
        "4_full_rules",
    ]
    en_labels = ["VADER 기본", "+도메인 40어", "+부정어/이중부정", "+강조어(전체)", "VADER 내장"]
    en_keys = [
        "1_base_lexicon_only",
        "2_plus_domain_no_rules",
        "3_plus_negation",
        "4_full_rules",
        "5_ref_vader_builtin",
    ]

    for ax, title, res, labels, keys in [
        (axes[0], "한국어 감성 분석 (NSMC 500건)", ko_res, ko_labels, ko_keys),
        (axes[1], "영어 감성 분석 (movie_reviews 500건)", en_res, en_labels, en_keys),
    ]:
        acc = [res["ablation"][k]["accuracy"] for k in keys]
        f1 = [res["ablation"][k]["f1_macro"] for k in keys]
        x = np.arange(len(keys))
        w = 0.35
        b1 = ax.bar(x - w / 2, acc, w, label="Accuracy", color="#2563EB")
        b2 = ax.bar(x + w / 2, f1, w, label="Macro F1", color="#F59E0B")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")

    axes[0].set_ylabel("Score")
    fig.suptitle("규칙 적용 단계별 감성 분석 성능 비교", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_full_evaluation(n_sentiment: int = 500) -> dict[str, Any]:
    """정보 추출 및 한·영 감성 분석 전체 평가를 수행하고 결과를 outputs/에 저장한다."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] 정보 추출 평가 중 (60문장)...")
    ie_result = evaluate_information_extraction()

    print(f"[2/3] 한국어 감성 분석 평가 중 (NSMC {n_sentiment}건)...")
    nsmc = load_nsmc_sample(n_total=n_sentiment, seed=42)
    ko_result = _evaluate_sentiment_for_lang(
        "ko",
        nsmc["document"].tolist(),
        nsmc["label"].tolist(),
        nsmc["id"].tolist(),
    )

    print(f"[3/3] 영어 감성 분석 평가 중 (movie_reviews {n_sentiment}건)...")
    en_df = load_en_movie_reviews_sample(n_total=n_sentiment, seed=42)
    en_result = _evaluate_sentiment_for_lang(
        "en",
        en_df["document"].tolist(),
        en_df["label"].tolist(),
        en_df["id"].tolist(),
    )

    # JSON 저장
    (OUTPUT_DIR / "ie_evaluation.json").write_text(
        json.dumps(ie_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "sentiment_ko_errors.json").write_text(
        json.dumps(ko_result["errors"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "sentiment_en_errors.json").write_text(
        json.dumps(en_result["errors"], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "ie": {k: v for k, v in ie_result.items() if k != "failures"},
        "sentiment_ko": {k: v for k, v in ko_result.items() if k != "errors"},
        "sentiment_en": {k: v for k, v in en_result.items() if k != "errors"},
    }
    (OUTPUT_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 차트 저장
    _plot_ie_metrics(ie_result, OUTPUT_DIR / "ie_metrics.png")
    _plot_sentiment_ablation(ko_result, en_result, OUTPUT_DIR / "sentiment_ablation.png")

    print("\n=== 정보 추출 평가 요약 (60문장) ===")
    for pat, m in ie_result["per_pattern"].items():
        print(
            f"  {pat:7s} | P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']})"
        )
    om = ie_result["overall_micro"]
    print(f"  OVERALL | P={om['precision']:.4f} R={om['recall']:.4f} F1={om['f1']:.4f}")

    print("\n=== 한국어 감성 분석 Ablation (NSMC 500건) ===")
    for cfg, m in ko_result["ablation"].items():
        print(
            f"  {cfg:24s} | Acc={m['accuracy']:.4f} MacroF1={m['f1_macro']:.4f} "
            f"BinF1={m['f1_binary']:.4f} Neutral={m['neutral_rate']:.3f}"
        )
    print(
        f"  [부정/강조어 포함 {ko_result['modifier_subset']['count']}건] "
        f"전 Acc={ko_result['modifier_subset']['before_rules']['accuracy']:.4f} -> "
        f"후 Acc={ko_result['modifier_subset']['after_rules']['accuracy']:.4f}"
    )

    print("\n=== 영어 감성 분석 Ablation (movie_reviews 500건) ===")
    for cfg, m in en_result["ablation"].items():
        print(
            f"  {cfg:24s} | Acc={m['accuracy']:.4f} MacroF1={m['f1_macro']:.4f} "
            f"BinF1={m['f1_binary']:.4f} Neutral={m['neutral_rate']:.3f}"
        )
    print(
        f"  [부정/강조어 포함 {en_result['modifier_subset']['count']}건] "
        f"전 Acc={en_result['modifier_subset']['before_rules']['accuracy']:.4f} -> "
        f"후 Acc={en_result['modifier_subset']['after_rules']['accuracy']:.4f}"
    )

    return summary


if __name__ == "__main__":
    import sys

    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))
    run_full_evaluation()
