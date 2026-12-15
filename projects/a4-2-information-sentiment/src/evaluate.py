"""정보 추출, 한·영 감성 분석, 보너스 과제의 정량 평가·오류 분석·시각화 모듈."""

from __future__ import annotations

import json
import platform
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.data import (
    load_en_movie_reviews_sample,
    load_ie_holdout2_sentences,
    load_ie_holdout_sentences,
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
    KoreanRuleOptions,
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


def evaluate_information_extraction(
    sentences: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """테스트 문장(기본: 개발셋 60문장)에 대해 패턴별 Precision/Recall/F1과 실패 사례를 산출한다."""
    if sentences is None:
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

        difficulty = item.get("difficulty", "holdout")
        if difficulty == "normal":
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
                    "difficulty": difficulty,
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
    """이진 분류 지표를 계산한다.

    주의: 감성 점수가 0인 '중립' 예측은 이진 평가에서 부정(0)으로 매핑된다.
    이 매핑이 지표에 주는 영향을 드러내기 위해 다음 두 지표를 함께 보고한다.
      - coverage: 중립이 아닌(극성을 판정한) 예측 비율
      - accuracy_non_neutral: 중립 예측을 제외하고 계산한 정확도
      - accuracy_strict: 중립 예측을 모두 오답으로 간주한 정확도
    """
    neutral_rate = sum(1 for lbl in labels if lbl == "neutral") / len(labels)
    decided = [i for i, lbl in enumerate(labels) if lbl != "neutral"]
    acc_non_neutral = (
        sum(1 for i in decided if y_pred[i] == y_true[i]) / len(decided) if decided else 0.0
    )
    acc_strict = sum(1 for i in decided if y_pred[i] == y_true[i]) / len(labels)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_binary": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "neutral_rate": round(neutral_rate, 4),
        "coverage": round(1.0 - neutral_rate, 4),
        "accuracy_non_neutral": round(acc_non_neutral, 4),
        "accuracy_strict": round(acc_strict, 4),
    }


def _paired_bootstrap_diff(
    y_true: list[int], pred_a: list[int], pred_b: list[int], n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """정확도 차이(a - b)의 짝지은 부트스트랩 95% 신뢰구간. 0을 포함하면 차이가 표본 잡음 안에 있다는 뜻이다."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    correct_a = np.asarray(pred_a) == y
    correct_b = np.asarray(pred_b) == y
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = correct_a[idx].mean() - correct_b[idx].mean()
    return {
        "diff": round(float(correct_a.mean() - correct_b.mean()), 4),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 4),
        "fixed": int(np.sum(correct_a & ~correct_b)),
        "broken": int(np.sum(~correct_a & correct_b)),
    }


def _evaluate_sentiment_for_lang(
    lang: str,
    texts: list[str],
    y_true: list[int],
    ids: list[Any],
) -> dict[str, Any]:
    """단일 언어 데이터셋에 대해 규칙 단계별(Ablation) 평가, 개선 항목별 기여, 오분류 사례를 수집한다."""
    analyzer_base = RuleBasedSentimentAnalyzer(lang=lang, include_domain_lexicon=False)
    analyzer_full = RuleBasedSentimentAnalyzer(lang=lang, include_domain_lexicon=True)
    # 토큰화는 사전과 무관하므로 한 번만 수행하고 설정별로 재사용한다
    token_lists = [analyzer_full.tokenize(t) for t in texts]

    def run(analyzer: RuleBasedSentimentAnalyzer, rules: tuple[bool, bool, bool, bool], ko_opt: KoreanRuleOptions | None = None) -> list[Any]:
        if ko_opt is not None:
            analyzer.ko_options = ko_opt
        neg, inten, dneg, doc = rules
        out = [
            analyzer.analyze_tokens(
                t, toks, use_negation=neg, use_intensifier=inten, use_double_negation=dneg, use_document_rules=doc
            )
            for t, toks in zip(texts, token_lists)
        ]
        analyzer.ko_options = KoreanRuleOptions()
        return out

    no_rules = (False, False, False, False)
    legacy = KoreanRuleOptions.legacy()
    if lang == "ko":
        configs = [
            ("1_base_lexicon_only", analyzer_base, no_rules, legacy),
            ("2_plus_domain_no_rules", analyzer_full, no_rules, legacy),
            ("3_plus_negation_v1", analyzer_full, (True, False, True, False), legacy),
            ("4_full_rules_v1", analyzer_full, (True, True, True, False), legacy),
            ("5_full_rules_v2", analyzer_full, (True, True, True, False), KoreanRuleOptions()),
        ]
        final_key, prev_rule_key = "5_full_rules_v2", "4_full_rules_v1"
    else:
        configs = [
            ("1_base_lexicon_only", analyzer_base, no_rules, None),
            ("2_plus_domain_no_rules", analyzer_full, no_rules, None),
            ("3_plus_negation", analyzer_full, (True, False, True, False), None),
            ("4_full_rules_sentence", analyzer_full, (True, True, True, False), None),
            ("5_plus_document_rules", analyzer_full, (True, True, True, True), None),
        ]
        final_key, prev_rule_key = "5_plus_document_rules", "4_full_rules_sentence"

    ablation: dict[str, dict[str, float]] = {}
    all_results: dict[str, list[Any]] = {}
    for name, analyzer, rules, ko_opt in configs:
        results = run(analyzer, rules, ko_opt)
        ablation[name] = _compute_cls_metrics(
            y_true, [r.binary_label for r in results], [r.label for r in results]
        )
        all_results[name] = results

    # 영어의 경우 참고용으로 VADER 내장 분석기 성능 추가
    if lang == "en":
        vader_res = [analyze_with_vader_builtin(t) for t in texts]
        ablation["6_ref_vader_builtin"] = _compute_cls_metrics(
            y_true,
            [r["binary_label"] for r in vader_res],
            [r["label"] for r in vader_res],
        )

    final_res = all_results[final_key]
    no_rule_res = all_results["2_plus_domain_no_rules"]
    final_pred = [r.binary_label for r in final_res]

    # 차이의 통계적 신뢰도: 규칙 없음 대비, 직전(1차/문장 단위) 규칙 대비
    significance = {
        "final_vs_no_rules": _paired_bootstrap_diff(y_true, final_pred, [r.binary_label for r in no_rule_res]),
        "final_vs_previous_rules": _paired_bootstrap_diff(
            y_true, final_pred, [r.binary_label for r in all_results[prev_rule_key]]
        ),
    }

    # 한국어 2차 규칙 항목별 기여: 항목 하나만 끈 정확도 (leave-one-out)
    refinement_ablation: dict[str, float] = {}
    if lang == "ko":
        full_opt = KoreanRuleOptions()
        for f in fields(KoreanRuleOptions):
            off_value: Any = 1.0 if f.name == "contrast_weight" else False
            res = run(analyzer_full, (True, True, True, False), replace(full_opt, **{f.name: off_value}))
            refinement_ablation[f"without_{f.name}"] = round(
                float(accuracy_score(y_true, [r.binary_label for r in res])), 4
            )

    # 부정어 또는 강조어가 실제 등장한 부분집합에서의 규칙 적용 전/후 비교
    neg_vocab = (KO_PRE_NEGATORS | KO_POST_NEGATORS) if lang == "ko" else EN_PRE_NEGATORS
    int_vocab = set(KO_INTENSIFIERS.keys()) if lang == "ko" else set(EN_INTENSIFIERS.keys())
    mod_indices = [
        idx for idx, toks in enumerate(token_lists) if any(t in neg_vocab or t in int_vocab for t in toks)
    ]
    modifier_subset: dict[str, Any] = {"count": len(mod_indices)}
    if mod_indices:
        y_sub = [y_true[i] for i in mod_indices]
        modifier_subset["before_rules"] = _compute_cls_metrics(
            y_sub, [no_rule_res[i].binary_label for i in mod_indices], [no_rule_res[i].label for i in mod_indices]
        )
        modifier_subset["after_rules"] = _compute_cls_metrics(
            y_sub, [final_res[i].binary_label for i in mod_indices], [final_res[i].label for i in mod_indices]
        )

    # 최종 규칙 기준 오분류 사례 수집 (최대 30건 저장, 리포트에는 10건+ 상세 분석)
    errors: list[dict[str, Any]] = []
    for idx, res in enumerate(final_res):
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
                    "decision_note": res.decision_note,
                    "matched_words": [
                        {
                            "word": m.word,
                            "base": m.base_score,
                            "final": m.final_score,
                            "negators": m.negators,
                            "intensifiers": [w for w, _ in m.intensifiers],
                            "notes": m.notes,
                        }
                        for m in res.matches[:8]
                    ],
                }
            )

    return {
        "language": lang,
        "sample_size": len(texts),
        "final_config": final_key,
        "ablation": ablation,
        "significance": significance,
        "refinement_leave_one_out": refinement_ablation,
        "modifier_subset": modifier_subset,
        "error_count": len(errors),
        "errors": errors[:30],
    }


def _plot_ie_metrics(ie_sets: dict[str, dict[str, Any]], out_path: Path) -> None:
    """패턴별 F1을 개발셋·1차 검증셋·2차 검증셋으로 나란히 비교한다."""
    _configure_matplotlib_font()
    names = list(ie_sets.keys())
    patterns = list(next(iter(ie_sets.values()))["per_pattern"].keys()) + ["overall"]
    colors = ["#2563EB", "#10B981", "#F59E0B"]

    x = np.arange(len(patterns))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for k, name in enumerate(names):
        res = ie_sets[name]
        vals = [res["per_pattern"][p]["f1"] for p in patterns[:-1]] + [res["overall_micro"]["f1"]]
        bars = ax.bar(x + (k - (len(names) - 1) / 2) * width, vals, width, label=name, color=colors[k % 3])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("F1")
    ax.set_title("정규표현식 정보 추출 패턴별 F1 (개발셋 vs 검증셋)")
    ax.set_xticks(x)
    ax.set_xticklabels([p.upper() for p in patterns])
    ax.set_ylim(0, 1.15)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sentiment_ablation(
    ko_res: dict[str, Any], en_res: dict[str, Any], out_path: Path
) -> None:
    _configure_matplotlib_font()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    ko_labels = ["KNU 기본", "+도메인 81어", "+부정어(1차)", "+강조어(1차 전체)", "2차 규칙 전체"]
    en_labels = ["VADER 기본", "+도메인 40어", "+부정어", "+강조어(문장 규칙)", "+문서 단위 규칙", "VADER 내장"]

    for ax, title, res, labels in [
        (axes[0], "한국어 감성 분석 (NSMC 500건)", ko_res, ko_labels),
        (axes[1], "영어 감성 분석 (movie_reviews 500건)", en_res, en_labels),
    ]:
        keys = list(res["ablation"].keys())
        acc = [res["ablation"][k]["accuracy"] for k in keys]
        f1 = [res["ablation"][k]["f1_macro"] for k in keys]
        x = np.arange(len(keys))
        w = 0.35
        b1 = ax.bar(x - w / 2, acc, w, label="Accuracy", color="#2563EB")
        b2 = ax.bar(x + w / 2, f1, w, label="Macro F1", color="#F59E0B")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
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


def _write_json(name: str, payload: Any) -> None:
    (OUTPUT_DIR / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _print_ie(title: str, res: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    for pat, m in res["per_pattern"].items():
        print(
            f"  {pat:7s} | P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
            f"(TP={m['tp']}, FP={m['fp']}, FN={m['fn']})"
        )
    om = res["overall_micro"]
    print(f"  OVERALL | P={om['precision']:.4f} R={om['recall']:.4f} F1={om['f1']:.4f}")


def _print_sentiment(title: str, res: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    for cfg, m in res["ablation"].items():
        print(
            f"  {cfg:24s} | Acc={m['accuracy']:.4f} MacroF1={m['f1_macro']:.4f} "
            f"BinF1={m['f1_binary']:.4f} Neutral={m['neutral_rate']:.3f} "
            f"AccNonNeutral={m['accuracy_non_neutral']:.4f} AccStrict={m['accuracy_strict']:.4f}"
        )
    for key, sig in res["significance"].items():
        print(
            f"  [{key}] diff={sig['diff']:+.4f} 95%CI=[{sig['ci95_low']:+.4f}, {sig['ci95_high']:+.4f}] "
            f"맞아짐={sig['fixed']} 틀어짐={sig['broken']}"
        )
    for key, acc in res["refinement_leave_one_out"].items():
        print(f"  {key:28s} Acc={acc:.4f}")
    sub = res["modifier_subset"]
    print(
        f"  [부정/강조어 포함 {sub['count']}건] 전 Acc={sub['before_rules']['accuracy']:.4f} -> "
        f"후 Acc={sub['after_rules']['accuracy']:.4f}"
    )


def run_full_evaluation(n_sentiment: int = 500, include_bonus: bool = True) -> dict[str, Any]:
    """정보 추출, 한·영 감성 분석, 보너스 과제 평가를 수행하고 결과를 outputs/에 저장한다."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] 정보 추출 평가 중 (개발셋 60 + 1차 검증셋 15 + 2차 검증셋 25문장)...")
    ie_result = evaluate_information_extraction()
    ie_holdout = evaluate_information_extraction(load_ie_holdout_sentences())
    ie_holdout2 = evaluate_information_extraction(load_ie_holdout2_sentences())

    print(f"[2/5] 한국어 감성 분석 평가 중 (NSMC {n_sentiment}건)...")
    nsmc = load_nsmc_sample(n_total=n_sentiment, seed=42)
    ko_result = _evaluate_sentiment_for_lang(
        "ko", nsmc["document"].tolist(), nsmc["label"].tolist(), nsmc["id"].tolist()
    )

    print(f"[3/5] 영어 감성 분석 평가 중 (movie_reviews {n_sentiment}건)...")
    en_df = load_en_movie_reviews_sample(n_total=n_sentiment, seed=42)
    en_result = _evaluate_sentiment_for_lang(
        "en", en_df["document"].tolist(), en_df["label"].tolist(), en_df["id"].tolist()
    )

    _write_json("ie_evaluation.json", ie_result)
    _write_json("ie_holdout_evaluation.json", ie_holdout)
    _write_json("ie_holdout2_evaluation.json", ie_holdout2)
    _write_json("sentiment_ko_errors.json", ko_result["errors"])
    _write_json("sentiment_en_errors.json", en_result["errors"])

    holdout_keys = {"failures", "normal_only_per_pattern", "normal_only_micro"}
    summary: dict[str, Any] = {
        "ie": {k: v for k, v in ie_result.items() if k != "failures"},
        "ie_holdout": {k: v for k, v in ie_holdout.items() if k not in holdout_keys},
        "ie_holdout2": {k: v for k, v in ie_holdout2.items() if k not in holdout_keys},
        "sentiment_ko": {k: v for k, v in ko_result.items() if k != "errors"},
        "sentiment_en": {k: v for k, v in en_result.items() if k != "errors"},
    }

    _plot_ie_metrics(
        {"개발셋 60문장": ie_result, "1차 검증셋 15문장": ie_holdout, "2차 검증셋 25문장(고정)": ie_holdout2},
        OUTPUT_DIR / "ie_metrics.png",
    )
    _plot_sentiment_ablation(ko_result, en_result, OUTPUT_DIR / "sentiment_ablation.png")

    if include_bonus:
        from src.aspect import evaluate_aspect
        from src.compare_tfidf import plot_rule_vs_tfidf, run_rule_vs_tfidf
        from src.privacy import evaluate_pii

        print("[4/5] 보너스: 개인정보 마스킹 및 Aspect 감성 분석 평가 중...")
        pii = evaluate_pii()
        aspect = evaluate_aspect()
        _write_json("pii_evaluation.json", pii)
        _write_json("aspect_evaluation.json", aspect)
        summary["bonus_pii"] = {k: v for k, v in pii.items() if k != "failures"}
        summary["bonus_aspect"] = {k: v for k, v in aspect.items() if k != "failures"}

        print("[5/5] 보너스: 규칙 vs TF-IDF 학습 데이터 크기별 비교 중 (시드 5개)...")
        rvt = run_rule_vs_tfidf(n_eval=n_sentiment)
        _configure_matplotlib_font()
        plot_rule_vs_tfidf(rvt, OUTPUT_DIR / "rule_vs_tfidf.png")
        _write_json("rule_vs_tfidf.json", rvt)
        summary["bonus_rule_vs_tfidf"] = rvt

    _write_json("evaluation_summary.json", summary)

    _print_ie("정보 추출 개발셋 (60문장)", ie_result)
    _print_ie("정보 추출 1차 검증셋 (15문장, 2차 정규식 개선에 사용)", ie_holdout)
    _print_ie("정보 추출 2차 검증셋 (25문장, 개선 전에 작성·고정)", ie_holdout2)
    _print_sentiment(f"한국어 감성 분석 Ablation (NSMC {n_sentiment}건)", ko_result)
    _print_sentiment(f"영어 감성 분석 Ablation (movie_reviews {n_sentiment}건)", en_result)
    if include_bonus:
        print(f"\n=== 보너스: 개인정보 === {summary['bonus_pii']['overall_micro']}")
        print(f"=== 보너스: Aspect === {summary['bonus_aspect']}")
        for lang in ("ko", "en"):
            res = summary["bonus_rule_vs_tfidf"][lang]
            print(f"=== 보너스: 규칙 vs TF-IDF ({lang}) === 규칙 Acc={res['rule_based']['accuracy']:.4f}")
            for size, models in res["by_size"].items():
                print("   ", size, {m: (v["accuracy_mean"], v["accuracy_std"]) for m, v in models.items()})

    return summary


if __name__ == "__main__":
    import sys

    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))
    run_full_evaluation()
