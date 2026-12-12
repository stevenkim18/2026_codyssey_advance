"""정량 평가: 20장 성공률, 파라미터 그리드(딜레마), 규칙 추가 실험, 실패 사례.

성공 기준
    검출한 네 꼭짓점과 정답 꼭짓점의 평균 거리 ≤ 이미지 대각선의 2.5%.
    (1448×1086 사진이면 약 45px. 기준은 결과를 보기 전에 정했고, 1%·5%·10%에서의 결과도 함께 낸다.)
    img20(콜라주)은 정답 8장 중 하나와 맞으면 성공이다.
부분 성공
    꼭짓점 기준은 넘었지만, 화면 안에서 검출 영역과 정답 영역의 IoU ≥ 0.9인 경우.
    꼭짓점이 프레임 밖에 있는 사진에서 보이는 부분은 맞게 잡았는지 본다. (프레임 밖 꼭짓점을 화면 경계로
    잘라 내도 4장(img03, 04, 09, 13)은 2.5% 안에 들지만, img01, 10, 16은 완벽히 잡아도 기준을 넘는다.)

실행: uv run python main.py --mode evaluate  (약 30초, outputs/eval/)
      uv run python main.py --mode evaluate --no-grid  (빠른 확인용, outputs/eval/quick/ 에 따로 저장)
"""

import csv
import json
from dataclasses import replace
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from src.geometry import output_size
from src.io_utils import (
    OUTPUT_DIR,
    image_path,
    imread,
    imwrite,
    load_ground_truth,
    load_metadata,
)
from src.pipeline import Params, draw_contours, scan
from src.plotting import FAIL, GROUP_COLORS, MUTED, SUCCESS, apply_style, save_figure

EVAL_DIR = OUTPUT_DIR / "eval"
CASE_DIR = OUTPUT_DIR / "cases"  # 사진에서 나온 이미지라 저장소에 올리지 않는다
SUCCESS_THRESHOLD = 0.025
PARTIAL_IOU = 0.9
THRESHOLDS = (0.01, 0.025, 0.05, 0.10)
GROUPS = ["easy", "shadow", "tilted", "complex"]

BLURS = [1, 3, 5, 7, 9, 13]
LOWS = [10, 20, 30, 50, 75, 100, 150]
HIGHS = [30, 50, 75, 100, 150, 200, 250]

RULES = {
    "base": {},
    "+R6 auto Canny": {"auto_canny": True},
    "+R7 border frame": {"border_frame": True},
    "+R8 convex hull": {"hull_fallback": True},
    "+R9 full image": {"full_image_fallback": True},
    "all rules": {"auto_canny": True, "border_frame": True, "hull_fallback": True, "full_image_fallback": True},
}

_IMAGES: dict[str, np.ndarray] = {}


def images() -> dict[str, np.ndarray]:
    if not _IMAGES:
        for meta in load_metadata():
            _IMAGES[meta["id"]] = imread(image_path(meta))
    return _IMAGES


# ---------- 오차 ----------

def corner_error(pred: np.ndarray, gt_quads: list, diag: float) -> tuple[float, int, int]:
    """정답 사각형마다 시작 꼭짓점을 돌려 맞춘 평균 꼭짓점 거리의 최솟값 / 대각선.

    (오차, 정답 번호, 회전 k)를 돌려준다. pred[j]가 정답의 (j + k) % 4번 꼭짓점과 짝지어졌다는 뜻이다.
    """
    pred = np.asarray(pred, float)
    best, best_i, best_k = float("inf"), -1, 0
    for i, quad in enumerate(gt_quads):
        q = np.asarray(quad, float)
        for k in range(4):
            err = float(np.linalg.norm(pred - np.roll(q, -k, axis=0), axis=1).mean())
            if err < best:
                best, best_i, best_k = err, i, k
    return best / diag, best_i, best_k


def aspect_error(pred: np.ndarray, gt: np.ndarray, k: int = 0) -> float:
    """펼친 결과의 가로/세로 비가 정답으로 펼쳤을 때와 얼마나 다른가 (0.07 = 7%).

    k는 corner_error가 찾은 꼭짓점 대응이다. 홀수면 가로와 세로가 뒤바뀌므로 정답도 같은 순서로 돌려 비교한다.
    """
    pw, ph = output_size(pred)
    gw, gh = output_size(np.roll(np.asarray(gt, float), -k, axis=0))
    return abs((pw / ph) / (gw / gh) - 1)


def region_iou(pred: np.ndarray, gt_quads: list, shape: tuple[int, ...], scale: float = 0.25) -> float:
    """화면 안에서 검출 사각형과 (가장 많이 겹치는) 정답 사각형의 IoU. 래스터화해서 계산한다."""
    h, w = round(shape[0] * scale), round(shape[1] * scale)

    def mask(quad):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(quad, float) * scale).astype(np.int32)], 1)
        return m.astype(bool)

    p = mask(pred)
    best = 0.0
    for quad in gt_quads:
        g = mask(quad)
        union = (p | g).sum()
        if union:
            best = max(best, float((p & g).sum() / union))
    return best


def evaluate(params: Params) -> list[dict]:
    gt = load_ground_truth()
    meta = load_metadata()
    rows = []
    for m in meta:
        img = images()[m["id"]]
        h, w = img.shape[:2]
        res = scan(img, params, warp=False)
        row = {
            "id": m["id"],
            "group": m["group"],
            "tags": ";".join(m["tags"]),
            "found": res.found,
            "rule": res.detection.rule,
            "error": float("nan"),
            "iou": float("nan"),
            "aspect_error": float("nan"),
            "success": False,
            "reason": res.detection.reason,
            "canny_used": f"{res.canny_used[0]}/{res.canny_used[1]}",
        }
        if res.found:
            err, gi, k = corner_error(res.quad, gt[m["id"]]["quads"], float(np.hypot(h, w)))
            row["error"] = err
            row["aspect_error"] = aspect_error(res.quad, gt[m["id"]]["quads"][gi], k)
            row["success"] = err <= SUCCESS_THRESHOLD
            row["iou"] = region_iou(res.quad, gt[m["id"]]["quads"], img.shape)
        if row["success"]:
            row["status"] = "success"
        elif row["found"] and row["iou"] >= PARTIAL_IOU:
            row["status"] = "partial"
        else:
            row["status"] = "wrong_quad" if row["found"] else "not_found"
        rows.append(row)
    return rows


def group_table(rows: list[dict]) -> list[dict]:
    out = []
    for g in GROUPS + ["all"]:
        sub = [r for r in rows if g == "all" or r["group"] == g]
        n, s = len(sub), sum(r["success"] for r in sub)
        partial = sum(r["status"] == "partial" for r in sub)
        out.append({"group": g, "tests": n, "success": s, "fail": n - s, "rate": s / n if n else 0.0,
                    "partial": partial})
    return out


TAG_GROUPS = {  # 조건(조명/각도/배경/문서 상태)별 보조 표
    "조명: 그림자·저조도": ["그림자", "얼룩그림자", "저조도"],
    "조명: 반사": ["반사"],
    "각도: 원근·회전": ["원근", "회전"],
    "배경: 패턴·주변물체": ["패턴배경", "주변물체", "결있는배경"],
    "문서: 구겨짐": ["구겨짐"],
    "문서: 가림·클립": ["손가림", "물체가림", "클립"],
    "촬영: 프레임잘림": ["프레임잘림"],
    "촬영: 문서가 화면 가득": ["프레임가득"],
}


def tag_table(rows: list[dict]) -> list[dict]:
    out = []
    for name, tags in TAG_GROUPS.items():
        sub = [r for r in rows if set(r["tags"].split(";")) & set(tags)]
        s = sum(r["success"] for r in sub)
        out.append({"condition": name, "tests": len(sub), "success": s, "rate": s / len(sub) if sub else 0.0,
                    "ids": ", ".join(r["id"] for r in sub)})
    return out


def threshold_table(rows: list[dict]) -> list[dict]:
    errs = [r["error"] for r in rows]
    return [{"threshold": t, "success": sum(e <= t for e in errs if not np.isnan(e))} for t in THRESHOLDS]


# ---------- 그리드 ----------

def grid_combos() -> list[tuple[int, int, int]]:
    return [(b, lo, hi) for b, lo, hi in product(BLURS, LOWS, HIGHS) if hi > lo]


def run_grid(base: Params) -> list[dict]:
    gt = load_ground_truth()
    meta = load_metadata()
    out = []
    for b, lo, hi in grid_combos():
        p = replace(base, blur_ksize=b, canny_low=lo, canny_high=hi)
        for m in meta:
            img = images()[m["id"]]
            res = scan(img, p, warp=False)
            err = float("nan")
            if res.found:
                err, _, _ = corner_error(res.quad, gt[m["id"]]["quads"], float(np.hypot(*img.shape[:2])))
            out.append({"blur": b, "low": lo, "high": hi, "id": m["id"], "group": m["group"],
                        "error": err, "success": bool(res.found and err <= SUCCESS_THRESHOLD)})
    return out


def grid_summary(grid: list[dict]) -> dict:
    combos = grid_combos()
    ids = [m["id"] for m in load_metadata()]
    succ = {(r["blur"], r["low"], r["high"], r["id"]): r["success"] for r in grid}
    errs = {(r["blur"], r["low"], r["high"], r["id"]): r["error"] for r in grid}
    count = {c: sum(succ[(*c, i)] for i in ids) for c in combos}

    def mean_err(c):
        e = [errs[(*c, i)] for i in ids if succ[(*c, i)]]
        return float(np.mean(e)) if e else float("inf")

    best = max(combos, key=lambda c: (count[c], -mean_err(c)))
    per_image = {i: [c for c in combos if succ[(*c, i)]] for i in ids}
    oracle = [i for i in ids if per_image[i]]
    # 두 이미지의 성공 영역이 겹치지 않는 쌍: "A의 최적이 B에서는 실패"
    disjoint = []
    for a in ids:
        for b in ids:
            if a < b and per_image[a] and per_image[b] and not set(per_image[a]) & set(per_image[b]):
                disjoint.append((a, b, min(len(per_image[a]), len(per_image[b])), len(per_image[a]) + len(per_image[b])))
    disjoint.sort(key=lambda t: (-t[2], -t[3]))  # 두 성공 영역이 모두 넓은 쌍을 먼저
    return {
        "n_combos": len(combos),
        "best": {"blur": best[0], "low": best[1], "high": best[2], "success": count[best]},
        "max_success": count[best],
        "oracle_success": len(oracle),
        "never_success": [i for i in ids if not per_image[i]],
        "combos_per_image": {i: len(per_image[i]) for i in ids},
        "best_combo_per_image": {
            i: (min(per_image[i], key=lambda c: errs[(*c, i)]) if per_image[i] else None) for i in ids
        },
        "disjoint_pairs": [(a, b) for a, b, *_ in disjoint],
        "count": {f"{c[0]}/{c[1]}/{c[2]}": count[c] for c in combos},
    }


# ---------- 그래프 ----------

def plot_grid_heatmap(summary: dict, path: Path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    vmax = summary["max_success"]
    best = summary["best"]
    for ax, b in zip(axes.ravel(), BLURS):
        mat = np.full((len(LOWS), len(HIGHS)), np.nan)
        for i, lo in enumerate(LOWS):
            for j, hi in enumerate(HIGHS):
                key = f"{b}/{lo}/{hi}"
                if key in summary["count"]:
                    mat[i, j] = summary["count"][key]
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(LOWS)):
            for j in range(len(HIGHS)):
                if not np.isnan(mat[i, j]):
                    is_best = (b, LOWS[i], HIGHS[j]) == (best["blur"], best["low"], best["high"])
                    ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=8,
                            color="white" if mat[i, j] > vmax * 0.6 else "black",
                            fontweight="bold" if is_best else "normal")
                    if is_best:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=FAIL, lw=2))
        ax.set_xticks(range(len(HIGHS)), HIGHS)
        ax.set_yticks(range(len(LOWS)), LOWS)
        ax.set_xlabel("Canny high")
        ax.set_ylabel("Canny low")
        ax.set_title(f"blur {b}")
        ax.grid(False)
    fig.suptitle(f"Images detected correctly (of 20) per parameter set — best {best['success']}/20 "
                 f"(red box), any-parameter oracle {summary['oracle_success']}/20",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, path)


def plot_param_matrix(grid: list[dict], summary: dict, path: Path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    meta = load_metadata()
    ids = [m["id"] for m in sorted(meta, key=lambda m: (GROUPS.index(m["group"]), m["id"]))]
    combos = sorted(grid_combos(), key=lambda c: -summary["count"][f"{c[0]}/{c[1]}/{c[2]}"])
    succ = {(r["blur"], r["low"], r["high"], r["id"]): r["success"] for r in grid}
    mat = np.array([[succ[(*c, i)] for c in combos] for i in ids], float)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.imshow(mat, cmap=ListedColormap(["#f3d6d6", SUCCESS]), aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(ids)), [f"{i} ({m['group']})" for i in ids for m in meta if m["id"] == i])
    for t, i in zip(ax.get_yticklabels(), ids):
        t.set_color(GROUP_COLORS[next(m["group"] for m in meta if m["id"] == i)])
    ax.set_xticks([])
    ax.set_xlabel(f"{len(combos)} parameter sets (blur, Canny low, Canny high), sorted by total successes →")
    ax.set_title("Which parameter sets work for which image (green = correct corners). No column is all green.")
    ax.grid(False)
    return save_figure(fig, path)


def plot_dilemma_pair(grid: list[dict], a: str, b: str, path: Path):
    """두 이미지의 성공 영역을 블러별로 겹쳐 보여준다."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    succ = {(r["blur"], r["low"], r["high"], r["id"]): r["success"] for r in grid}
    fig, axes = plt.subplots(1, len(BLURS), figsize=(15, 3.3), sharey=True)
    cmap = ListedColormap(["#ffffff", GROUP_COLORS["easy"], GROUP_COLORS["shadow"], "#444444"])
    for ax, bl in zip(axes, BLURS):
        mat = np.full((len(LOWS), len(HIGHS)), np.nan)
        for i, lo in enumerate(LOWS):
            for j, hi in enumerate(HIGHS):
                if hi > lo:
                    mat[i, j] = succ[(bl, lo, hi, a)] * 1 + succ[(bl, lo, hi, b)] * 2
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=3, aspect="auto")
        ax.set_xticks(range(len(HIGHS)), HIGHS, rotation=90)
        ax.set_yticks(range(len(LOWS)), LOWS)
        ax.set_title(f"blur {bl}")
        ax.set_xlabel("Canny high")
        ax.grid(False)
    axes[0].set_ylabel("Canny low")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GROUP_COLORS["easy"], GROUP_COLORS["shadow"], "#444444")]
    fig.legend(handles, [f"only {a} correct", f"only {b} correct", "both"], loc="upper right", ncol=3)
    fig.suptitle(f"Parameter dilemma: success regions of {a} and {b}", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", y=1.04)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_errors(rows: list[dict], path: Path, title: str):
    import matplotlib.pyplot as plt

    order = sorted(rows, key=lambda r: (GROUPS.index(r["group"]), r["id"]))
    fig, ax = plt.subplots(figsize=(12, 3.8))
    xs = np.arange(len(order))
    for x, r in zip(xs, order):
        if r["found"]:
            ax.bar(x, min(r["error"], 0.2), color=SUCCESS if r["success"] else FAIL)
        else:
            ax.text(x, 0.004, "not\nfound", ha="center", fontsize=7, color=FAIL)
    ax.axhline(SUCCESS_THRESHOLD, color=MUTED, linestyle="--", linewidth=1)
    ax.text(len(order) - 0.5, SUCCESS_THRESHOLD + 0.004, "success ≤ 2.5% of diagonal", ha="right", fontsize=8,
            color=MUTED)
    ax.set_xticks(xs, [r["id"] for r in order], rotation=60)
    for t, r in zip(ax.get_xticklabels(), order):
        t.set_color(GROUP_COLORS[r["group"]])
    ax.set_ylim(0, 0.2)
    ax.set_ylabel("mean corner error / diagonal")
    ax.set_title(title)
    return save_figure(fig, path)


def plot_rules(ablation: dict[str, list[dict]], path: Path):
    import matplotlib.pyplot as plt

    names = list(ablation)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    width = 0.8 / len(GROUPS)
    for k, g in enumerate(GROUPS):
        vals = [sum(r["success"] for r in ablation[n] if r["group"] == g) for n in names]
        ax.bar(np.arange(len(names)) + (k - 1.5) * width, vals, width, color=GROUP_COLORS[g], label=g)
    totals = [sum(r["success"] for r in ablation[n]) for n in names]
    for x, t in enumerate(totals):
        ax.text(x, 5.2, f"{t}/20", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, 5.8)
    ax.set_ylabel("correct (of 5 per group)")
    ax.set_title("Adding hand-written rules on top of the best global parameters")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12))
    return save_figure(fig, path)


# ---------- 실패 사례 이미지 (로컬 전용) ----------

def save_case(img_id: str, params: Params, label: str) -> Path:
    gt = load_ground_truth()
    img = images()[img_id]
    res = scan(img, params, warp=False)
    vis = draw_contours(res)
    for quad in gt[img_id]["quads"]:
        cv2.polylines(vis, [np.round(quad).astype(np.int32)], True, (0, 220, 255), 2)
    edges = cv2.cvtColor(cv2.resize(res.edges, (vis.shape[1], vis.shape[0])), cv2.COLOR_GRAY2BGR)
    panel = np.hstack([vis, edges])
    cv2.putText(panel, f"{img_id} {label}: {res.detection.rule or 'not found'}", (20, panel.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    path = CASE_DIR / f"{img_id}_{label}.jpg"
    imwrite(path, cv2.resize(panel, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    return path


# ---------- 실패 사례 파라미터 조정 기록 ----------

CASE_SWEEP_IDS = ["img07", "img13", "img14", "img15", "img17", "img18"]
CASE_SWEEP_PARAMS = [(5, 50, 150), (7, 10, 30), (1, 20, 60), (9, 30, 90), (13, 30, 50), (5, 100, 200), (3, 150, 250)]


def case_sweeps() -> list[dict]:
    """실패 사례마다 파라미터를 바꿔 가며 무엇이 달라지는지 기록한다 (보고서의 '시도한 조정')."""
    gt = load_ground_truth()
    out = []
    for i in CASE_SWEEP_IDS:
        img = images()[i]
        diag = float(np.hypot(*img.shape[:2]))
        for b, lo, hi in CASE_SWEEP_PARAMS:
            r = scan(img, Params(blur_ksize=b, canny_low=lo, canny_high=hi), warp=False)
            err = corner_error(r.quad, gt[i]["quads"], diag)[0] if r.found else float("nan")
            out.append({"id": i, "params": f"blur {b}, {lo}/{hi}", "edge_ratio": float((r.edges > 0).mean()),
                        "error": err, "success": bool(r.found and err <= SUCCESS_THRESHOLD),
                        "reason": r.detection.reason})
    return out


# ---------- 저장 ----------

def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def md_table(rows: list[dict], cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt.get(c, str)(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def run(with_grid: bool = True) -> dict:
    """with_grid=False(빠른 확인)는 그리드 최적값이 없으므로 결과를 outputs/eval/quick/에 따로 쓴다.
    보고서가 인용하는 outputs/eval/의 파일을 덮어쓰지 않기 위해서다."""
    apply_style()
    out = EVAL_DIR if with_grid else EVAL_DIR / "quick"
    out.mkdir(parents=True, exist_ok=True)
    pct = lambda v: f"{v:.0%}"
    pct1 = lambda v: f"{v:.1%}"
    err = lambda v: "-" if np.isnan(v) else f"{v:.3f}"
    report = {}

    default = Params()
    default_rows = evaluate(default)
    write_csv(default_rows, out / "results_default.csv")
    report["default"] = {"params": "blur 5, Canny 50/150", "table": group_table(default_rows)}

    if with_grid:
        grid = run_grid(default)
        write_csv(grid, out / "grid.csv")
        gs = grid_summary(grid)
        (out / "grid_summary.json").write_text(json.dumps({k: v for k, v in gs.items() if k != "count"},
                                                               ensure_ascii=False, indent=2))
        b = gs["best"]
        tuned = replace(default, blur_ksize=b["blur"], canny_low=b["low"], canny_high=b["high"])
        plot_grid_heatmap(gs, out / "grid_heatmap.png")
        plot_param_matrix(grid, gs, out / "param_matrix.png")
        if gs["disjoint_pairs"]:
            a, bb = gs["disjoint_pairs"][0]
            plot_dilemma_pair(grid, a, bb, out / "dilemma_pair.png")
        report["grid"] = {k: v for k, v in gs.items() if k != "count"}
    else:
        tuned = default

    tuned_rows = evaluate(tuned)
    write_csv(tuned_rows, out / "results_tuned.csv")
    plot_errors(default_rows, out / "errors_default.png", "Corner error with textbook parameters (blur 5, Canny 50/150)")
    plot_errors(tuned_rows, out / "errors_tuned.png",
                f"Corner error with best global parameters (blur {tuned.blur_ksize}, "
                f"Canny {tuned.canny_low}/{tuned.canny_high})")

    ablation = {name: evaluate(replace(tuned, **flags)) for name, flags in RULES.items()}
    for name, rows in ablation.items():
        write_csv(rows, out / f"rules_{name.split()[0].strip('+').lower().replace(' ', '_')}.csv")
    plot_rules(ablation, out / "rules_ablation.png")
    base_ok = {r["id"] for r in ablation["base"] if r["success"]}
    flips = {}
    for name, rows in ablation.items():
        ok = {r["id"] for r in rows if r["success"]}
        flips[name] = {"total": len(ok), "fixed": sorted(ok - base_ok), "broken": sorted(base_ok - ok),
                       "partial": sum(r["status"] == "partial" for r in rows),
                       "not_found": sum(r["status"] == "not_found" for r in rows),
                       "wrong_quad": sum(r["status"] == "wrong_quad" for r in rows)}

    report["tuned"] = {"params": f"blur {tuned.blur_ksize}, Canny {tuned.canny_low}/{tuned.canny_high}",
                       "table": group_table(tuned_rows), "tags": tag_table(tuned_rows),
                       "thresholds": threshold_table(tuned_rows)}
    report["rules"] = flips

    # 실패 사례 이미지 (outputs/cases/, 저장소 제외)
    for r in tuned_rows:
        if not r["success"]:
            save_case(r["id"], tuned, "tuned")

    lines = [
        "# 평가 결과 (자동 생성: uv run python main.py --mode evaluate)",
        "",
        (
            f"성공 기준: 평균 꼭짓점 오차 ≤ 대각선의 {SUCCESS_THRESHOLD:.1%}. "
            f"부분 성공(partial): 실패 중 화면 안 영역 IoU ≥ {PARTIAL_IOU}"
        ),
        "",
        f"## 교과서 파라미터 ({report['default']['params']})",
        "",
        md_table(report["default"]["table"], ["group", "tests", "success", "fail", "rate", "partial"], {"rate": pct}),
        "",
        (f"## 그리드 최적 단일 파라미터 ({report['tuned']['params']})" if with_grid
         else f"## 그리드 생략: 기본 파라미터 ({report['tuned']['params']})"),
        "",
        md_table(report["tuned"]["table"], ["group", "tests", "success", "fail", "rate", "partial"], {"rate": pct}),
        "",
        "### 조건(태그)별",
        "",
        md_table(report["tuned"]["tags"], ["condition", "tests", "success", "rate", "ids"], {"rate": pct}),
        "",
        "### 성공 기준을 바꾸면",
        "",
        md_table(report["tuned"]["thresholds"], ["threshold", "success"], {"threshold": pct1}),
        "",
        "### 이미지별",
        "",
        md_table(tuned_rows, ["id", "group", "status", "error", "iou", "aspect_error", "rule", "reason"],
                 {"error": err, "iou": err, "aspect_error": err}),
        "",
        "## 규칙 추가 실험 (" + ("그리드 최적 파라미터" if with_grid else "기본 파라미터") + " 위에)",
        "",
        md_table([{"config": k, **v} for k, v in flips.items()],
                 ["config", "total", "fixed", "broken", "partial", "not_found", "wrong_quad"],
                 {"fixed": lambda v: ", ".join(v) or "-", "broken": lambda v: ", ".join(v) or "-"}),
        "",
    ]
    if with_grid:
        g = report["grid"]
        lines += [
            "## 파라미터 그리드",
            "",
            f"- 조합 {g['n_combos']}개 (blur {BLURS} × low {LOWS} × high {HIGHS}, high > low)",
            f"- 단일 조합 최대 성공: {g['max_success']}/20 → {g['best']}",
            f"- 이미지마다 다른 조합을 허용할 때(오라클): {g['oracle_success']}/20",
            f"- 어떤 조합으로도 실패: {', '.join(g['never_success']) or '-'}",
            f"- 성공 영역이 완전히 겹치지 않는 이미지 쌍 {len(g['disjoint_pairs'])}개, 예: {g['disjoint_pairs'][:8]}",
            "",
            md_table([{"id": i, "combos": n, "best": g["best_combo_per_image"][i]}
                      for i, n in g["combos_per_image"].items()], ["id", "combos", "best"]),
            "",
        ]
    sweeps = case_sweeps()
    write_csv(sweeps, out / "case_sweeps.csv")
    lines += [
        "## 실패 사례별 파라미터 조정",
        "",
        md_table(sweeps, ["id", "params", "edge_ratio", "error", "success", "reason"],
                 {"edge_ratio": pct, "error": err}),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    run()
