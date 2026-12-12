"""이미지 탐색적 분석: 밝기 히스토그램, 그룹 비교, 문서 경계의 그래디언트 세기.

핵심 질문: 왜 어두운(또는 대비가 낮은) 이미지에서 엣지 검출이 어려운가?
Canny는 Sobel 그래디언트 크기(|gx|+|gy|)를 고정 임계값과 비교한다. 밝기 분포가 좁아지면
문서 경계의 그래디언트도 같은 비율로 작아져 임계값 아래로 떨어진다.

실행: uv run python -m src.eda  (프로젝트 폴더에서)
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from src.io_utils import (
    OUTPUT_DIR,
    image_path,
    imread,
    load_ground_truth,
    load_metadata,
)
from src.pipeline import Params, scan
from src.plotting import GROUP_COLORS, GROUP_LABELS, MUTED, apply_style, save_figure
from src.preprocess import gaussian_blur, resize_max_side, to_gray

EDA_DIR = OUTPUT_DIR / "eda"
WORK_SIDE = Params().work_max_side
DARK, BRIGHT = 64, 200


def gradient_magnitude(gray: np.ndarray, blur: int = 5) -> np.ndarray:
    """Canny가 쓰는 것과 같은 L1 그래디언트 크기: 블러 → Sobel 3×3 → |gx| + |gy|."""
    g = gaussian_blur(gray, blur).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.abs(gx) + np.abs(gy)


def boundary_points(quads: list, shape: tuple[int, ...], scale: float, step: float = 2.0) -> np.ndarray:
    """정답 사각형의 변을 따라 step 간격으로 점을 찍고, 이미지 안의 점만 남긴다 (검출 해상도 좌표)."""
    h, w = shape[:2]
    pts = []
    for quad in quads:
        q = np.asarray(quad, float) * scale
        for a, b in zip(q, np.roll(q, -1, axis=0)):
            n = max(2, int(np.linalg.norm(b - a) / step))
            pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    pts = np.concatenate(pts)
    inside = (pts[:, 0] >= 2) & (pts[:, 0] < w - 2) & (pts[:, 1] >= 2) & (pts[:, 1] < h - 2)
    return pts[inside]


def boundary_gradient(grad: np.ndarray, pts: np.ndarray, radius: int = 3) -> np.ndarray:
    """경계 점마다 반경 radius 안의 최대 그래디언트 (정답 좌표의 몇 px 오차를 흡수)."""
    k = 2 * radius + 1
    local_max = cv2.dilate(grad, np.ones((k, k), np.uint8))
    idx = np.round(pts).astype(int)
    return local_max[idx[:, 1], idx[:, 0]]


def boundary_contrast(gray: np.ndarray, quads: list, scale: float, band: int = 15) -> float:
    """경계 바로 안쪽 띠의 평균 밝기 - 바로 바깥 띠의 평균 밝기. 0에 가까울수록 문서와 배경이 구분되지 않는다."""
    mask = np.zeros(gray.shape, np.uint8)
    for quad in quads:
        cv2.fillPoly(mask, [np.round(np.asarray(quad) * scale).astype(np.int32)], 255)
    kernel = np.ones((band, band), np.uint8)
    inner = (mask > 0) & (cv2.erode(mask, kernel) == 0)
    outer = (cv2.dilate(mask, kernel) > 0) & (mask == 0)
    if not inner.any() or not outer.any():
        return float("nan")  # img17처럼 바깥 띠가 없는 경우
    return float(gray[inner].mean() - gray[outer].mean())


def image_stats(img: np.ndarray, quads: list) -> dict:
    small, scale = resize_max_side(img, WORK_SIDE)
    gray = to_gray(small)
    grad = gradient_magnitude(gray)
    p5, p50, p95 = np.percentile(gray, [5, 50, 95])
    bg = boundary_gradient(grad, boundary_points(quads, gray.shape, scale))
    p = Params()
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "p5": float(p5),
        "median": float(p50),
        "p95": float(p95),
        "dynamic_range": float(p95 - p5),
        "dark_ratio": float((gray < DARK).mean()),
        "bright_ratio": float((gray >= BRIGHT).mean()),
        "grad_p90": float(np.percentile(grad, 90)),
        "boundary_grad_median": float(np.median(bg)) if bg.size else float("nan"),
        "boundary_above_high": float((bg >= p.canny_high).mean()) if bg.size else float("nan"),
        "boundary_above_low": float((bg >= p.canny_low).mean()) if bg.size else float("nan"),
        "boundary_contrast": boundary_contrast(gray, quads, scale),
    }


def histogram(img: np.ndarray) -> np.ndarray:
    """256칸 밝기 히스토그램을 확률(합 1)로 정규화한다."""
    gray = to_gray(resize_max_side(img, WORK_SIDE)[0])
    h = np.bincount(gray.ravel(), minlength=256).astype(float)
    return h / h.sum()


def collect() -> tuple[list[dict], dict[str, np.ndarray]]:
    gt = load_ground_truth()
    rows, hists = [], {}
    for meta in load_metadata():
        img = imread(image_path(meta))
        stats = image_stats(img, gt[meta["id"]]["quads"])
        rows.append({"id": meta["id"], "group": meta["group"], "tags": ";".join(meta["tags"]), **stats})
        hists[meta["id"]] = histogram(img)
    return rows, hists


def save_stats_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


# ---------- 그래프 ----------

def plot_histogram_grid(rows, hists, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 5, figsize=(13, 8.5), sharex=True)
    order = sorted(rows, key=lambda r: (list(GROUP_COLORS).index(r["group"]), r["id"]))
    for ax, r in zip(axes.ravel(), order):
        color = GROUP_COLORS[r["group"]]
        ax.fill_between(range(256), hists[r["id"]], color=color, alpha=0.35, linewidth=0)
        ax.plot(hists[r["id"]], color=color, linewidth=1.2)
        ax.axvline(r["mean"], color=MUTED, linewidth=0.8, linestyle="--")
        ax.set_title(f"{r['id']}  mean {r['mean']:.0f} / std {r['std']:.0f}", fontsize=8.5)
        ax.set_yticks([])
        ax.set_xlim(0, 255)
    for g in GROUP_COLORS:
        axes[0, 0].plot([], [], color=GROUP_COLORS[g], label=GROUP_LABELS[g])
    fig.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Grayscale histograms (rows = condition group, dashed = mean)", x=0.01, ha="left", y=1.05,
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, path)


def plot_easy_vs_hard(rows, hists, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    easy = np.array([hists[r["id"]] for r in rows if r["group"] == "easy"])
    hard = np.array([hists[r["id"]] for r in rows if r["group"] != "easy"])
    for arr, label, color in ((easy, "easy (5)", GROUP_COLORS["easy"]), (hard, "hard (15)", GROUP_COLORS["shadow"])):
        m = arr.mean(axis=0)
        axes[0].plot(m, color=color, label=label)
        axes[0].fill_between(range(256), arr.min(axis=0), arr.max(axis=0), color=color, alpha=0.12, linewidth=0)
        axes[1].plot(np.cumsum(m), color=color, label=label)
    axes[0].set_ylim(0, 0.045)  # img17(흰 종이가 화면 전체)의 0.35 봉우리는 잘라서 나머지 모양이 보이게 한다
    axes[0].set_title("Mean histogram (band = min..max, y clipped)")
    axes[0].set_xlabel("gray level")
    axes[0].set_ylabel("fraction of pixels")
    axes[1].set_title("Cumulative distribution")
    axes[1].set_xlabel("gray level")
    axes[1].axvline(DARK, color=MUTED, linestyle="--", linewidth=0.8)
    axes[1].text(DARK + 3, 0.05, f"dark < {DARK}", color=MUTED, fontsize=8)
    for ax in axes:
        ax.set_xlim(0, 255)
        ax.legend()
    fig.tight_layout()
    return save_figure(fig, path)


def plot_group_stats(rows, path):
    import matplotlib.pyplot as plt

    metrics = [
        ("mean", "mean brightness"),
        ("dynamic_range", "dynamic range (p95 - p5)"),
        ("dark_ratio", f"dark pixel ratio (< {DARK})"),
        ("boundary_contrast", "doc/background contrast at edge"),
    ]
    groups = list(GROUP_COLORS)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, (key, title) in zip(axes, metrics):
        for i, g in enumerate(groups):
            vals = [r[key] for r in rows if r["group"] == g and not np.isnan(r[key])]
            ax.scatter(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals,
                       color=GROUP_COLORS[g], s=28, zorder=3)
            if vals:
                ax.hlines(np.median(vals), i - 0.25, i + 0.25, color=GROUP_COLORS[g], linewidth=2)
        ax.set_xticks(range(len(groups)), groups)
        ax.set_title(title)
    fig.suptitle("Per-group image statistics (dot = image, bar = median)", x=0.01, ha="left", y=1.04,
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, path)


def plot_boundary_strength(rows, path):
    import matplotlib.pyplot as plt

    p = Params()
    order = sorted(rows, key=lambda r: (np.isnan(r["boundary_grad_median"]), r["boundary_grad_median"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.bar([r["id"] for r in order], [r["boundary_grad_median"] for r in order],
           color=[GROUP_COLORS[r["group"]] for r in order])
    ax.axhline(p.canny_high, color="#d64545", linestyle="--", linewidth=1)
    ax.axhline(p.canny_low, color=MUTED, linestyle="--", linewidth=1)
    ax.text(len(order) - 0.5, p.canny_high + 6, f"Canny high {p.canny_high}", ha="right", color="#d64545", fontsize=8)
    ax.text(len(order) - 0.5, p.canny_low + 6, f"Canny low {p.canny_low}", ha="right", color=MUTED, fontsize=8)
    for i, r in enumerate(order):
        if np.isnan(r["boundary_grad_median"]):
            ax.text(i, 8, "n/a", ha="center", fontsize=7, color=MUTED)  # img17: 경계가 이미지 테두리
    ax.set_title("Median gradient |gx|+|gy| along the true document boundary")
    ax.tick_params(axis="x", rotation=60)
    ax = axes[1]
    for g in GROUP_COLORS:
        sub = [r for r in rows if r["group"] == g]
        ax.scatter([r["dynamic_range"] for r in sub], [r["boundary_grad_median"] for r in sub],
                   color=GROUP_COLORS[g], label=g, s=32, zorder=3)
    for r in rows:
        ax.annotate(r["id"][3:], (r["dynamic_range"], r["boundary_grad_median"]), fontsize=7, color=MUTED,
                    xytext=(3, 2), textcoords="offset points")
    ax.axhline(p.canny_high, color="#d64545", linestyle="--", linewidth=1)
    ax.set_xlabel("dynamic range of whole image (p95 - p5)")
    ax.set_ylabel("boundary gradient (median)")
    ax.set_title("Wide histogram ≠ strong document edge")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, path)


def darkening_experiment(img: np.ndarray, quads: list, factors=(1.0, 0.6, 0.35, 0.2), noise: float = 3.0, seed: int = 0):
    """같은 장면의 노출만 낮춰(밝기 × f, 센서 잡음 추가) 고정 파라미터 Canny가 어떻게 무너지는지 본다."""
    rng = np.random.default_rng(seed)
    small, scale = resize_max_side(img, WORK_SIDE)
    pts = boundary_points(quads, small.shape, scale)
    out = []
    for f in factors:
        dark = np.clip(small.astype(np.float32) * f + rng.normal(0, noise, small.shape), 0, 255).astype(np.uint8)
        gray = to_gray(dark)
        bg = boundary_gradient(gradient_magnitude(gray), pts)
        res = scan(dark, warp=False)
        out.append({
            "factor": f,
            "hist": np.bincount(gray.ravel(), minlength=256) / gray.size,
            "boundary_grad": bg,
            "edge_ratio": float((res.edges > 0).mean()),
            "found": res.found,
        })
    return out


def plot_darkening(exp, image_id, path):
    import matplotlib.pyplot as plt

    p = Params()
    cmap = plt.get_cmap("Blues")
    colors = [cmap(0.95 - 0.2 * i) for i in range(len(exp))]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for e, c in zip(exp, colors):
        axes[0].plot(e["hist"], color=c, label=f"x{e['factor']}")
        vals = np.sort(e["boundary_grad"])
        axes[1].plot(vals, np.linspace(0, 1, len(vals)), color=c, label=f"x{e['factor']}")
    axes[0].set_title(f"{image_id}: histogram vs exposure")
    axes[0].set_xlabel("gray level")
    axes[0].set_xlim(0, 255)
    axes[0].legend()
    axes[1].axvline(p.canny_high, color="#d64545", linestyle="--", linewidth=1)
    axes[1].axvline(p.canny_low, color=MUTED, linestyle="--", linewidth=1)
    axes[1].set_title("Boundary gradient CDF")
    axes[1].set_xlabel("|gx|+|gy| on true boundary")
    axes[1].legend()
    above = [(e["boundary_grad"] >= p.canny_high).mean() for e in exp]
    xs = [str(e["factor"]) for e in exp]
    bars = axes[2].bar(xs, above, color=["#1baf7a" if e["found"] else "#d64545" for e in exp])
    for b, e in zip(bars, exp):
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02,
                     "found" if e["found"] else "lost", ha="center", fontsize=8)
    axes[2].set_ylim(0, 1.1)
    axes[2].set_title("Share above Canny high")
    axes[2].set_xlabel("exposure factor")
    fig.tight_layout()
    return save_figure(fig, path)


BINARIZE_IDS = ["img05", "img12", "img18", "img13", "img07", "img16"]
BLOCKS = (15, 31, 101)


def binarization_comparison(ids=BINARIZE_IDS) -> list[dict]:
    """정답 꼭짓점으로 편 문서에서 전역 Otsu와 적응형 이진화(블록 15/31/101)의 검은 화소 비율을 비교한다.

    검출 실패와 이진화 실패를 분리해서 보기 위한 실험이다. 글씨만 검게 남으면 대략 5~10%다.
    """
    from src.geometry import warp_document
    from src.postprocess import binarize

    gt = load_ground_truth()
    meta = {m["id"]: m for m in load_metadata()}
    rows = []
    for i in ids:
        warped = warp_document(imread(image_path(meta[i])), np.asarray(gt[i]["quads"][0], float))
        gray = to_gray(warped)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        row = {"id": i, "group": meta[i]["group"], "otsu": float((otsu == 0).mean())}
        for b in BLOCKS:
            row[f"adaptive_{b}"] = float((binarize(warped, b, 10) == 0).mean())
        rows.append(row)
    return rows


def run() -> list[Path]:
    apply_style()
    rows, hists = collect()
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    save_stats_csv(rows, EDA_DIR / "image_stats.csv")
    paths = [
        plot_histogram_grid(rows, hists, EDA_DIR / "hist_grid.png"),
        plot_easy_vs_hard(rows, hists, EDA_DIR / "hist_easy_vs_hard.png"),
        plot_group_stats(rows, EDA_DIR / "group_stats.png"),
        plot_boundary_strength(rows, EDA_DIR / "boundary_gradient.png"),
    ]
    meta = {m["id"]: m for m in load_metadata()}
    gt = load_ground_truth()
    exp = darkening_experiment(imread(image_path(meta["img05"])), gt["img05"]["quads"])
    paths.append(plot_darkening(exp, "img05", EDA_DIR / "darkening_experiment.png"))
    save_stats_csv(binarization_comparison(), EDA_DIR / "binarization_shadow.csv")
    paths.append(EDA_DIR / "binarization_shadow.csv")
    for e in exp:
        print(f"  노출 x{e['factor']}: 경계 그래디언트 중앙값 {np.median(e['boundary_grad']):.0f}, "
              f"엣지 화소 {e['edge_ratio']:.1%}, 검출 {'성공' if e['found'] else '실패'}")
    return paths


if __name__ == "__main__":
    for p in run():
        print(p)
