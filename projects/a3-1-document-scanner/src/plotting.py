"""그래프 공통 스타일 (A5-1과 같은 규칙).

- 그룹 색은 고정한다: easy 파랑, shadow 주황, tilted 초록, complex 보라.
- 그래프 안의 글자는 영어로 쓴다 (기본 글꼴에 한글이 없어 깨진다). 한국어 해설은 노트북과 보고서에 쓴다.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 저장한다

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

GROUP_COLORS = {"easy": "#2a78d6", "shadow": "#eb6834", "tilted": "#1baf7a", "complex": "#8e5cd9"}
GROUP_LABELS = {"easy": "easy (plain, frontal)", "shadow": "shadow", "tilted": "strong tilt", "complex": "complex bg"}
SUCCESS = "#1baf7a"
FAIL = "#d64545"
SEQ = "Blues"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": 150,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.8,
        }
    )


def save_figure(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
