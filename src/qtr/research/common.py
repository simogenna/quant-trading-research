"""Shared helpers for research pipelines: output folders, tables, chart style."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, TEAL, ORANGE, GREY, PLUM, RED = "#1f2933", "#2f6f73", "#c06c34", "#9aa5b1", "#6b4c7a", "#a23b3b"
PALETTE = [TEAL, ORANGE, PLUM, GREY, INK, RED]


def out_dirs(note_id: str, root: Path = Path(".")) -> tuple[Path, Path]:
    res = root / "results" / note_id
    docs = root / "docs"
    res.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    return res, docs


def md_table(df: pd.DataFrame, fmt: dict[str, str] | None = None, index: bool = True) -> str:
    """Render a DataFrame as a GitHub Markdown table without extra dependencies."""
    fmt = fmt or {}
    cols = list(df.columns)
    head = ([df.index.name or ""] if index else []) + [str(c) for c in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for idx, row in df.iterrows():
        cells = [str(idx)] if index else []
        for c in cols:
            v = row[c]
            f = fmt.get(c)
            cells.append(f.format(v) if f and pd.notna(v) else ("n/a" if pd.isna(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def style(ax, zero: bool = False) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if zero:
        ax.axhline(0, color=INK, lw=0.7)


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
