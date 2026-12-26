#!/usr/bin/env python3
"""Построение сгруппированных графиков обучения из metrics.csv (PyTorch Lightning CSVLogger)."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


C_BLUE = "#2563EB"
C_DARK = "#1E3A8A"
C_TEAL = "#0D9488"
C_ORANGE = "#EA580C"
C_AMBER = "#D97706"
C_ROSE = "#E11D48"
C_VIOLET = "#7C3AED"
C_SLATE = "#475569"
C_GRID = "#E2E8F0"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "font.family": "DejaVu Sans",
            "grid.color": C_GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 8.3,
        }
    )


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig: plt.Figure, path: Path, also_pdf: bool = False) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if also_pdf:
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def load_lightning_csv(
    csv_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, int]]:
    """
    Возвращает:
      raw_df    — исходный DataFrame (сортированный по step);
      val_df    — агрегированный по epoch DataFrame с валидационными метриками (1 строка = 1 эпоха);
      ep_steps  — словарь {epoch: max_step} для вертикальных линий границ эпох.
    """
    df = pd.read_csv(csv_path)
    if "step" not in df.columns:
        df["step"] = np.arange(len(df))
    df = df.sort_values("step", kind="mergesort").reset_index(drop=True)

    # Границы эпох по шагам
    ep_steps: dict[int, int] = {}
    if "epoch" in df.columns:
        ep_valid = df[["epoch", "step"]].dropna()
        for ep, grp in ep_valid.groupby("epoch"):
            ep_steps[int(ep)] = int(grp["step"].max())

    # Валидационные строки (берём только строки, где залогирована хоть одна val_* метрика)
    val_cols = [
        c for c in df.columns if c.startswith("val_") or c.startswith("debug/val/")
    ]
    if val_cols and "epoch" in df.columns:
        mask_val = df[val_cols].notna().any(axis=1) & df["epoch"].notna()
        val_raw = df.loc[mask_val, ["epoch", "step"] + val_cols].copy()
        val_raw["epoch"] = val_raw["epoch"].astype(int)
        # .last() в pandas пропускает NaN, склеивая split-строки одной эпохи
        val_df = (
            val_raw.groupby("epoch", as_index=False)
            .last()
            .sort_values("epoch")
            .reset_index(drop=True)
        )
    else:
        val_df = pd.DataFrame()

    return df, val_df, ep_steps


def detect_languages(df: pd.DataFrame) -> list[str]:
    langs = []
    for c in df.columns:
        m = re.match(r"^val_([a-z]{2,4})_word_accuracy$", c)
        if m and m.group(1) != "macro":
            langs.append(m.group(1))
    return sorted(set(langs))


def detect_macro_tags(df: pd.DataFrame) -> list[str]:
    tags = []
    for c in df.columns:
        m = re.match(r"^val_macro_morpheme_f1_(.+)$", c)
        if m and m.group(1) != "full":
            tags.append(m.group(1))
    return sorted(set(tags))


def get_best_epoch(val_df: pd.DataFrame) -> tuple[int | None, int | None, float | None]:
    if (
        val_df.empty
        or "val_loss" not in val_df.columns
        or val_df["val_loss"].dropna().empty
    ):
        return None, None, None
    idx = int(val_df["val_loss"].idxmin())
    return (
        int(val_df.loc[idx, "epoch"]),
        int(val_df.loc[idx, "step"]),
        float(val_df.loc[idx, "val_loss"]),
    )


def add_epoch_vlines(
    ax: plt.Axes, ep_steps: dict[int, int], best_step: int | None = None
) -> None:
    for ep, st in sorted(ep_steps.items()):
        ax.axvline(
            st, color="#94A3B8", linestyle=":", linewidth=0.8, alpha=0.65, zorder=1
        )
    if best_step is not None:
        ax.axvline(
            best_step, color=C_ROSE, linestyle="--", linewidth=1.2, alpha=0.8, zorder=2
        )


def smooth_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=max(2, span), adjust=False).mean()


def infer_vram_unit(df: pd.DataFrame, cols: list[str]) -> str:
    present = [c for c in cols if c in df.columns and df[c].notna().any()]
    if not present:
        return "GB"
    mx = max(float(df[c].max()) for c in present)
    if mx > 1e7:
        return "Bytes"
    if mx > 512:
        return "MB"
    return "GB"


# ---------------------------------------------------------------------------
# Группа 1: Лоссы, Learning Rate и Grad Norm
# ---------------------------------------------------------------------------
def plot_loss_and_optim(
    raw_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ep_steps: dict[int, int],
    ema_span: int,
    out_dir: Path,
    also_pdf: bool,
) -> None:
    best_ep, best_step, best_loss = get_best_epoch(val_df)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))

    # 1A. Train loss + Val loss vs step
    ax = axes[0, 0]
    if "train/loss" in raw_df.columns:
        tr = raw_df[["step", "train/loss"]].dropna()
        if not tr.empty:
            ax.plot(
                tr["step"],
                tr["train/loss"],
                color=C_BLUE,
                alpha=0.22,
                linewidth=0.8,
                label="train/loss (raw)",
            )
            ax.plot(
                tr["step"],
                smooth_ema(tr["train/loss"], ema_span),
                color=C_BLUE,
                linewidth=1.8,
                label=f"train/loss (EMA-{ema_span})",
            )
    if not val_df.empty and "val_loss" in val_df.columns:
        vl = val_df[["step", "val_loss", "epoch"]].dropna()
        ax.plot(
            vl["step"],
            vl["val_loss"],
            color=C_ROSE,
            marker="o",
            linewidth=2.0,
            markersize=5.5,
            label="val_loss",
            zorder=4,
        )
        if best_step is not None and best_loss is not None:
            ax.scatter(
                [best_step],
                [best_loss],
                color=C_ROSE,
                s=95,
                marker="*",
                zorder=5,
                label=f"best ep={best_ep} ({best_loss:.4f})",
            )
    add_epoch_vlines(ax, ep_steps, best_step)
    ax.set_title("Train & Validation Loss (vs Step)", loc="left")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    style_ax(ax)
    ax.legend()

    # 1B. Val loss zoom by epoch
    ax = axes[0, 1]
    if not val_df.empty and "val_loss" in val_df.columns:
        vl = val_df[["epoch", "val_loss"]].dropna()
        ax.plot(
            vl["epoch"],
            vl["val_loss"],
            color=C_ROSE,
            marker="o",
            linewidth=2.2,
            markersize=6.5,
            zorder=3,
        )
        for _, row in vl.iterrows():
            ax.annotate(
                f"{row['val_loss']:.4f}",
                (row["epoch"], row["val_loss"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.3,
                fontweight="bold" if int(row["epoch"]) == best_ep else "normal",
                color=C_ROSE if int(row["epoch"]) == best_ep else "#1E293B",
            )
        ax.set_xticks(vl["epoch"].astype(int).tolist())
        y_min, y_max = vl["val_loss"].min(), vl["val_loss"].max()
        pad = max(0.005, (y_max - y_min) * 0.22)
        ax.set_ylim(y_min - pad * 0.6, y_max + pad)
    ax.set_title("Validation Loss by Epoch (Zoom)", loc="left")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("val_loss")
    style_ax(ax)

    # 1C. Learning Rate
    ax = axes[1, 0]
    lr_col = next((c for c in raw_df.columns if c.startswith("lr-")), None)
    if lr_col:
        lr_s = raw_df[["step", lr_col]].dropna()
        if not lr_s.empty:
            ax.plot(
                lr_s["step"], lr_s[lr_col], color=C_TEAL, linewidth=2.0, label=lr_col
            )
            if best_step is not None:
                # Находим ближайший LR в точке best_step
                idx_near = (lr_s["step"] - best_step).abs().idxmin()
                lr_best = float(lr_s.loc[idx_near, lr_col])
                ax.scatter(
                    [best_step],
                    [lr_best],
                    color=C_ROSE,
                    s=75,
                    zorder=5,
                    label=f"LR @ best ep={best_ep}: {lr_best:.2e}",
                )
    add_epoch_vlines(ax, ep_steps, best_step)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ax.set_title("Learning Rate Schedule", loc="left")
    ax.set_xlabel("Step")
    ax.set_ylabel("LR")
    style_ax(ax)
    ax.legend()

    # 1D. Gradient Norm L2
    ax = axes[1, 1]
    if "grad_norm_l2" in raw_df.columns:
        gn = raw_df[["step", "grad_norm_l2"]].dropna()
        if not gn.empty:
            ax.plot(
                gn["step"],
                gn["grad_norm_l2"],
                color=C_AMBER,
                alpha=0.25,
                linewidth=0.8,
                label="grad_norm_l2 (raw)",
            )
            ax.plot(
                gn["step"],
                smooth_ema(gn["grad_norm_l2"], ema_span),
                color=C_ORANGE,
                linewidth=1.8,
                label=f"EMA-{ema_span}",
            )
            p995 = float(np.percentile(gn["grad_norm_l2"], 99.5))
            if gn["grad_norm_l2"].max() > p995 * 2.5 and p995 > 0:
                ax.set_ylim(0, p995 * 1.35)
                ax.text(
                    0.98,
                    0.95,
                    f"clipped at p99.5 (max={gn['grad_norm_l2'].max():.1f})",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=7.8,
                    color=C_SLATE,
                )
    add_epoch_vlines(ax, ep_steps, best_step)
    ax.set_title("Gradient Norm (L2)", loc="left")
    ax.set_xlabel("Step")
    ax.set_ylabel("L2 Norm")
    style_ax(ax)
    ax.legend()

    fig.suptitle(
        "1. Losses & Optimization Dynamics", fontsize=14, fontweight="bold", y=0.99
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, out_dir / "01_loss_and_optim.png", also_pdf)


# ---------------------------------------------------------------------------
# Группа 2: Общие макро-метрики качества
# ---------------------------------------------------------------------------
def plot_macro_quality(val_df: pd.DataFrame, out_dir: Path, also_pdf: bool) -> None:
    if val_df.empty:
        return
    best_ep, _, _ = get_best_epoch(val_df)
    epochs = val_df["epoch"].astype(int).tolist()

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))

    def _mark_best(ax: plt.Axes) -> None:
        if best_ep is not None:
            ax.axvline(best_ep, color=C_ROSE, linestyle="--", linewidth=1.1, alpha=0.7)

    # 2A. Word Accuracy vs Unlabeled Word Accuracy
    ax = axes[0, 0]
    for col, lbl, clr, ls in (
        ("val_macro_word_accuracy", "Word Acc", C_BLUE, "-"),
        ("val_macro_unlabeled_word_accuracy", "Unlabeled Word Acc", C_DARK, "--"),
    ):
        if col in val_df.columns and val_df[col].notna().any():
            y = 100.0 * val_df[col]
            ax.plot(
                epochs, y, marker="o", color=clr, linestyle=ls, linewidth=2.0, label=lbl
            )
            for ep, v in zip(epochs, y):
                if pd.notna(v) and (col == "val_macro_word_accuracy"):
                    ax.annotate(
                        f"{v:.2f}%",
                        (ep, v),
                        textcoords="offset points",
                        xytext=(0, -13),
                        ha="center",
                        fontsize=8.0,
                        color=clr,
                    )
    _mark_best(ax)
    ax.set_xticks(epochs)
    ax.set_title("Macro Word Accuracy (Labeled vs Unlabeled)", loc="left")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    style_ax(ax)
    ax.legend()

    # 2B. Morpheme F1 + Precision/Recall
    ax = axes[0, 1]
    for col, lbl, clr, ls, lw in (
        ("val_macro_morpheme_f1_full", "Morpheme F1", C_TEAL, "-", 2.2),
        ("val_macro_unlabeled_f1", "Unlabeled F1", C_DARK, "--", 1.8),
        ("val_macro_morpheme_precision_full", "Precision", C_BLUE, ":", 1.4),
        ("val_macro_morpheme_recall_full", "Recall", C_AMBER, ":", 1.4),
    ):
        if col in val_df.columns and val_df[col].notna().any():
            y = 100.0 * val_df[col]
            ax.plot(
                epochs,
                y,
                marker="o",
                markersize=4.5,
                color=clr,
                linestyle=ls,
                linewidth=lw,
                label=lbl,
            )
            if col == "val_macro_morpheme_f1_full":
                for ep, v in zip(epochs, y):
                    if pd.notna(v):
                        ax.annotate(
                            f"{v:.2f}%",
                            (ep, v),
                            textcoords="offset points",
                            xytext=(0, 7),
                            ha="center",
                            fontsize=8.0,
                            color=clr,
                        )
    _mark_best(ax)
    ax.set_xticks(epochs)
    ax.set_title("Macro Morpheme F1 / Precision / Recall", loc="left")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score (%)")
    style_ax(ax)
    ax.legend()

    # 2C. Char-level Accuracy
    ax = axes[1, 0]
    col = "val_macro_char_level_accuracy"
    if col in val_df.columns and val_df[col].notna().any():
        y = 100.0 * val_df[col]
        ax.plot(
            epochs, y, marker="s", color=C_VIOLET, linewidth=2.1, label="Char-level Acc"
        )
        for ep, v in zip(epochs, y):
            if pd.notna(v):
                ax.annotate(
                    f"{v:.2f}%",
                    (ep, v),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=8.2,
                    color=C_VIOLET,
                )
    _mark_best(ax)
    ax.set_xticks(epochs)
    ax.set_title("Macro Character-Level Accuracy", loc="left")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    style_ax(ax)
    ax.legend()

    # 2D. Hallucination Rate
    ax = axes[1, 1]
    col = "val_macro_hallucination_rate"
    if col in val_df.columns and val_df[col].notna().any():
        y = 100.0 * val_df[col]
        ax.plot(
            epochs,
            y,
            marker="D",
            color=C_ROSE,
            linewidth=2.1,
            label="Hallucination Rate",
        )
        ax.fill_between(epochs, 0, y, color=C_ROSE, alpha=0.10)
        for ep, v in zip(epochs, y):
            if pd.notna(v):
                ax.annotate(
                    f"{v:.2f}%",
                    (ep, v),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=8.2,
                    color=C_ROSE,
                )
        ax.set_ylim(bottom=0, top=max(0.5, float(y.max()) * 1.28))
    _mark_best(ax)
    ax.set_xticks(epochs)
    ax.set_title("Macro Hallucination Rate", loc="left")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Rate (%)")
    style_ax(ax)
    ax.legend()

    fig.suptitle(
        "2. Validation Macro Quality Metrics (red dashed = best val_loss epoch)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, out_dir / "02_macro_quality.png", also_pdf)


# ---------------------------------------------------------------------------
# Группа 3: Макро F1 по типам морфем (тегам)
# ---------------------------------------------------------------------------
def plot_macro_morpheme_tags(
    val_df: pd.DataFrame, tags: list[str], out_dir: Path, also_pdf: bool
) -> None:
    if val_df.empty or not tags:
        return
    best_ep, _, _ = get_best_epoch(val_df)
    epochs = val_df["epoch"].astype(int).tolist()

    core_tags = [
        t for t in ("root", "stem", "pref", "suff", "end", "post") if t in tags
    ]
    other_tags = [t for t in tags if t not in core_tags]

    n_panels = 2 if other_tags else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7.5 * n_panels, 5.2), squeeze=False)
    cmap = plt.get_cmap("tab10")

    for p_idx, (title, group_tags) in enumerate(
        [
            ("Core Morpheme Tags (Macro F1)", core_tags),
            ("Rare / Special Tags (Macro F1)", other_tags),
        ][:n_panels]
    ):
        ax = axes[0, p_idx]
        for ti, tag in enumerate(group_tags):
            col = f"val_macro_morpheme_f1_{tag}"
            if col not in val_df.columns or val_df[col].dropna().empty:
                continue
            y = 100.0 * val_df[col]
            last_v = float(y.dropna().iloc[-1])
            ax.plot(
                epochs,
                y,
                marker="o",
                markersize=4.5,
                linewidth=2.0,
                color=cmap(ti % 10),
                label=f"{tag.upper()} ({last_v:.1f}%)",
            )
        if best_ep is not None:
            ax.axvline(best_ep, color=C_ROSE, linestyle="--", linewidth=1.1, alpha=0.65)
        ax.set_xticks(epochs)
        ax.set_ylim(-2, 105)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro F1 (%)")
        style_ax(ax)
        ax.legend(loc="best", ncol=2 if len(group_tags) > 5 else 1)

    fig.suptitle(
        "3. Macro Morpheme F1 Breakdown by Tag Type",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, out_dir / "03_macro_morpheme_tags.png", also_pdf)


# ---------------------------------------------------------------------------
# Группа 4: Память GPU (VRAM)
# ---------------------------------------------------------------------------
def plot_vram_memory(
    raw_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ep_steps: dict[int, int],
    out_dir: Path,
    also_pdf: bool,
) -> None:
    tr_cols = ["debug/train/vram_allocated", "debug/train/vram_reserved"]
    val_cols = [
        "debug/val/vram_allocated_loss",
        "debug/val/vram_reserved_loss",
        "debug/val/vram_allocated_generation",
        "debug/val/vram_reserved_generation",
    ]
    if not any(
        c in raw_df.columns and raw_df[c].notna().any() for c in tr_cols + val_cols
    ):
        return

    unit = infer_vram_unit(raw_df, tr_cols + val_cols)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))

    # 4A. Train VRAM vs step
    ax = axes[0]
    for col, lbl, clr in (
        ("debug/train/vram_allocated", "Train Allocated", C_BLUE),
        ("debug/train/vram_reserved", "Train Reserved", C_ORANGE),
    ):
        if col in raw_df.columns:
            s = raw_df[["step", col]].dropna()
            if not s.empty:
                ax.plot(
                    s["step"],
                    s[col],
                    color=clr,
                    linewidth=1.6,
                    label=f"{lbl} (max={s[col].max():.2f})",
                )
    add_epoch_vlines(ax, ep_steps)
    ax.set_title("GPU VRAM During Training", loc="left")
    ax.set_xlabel("Step")
    ax.set_ylabel(f"VRAM ({unit})")
    style_ax(ax)
    ax.legend()

    # 4B. Val VRAM (Loss vs Generation) by epoch
    ax = axes[1]
    if not val_df.empty:
        epochs = val_df["epoch"].astype(int).tolist()
        for col, lbl, clr, ls in (
            ("debug/val/vram_allocated_loss", "Val Loss Allocated", C_BLUE, "-"),
            ("debug/val/vram_reserved_loss", "Val Loss Reserved", C_BLUE, "--"),
            ("debug/val/vram_allocated_generation", "Val Gen Allocated", C_TEAL, "-"),
            ("debug/val/vram_reserved_generation", "Val Gen Reserved", C_TEAL, "--"),
        ):
            if col in val_df.columns and val_df[col].notna().any():
                y = val_df[col]
                ax.plot(
                    epochs,
                    y,
                    marker="o",
                    markersize=4.5,
                    color=clr,
                    linestyle=ls,
                    linewidth=1.8,
                    label=f"{lbl} (max={y.max():.2f})",
                )
        ax.set_xticks(epochs)
    ax.set_title("GPU VRAM During Validation (Loss vs Generation)", loc="left")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"VRAM ({unit})")
    style_ax(ax)
    ax.legend()

    fig.suptitle(
        "4. GPU Memory Profile (VRAM)", fontsize=13.5, fontweight="bold", y=0.99
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, out_dir / "04_vram_memory.png", also_pdf)


# ---------------------------------------------------------------------------
# Группа 5: Динамика всех языков по эпохам (сетка)
# ---------------------------------------------------------------------------
def plot_per_lang_curves(
    val_df: pd.DataFrame, langs: list[str], out_dir: Path, also_pdf: bool
) -> None:
    if val_df.empty or not langs:
        return
    best_ep, _, _ = get_best_epoch(val_df)
    epochs = val_df["epoch"].astype(int).tolist()

    # Сортируем языки по Word Acc в лучшей (или последней) эпохе
    ref_idx = (
        int(val_df.index[val_df["epoch"] == best_ep][0])
        if best_ep is not None
        else len(val_df) - 1
    )
    langs_sorted = sorted(
        langs,
        key=lambda l: (
            float(val_df.loc[ref_idx, f"val_{l}_word_accuracy"])
            if pd.notna(val_df.loc[ref_idx, f"val_{l}_word_accuracy"])
            else -1.0
        ),
        reverse=True,
    )

    ncols = min(6, max(1, len(langs_sorted)))
    nrows = math.ceil(len(langs_sorted) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.2 * ncols, 2.75 * nrows), sharex=True, squeeze=False
    )

    for idx, lang in enumerate(langs_sorted):
        ax = axes[idx // ncols, idx % ncols]
        wa_col = f"val_{lang}_word_accuracy"
        uwa_col = f"val_{lang}_unlabeled_word_accuracy"
        f1_col = f"val_{lang}_morpheme_f1_full"

        wa = 100.0 * val_df[wa_col] if wa_col in val_df.columns else None
        uwa = 100.0 * val_df[uwa_col] if uwa_col in val_df.columns else None
        f1 = 100.0 * val_df[f1_col] if f1_col in val_df.columns else None

        if wa is not None:
            ax.plot(
                epochs,
                wa,
                marker="o",
                markersize=3.5,
                color=C_BLUE,
                linewidth=1.7,
                label="Word Acc",
            )
        if uwa is not None:
            ax.plot(
                epochs,
                uwa,
                color=C_ROSE,
                linestyle=":",
                linewidth=1.3,
                label="Unlabeled WA",
            )
        if f1 is not None:
            ax.plot(
                epochs,
                f1,
                marker="^",
                markersize=3.2,
                color=C_TEAL,
                linewidth=1.5,
                label="Morph F1",
            )
        if best_ep is not None:
            ax.axvline(best_ep, color=C_ROSE, linestyle="--", linewidth=0.9, alpha=0.55)

        best_wa = (
            float(wa.max()) if wa is not None and wa.notna().any() else float("nan")
        )
        best_wa_ep = (
            int(epochs[int(wa.idxmax())]) if wa is not None and wa.notna().any() else -1
        )
        ax.set_title(
            f"{lang.upper()}  (max {best_wa:.1f}% @ ep{best_wa_ep})",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.set_xticks(epochs)
        style_ax(ax)

    # Прячем лишние ячейки
    for idx in range(len(langs_sorted), nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=3,
        fontsize=9.5,
    )
    fig.suptitle(
        f"5. Per-Language Validation Curves ({len(langs_sorted)} languages)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    save_fig(fig, out_dir / "05_per_lang_curves.png", also_pdf)


# ---------------------------------------------------------------------------
# Группа 6: Теплокарты язык x эпоха (Word Acc и Delta vs Epoch 0)
# ---------------------------------------------------------------------------
def plot_per_lang_heatmaps(
    val_df: pd.DataFrame, langs: list[str], out_dir: Path, also_pdf: bool
) -> None:
    if val_df.empty or not langs:
        return
    epochs = val_df["epoch"].astype(int).tolist()
    best_ep, _, _ = get_best_epoch(val_df)
    ref_idx = (
        int(val_df.index[val_df["epoch"] == best_ep][0])
        if best_ep is not None
        else len(val_df) - 1
    )

    langs_sorted = sorted(
        langs,
        key=lambda l: float(val_df.loc[ref_idx, f"val_{l}_word_accuracy"]),
        reverse=True,
    )

    mat_wa = np.array(
        [100.0 * val_df[f"val_{l}_word_accuracy"].to_numpy() for l in langs_sorted]
    )
    mat_delta = mat_wa - mat_wa[:, [0]]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(
            max(11.5, 1.45 * len(epochs) + 7.5),
            max(6.5, 0.44 * len(langs_sorted) + 1.8),
        ),
    )

    # 6A. Абсолютный Word Acc
    ax = axes[0]
    im1 = ax.imshow(
        mat_wa,
        aspect="auto",
        cmap="YlGnBu",
        vmin=max(40.0, np.nanmin(mat_wa) - 2),
        vmax=min(100.0, np.nanmax(mat_wa) + 1),
    )
    ax.set_xticks(range(len(epochs)))
    ax.set_xticklabels([f"ep {e}" + ("*" if e == best_ep else "") for e in epochs])
    ax.set_yticks(range(len(langs_sorted)))
    ax.set_yticklabels([l.upper() for l in langs_sorted])
    ax.set_title("Word Accuracy (%) by Language & Epoch", loc="left")
    mid1 = (np.nanmin(mat_wa) + np.nanmax(mat_wa)) / 2.0
    for i in range(mat_wa.shape[0]):
        for j in range(mat_wa.shape[1]):
            v = mat_wa[i, j]
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    color="white" if v > mid1 else "#0F172A",
                )
    plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)

    # 6B. Прирост относительно эпохи 0 (подсвечивает переобучение)
    ax = axes[1]
    vmax_d = max(1.5, float(np.nanpercentile(np.abs(mat_delta), 98)))
    im2 = ax.imshow(mat_delta, aspect="auto", cmap="RdYlGn", vmin=-vmax_d, vmax=vmax_d)
    ax.set_xticks(range(len(epochs)))
    ax.set_xticklabels([f"ep {e}" + ("*" if e == best_ep else "") for e in epochs])
    ax.set_yticks(range(len(langs_sorted)))
    ax.set_yticklabels([l.upper() for l in langs_sorted])
    ax.set_title("Delta Word Acc vs Epoch 0 (pp)", loc="left")
    for i in range(mat_delta.shape[0]):
        for j in range(mat_delta.shape[1]):
            v = mat_delta[i, j]
            if not np.isnan(v):
                ax.text(
                    j,
                    i,
                    f"{v:+.1f}",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    color="#0F172A",
                )
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle(
        "6. Per-Language Word Accuracy Heatmaps (* = best val_loss epoch)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, out_dir / "06_per_lang_heatmaps.png", also_pdf)


# ---------------------------------------------------------------------------
# Группа 7: Диагностика по языкам (Hallucinations & Tagset Gap)
# ---------------------------------------------------------------------------
def plot_per_lang_diagnostics(
    val_df: pd.DataFrame, langs: list[str], out_dir: Path, also_pdf: bool
) -> None:
    if val_df.empty or not langs:
        return
    epochs = val_df["epoch"].astype(int).tolist()

    mat_hal = np.array(
        [100.0 * val_df[f"val_{l}_hallucination_rate"].to_numpy() for l in langs]
    )
    mat_gap = np.array(
        [
            100.0
            * (
                val_df[f"val_{l}_unlabeled_word_accuracy"].to_numpy()
                - val_df[f"val_{l}_word_accuracy"].to_numpy()
            )
            for l in langs
        ]
    )

    # Сортируем каждую теплокарту по максимальному значению (проблемные языки сверху)
    order_h = np.argsort(-np.nanmax(mat_hal, axis=1))
    order_g = np.argsort(-np.nanmax(mat_gap, axis=1))

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(
            max(11.5, 1.45 * len(epochs) + 7.5),
            max(6.5, 0.44 * len(langs) + 1.8),
        ),
    )

    for ax, mat, order, title, cmap_name in (
        (axes[0], mat_hal, order_h, "Hallucination Rate (%) by Epoch", "Reds"),
        (axes[1], mat_gap, order_g, "Tagset Gap: Unlabeled WA − WA (pp)", "Oranges"),
    ):
        m_ord = mat[order]
        l_ord = [langs[i].upper() for i in order]
        vmax = max(0.5, float(np.nanmax(m_ord)))
        im = ax.imshow(m_ord, aspect="auto", cmap=cmap_name, vmin=0.0, vmax=vmax)
        ax.set_xticks(range(len(epochs)))
        ax.set_xticklabels([f"ep {e}" for e in epochs])
        ax.set_yticks(range(len(l_ord)))
        ax.set_yticklabels(l_ord)
        ax.set_title(title, loc="left")
        for i in range(m_ord.shape[0]):
            for j in range(m_ord.shape[1]):
                v = m_ord[i, j]
                if not np.isnan(v):
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.8,
                        color="white" if v > vmax * 0.6 else "#0F172A",
                    )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    fig.suptitle(
        "7. Per-Language Diagnostics: Hallucinations & Tagset Confusion Gap",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, out_dir / "07_per_lang_diagnostics.png", also_pdf)


# ---------------------------------------------------------------------------
# Бонус: Сравнение нескольких запусков (--compare)
# ---------------------------------------------------------------------------
def plot_compare_runs(
    runs: list[tuple[str, pd.DataFrame, pd.DataFrame]],
    ema_span: int,
    out_dir: Path,
    also_pdf: bool,
) -> None:
    colors = [C_BLUE, C_ROSE, C_TEAL, C_AMBER, C_VIOLET]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0))

    for r_idx, (label, raw_df, val_df) in enumerate(runs):
        clr = colors[r_idx % len(colors)]
        # 1. train/loss EMA
        if "train/loss" in raw_df.columns:
            tr = raw_df[["step", "train/loss"]].dropna()
            if not tr.empty:
                axes[0, 0].plot(
                    tr["step"],
                    smooth_ema(tr["train/loss"], ema_span),
                    color=clr,
                    linewidth=1.9,
                    label=label,
                )
        # 2. val_loss vs epoch
        if not val_df.empty and "val_loss" in val_df.columns:
            axes[0, 1].plot(
                val_df["epoch"],
                val_df["val_loss"],
                marker="o",
                color=clr,
                linewidth=2.0,
                label=label,
            )
        # 3. LR vs step
        lr_col = next((c for c in raw_df.columns if c.startswith("lr-")), None)
        if lr_col:
            lr_s = raw_df[["step", lr_col]].dropna()
            if not lr_s.empty:
                axes[0, 2].plot(
                    lr_s["step"], lr_s[lr_col], color=clr, linewidth=1.9, label=label
                )
        # 4. Macro Word Acc
        if not val_df.empty and "val_macro_word_accuracy" in val_df.columns:
            axes[1, 0].plot(
                val_df["epoch"],
                100.0 * val_df["val_macro_word_accuracy"],
                marker="o",
                color=clr,
                linewidth=2.0,
                label=label,
            )
        # 5. Macro Morpheme F1
        if not val_df.empty and "val_macro_morpheme_f1_full" in val_df.columns:
            axes[1, 1].plot(
                val_df["epoch"],
                100.0 * val_df["val_macro_morpheme_f1_full"],
                marker="o",
                color=clr,
                linewidth=2.0,
                label=label,
            )
        # 6. Macro Hallucination Rate
        if not val_df.empty and "val_macro_hallucination_rate" in val_df.columns:
            axes[1, 2].plot(
                val_df["epoch"],
                100.0 * val_df["val_macro_hallucination_rate"],
                marker="o",
                color=clr,
                linewidth=2.0,
                label=label,
            )

    titles = [
        ("Train Loss (EMA)", "Step", "Loss"),
        ("Validation Loss", "Epoch", "val_loss"),
        ("Learning Rate", "Step", "LR"),
        ("Macro Word Accuracy (%)", "Epoch", "%"),
        ("Macro Morpheme F1 (%)", "Epoch", "%"),
        ("Macro Hallucination Rate (%)", "Epoch", "%"),
    ]
    for ax, (t, xl, yl) in zip(axes.flat, titles):
        ax.set_title(t, loc="left")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        style_ax(ax)
        ax.legend()
    axes[0, 2].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

    fig.suptitle("Run Comparison Overview", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, out_dir / "00_compare_runs.png", also_pdf)


def print_epoch_summary(raw_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    if val_df.empty:
        print("[WARN] Валидационных строк в CSV не найдено.")
        return
    best_ep, _, _ = get_best_epoch(val_df)
    lr_col = next((c for c in raw_df.columns if c.startswith("lr-")), None)
    tr_loss = (
        raw_df[["step", "train/loss"]].dropna()
        if "train/loss" in raw_df.columns
        else pd.DataFrame()
    )
    lr_df = raw_df[["step", lr_col]].dropna() if lr_col else pd.DataFrame()

    header = f"{'EP':>3} | {'STEP':>7} | {'LR':>9} | {'TR_LOSS':>8} | {'VAL_LOSS':>8} | {'WA%':>6} | {'UNL_WA%':>7} | {'F1%':>6} | {'CHAR%':>6} | {'HAL%':>6}"
    print("\n" + header)
    print("-" * len(header))
    for _, row in val_df.iterrows():
        ep = int(row["epoch"])
        st = int(row["step"])
        mark = "*" if ep == best_ep else " "

        lr_val = (
            float(lr_df.loc[(lr_df["step"] - st).abs().idxmin(), lr_col])
            if not lr_df.empty
            else float("nan")
        )
        if not tr_loss.empty:
            recent = tr_loss[tr_loss["step"] <= st].tail(20)
            tr_v = (
                float(recent["train/loss"].mean()) if not recent.empty else float("nan")
            )
        else:
            tr_v = float("nan")

        def _pct(col: str) -> float:
            return (
                100.0 * float(row[col])
                if col in row and pd.notna(row[col])
                else float("nan")
            )

        v_loss = (
            float(row["val_loss"])
            if "val_loss" in row and pd.notna(row["val_loss"])
            else float("nan")
        )
        print(
            f"{ep:2d}{mark} | {st:7d} | {lr_val:9.2e} | {tr_v:8.4f} | {v_loss:8.4f} | "
            f"{_pct('val_macro_word_accuracy'):5.2f}% | {_pct('val_macro_unlabeled_word_accuracy'):6.2f}% | "
            f"{_pct('val_macro_morpheme_f1_full'):5.2f}% | {_pct('val_macro_char_level_accuracy'):5.2f}% | "
            f"{_pct('val_macro_hallucination_rate'):5.2f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Отрисовка всех групп метрик из PyTorch Lightning metrics.csv"
    )
    parser.add_argument("csv_path", type=Path, help="Путь к основному metrics.csv")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Папка сохранения графиков (по умолчанию рядом с CSV в plots/)",
    )
    parser.add_argument(
        "--ema-span",
        type=int,
        default=50,
        help="Окно EMA-сглаживания для train/loss и grad_norm",
    )
    parser.add_argument(
        "--pdf", action="store_true", help="Дополнительно сохранять векторные .pdf"
    )
    parser.add_argument(
        "--compare",
        type=Path,
        nargs="*",
        default=[],
        help="Доп. metrics.csv для графика сравнения",
    )
    parser.add_argument(
        "--labels",
        type=str,
        nargs="*",
        default=[],
        help="Подписи для основного и --compare запусков",
    )
    args = parser.parse_args()

    apply_style()
    out_dir = args.out_dir or (args.csv_path.parent / "plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df, val_df, ep_steps = load_lightning_csv(args.csv_path)
    langs = detect_languages(raw_df)
    tags = detect_macro_tags(raw_df)

    print(
        f"[INFO] Loaded: {args.csv_path} (rows={len(raw_df)}, val_epochs={len(val_df)}, langs={len(langs)})"
    )
    print_epoch_summary(raw_df, val_df)

    plot_loss_and_optim(raw_df, val_df, ep_steps, args.ema_span, out_dir, args.pdf)
    plot_macro_quality(val_df, out_dir, args.pdf)
    plot_macro_morpheme_tags(val_df, tags, out_dir, args.pdf)
    plot_vram_memory(raw_df, val_df, ep_steps, out_dir, args.pdf)
    plot_per_lang_curves(val_df, langs, out_dir, args.pdf)
    plot_per_lang_heatmaps(val_df, langs, out_dir, args.pdf)
    plot_per_lang_diagnostics(val_df, langs, out_dir, args.pdf)

    if args.compare:
        all_paths = [args.csv_path] + list(args.compare)
        labels = (
            list(args.labels)
            if len(args.labels) == len(all_paths)
            else [p.parent.parent.name for p in all_paths]
        )
        runs = [(lbl, *load_lightning_csv(p)[:2]) for lbl, p in zip(labels, all_paths)]
        plot_compare_runs(runs, args.ema_span, out_dir, args.pdf)

    print(f"\n[SAVED] Plots written to -> {out_dir}")


if __name__ == "__main__":
    main()
