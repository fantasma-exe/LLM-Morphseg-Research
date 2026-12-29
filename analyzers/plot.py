#!/usr/bin/env python3
"""Визуализация результатов Qwen3-4B на multi18-roots: макро-метрики, топ языков и малоресурсные."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


LANG_NAMES: dict[str, str] = {
    "bel": "Belarusian (bel)",
    "ces": "Czech (ces)",
    "dan": "Danish (dan)",
    "eng": "English (eng)",
    "evn": "Evenki (evn)",
    "fra": "French (fra)",
    "hin": "Hindi (hin)",
    "hrv": "Croatian (hrv)",
    "ita": "Italian (ita)",
    "kan": "Kannada (kan)",
    "mal": "Malayalam (mal)",
    "mar": "Marathi (mar)",
    "pol": "Polish (pol)",
    "rus": "Russian (rus)",
    "sah": "Sakha (sah)",
    "slv": "Slovenian (slv)",
    "swe": "Swedish (swe)",
    "xal": "Kalmyk (xal)",
}

DEFAULT_LOW_RESOURCE = ["xal", "evn", "sah", "dan", "slv"]

# Спокойная академическая палитра
C_BLUE = "#2563EB"  # Word Acc
C_DARK = "#1E3A8A"  # Unlabeled WA / акценты
C_TEAL = "#0D9488"  # Morpheme F1
C_TEAL_LT = "#5EEAD4"  # Unlabeled F1
C_INDIGO = "#6366F1"  # Char Acc
C_AMBER = "#D97706"  # Малоресурсные языки
C_ROSE = "#E11D48"  # Внимание / галлюцинации
C_SLATE = "#475569"
C_GRID = "#E2E8F0"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "font.family": "DejaVu Sans",
            "grid.color": C_GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9,
        }
    )


def style_axes(ax: plt.Axes, axis_grid: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=axis_grid, linestyle="--", zorder=0)
    ax.set_axisbelow(True)


def norm_str(s: str, use_nfc: bool) -> str:
    return unicodedata.normalize("NFC", s) if use_nfc else s


def parse_morphs(s: str) -> tuple[list[tuple[str, str]], bool]:
    if not s:
        return [], False
    parts: list[tuple[str, str]] = []
    ok = True
    for chunk in s.split("/"):
        if ":" not in chunk:
            ok = False
            continue
        m, t = chunk.rsplit(":", 1)
        if not m or not t.strip():
            ok = False
        parts.append((m, t))
    return parts, ok


def to_spans(
    parts: list[tuple[str, str]],
) -> tuple[set[tuple[int, int, str]], set[tuple[int, int]]]:
    labeled: set[tuple[int, int, str]] = set()
    unlabeled: set[tuple[int, int]] = set()
    pos = 0
    for m, t in parts:
        end = pos + len(m)
        labeled.add((pos, end, t))
        unlabeled.add((pos, end))
        pos = end
    return labeled, unlabeled


def to_char_tags(parts: list[tuple[str, str]]) -> list[str]:
    out: list[str] = []
    for m, t in parts:
        out.extend([t] * len(m))
    return out


def extract_metric(d: dict[str, Any], candidates: tuple[str, ...]) -> float | None:
    for k in candidates:
        if k in d and isinstance(d[k], (int, float)):
            val = float(d[k])
            return val * 100.0 if val <= 1.0 else val
    return None


def compute_lang_metrics(json_path: Path, use_nfc: bool) -> dict[str, float]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    examples = data.get("examples", [])
    n = len(examples)
    if n == 0:
        raise ValueError(f"Пустой список examples в {json_path}")

    # A stored format-error rate identifies metrics from the strict scorer.
    saved_m = data.get("metrics") if isinstance(data.get("metrics"), dict) else None
    if saved_m and "format_error_rate" in saved_m and not use_nfc:
        wa = extract_metric(saved_m, ("word_accuracy", "word_acc", "exact_match"))
        uwa = extract_metric(saved_m, ("unlabeled_word_accuracy", "unlabeled_word_acc"))
        f1 = extract_metric(saved_m, ("morpheme_f1_full", "morpheme_f1", "f1"))
        uf1 = extract_metric(saved_m, ("unlabeled_morpheme_f1", "unlabeled_f1"))
        ca = extract_metric(
            saved_m, ("char_level_accuracy", "char_accuracy", "char_acc")
        )
        hr = extract_metric(saved_m, ("hallucination_rate", "recon_fail_rate"))
        if all(v is not None for v in (wa, uwa, f1, uf1, ca, hr)):
            return {
                "n": float(n),
                "word_acc": wa,
                "unlab_wa": uwa,
                "morph_f1": f1,
                "unlab_f1": uf1,
                "char_acc": ca,
                "halluc_rate": hr,
            }

    # Иначе считаем напрямую по examples
    wa_ok = uwa_ok = rec_ok = 0
    tp_lab = pred_lab = gold_lab = 0
    tp_unl = pred_unl = gold_unl = 0
    char_ok = char_tot = 0

    for r in examples:
        w = norm_str(str(r["word"]), use_nfc)
        t = norm_str(str(r["target"]), use_nfc)
        p = norm_str(str(r["pred"]), use_nfc)

        t_parts, _ = parse_morphs(t)
        p_parts, p_valid = parse_morphs(p)

        reconstructs = "".join(m for m, _ in p_parts) == w
        rec_ok += reconstructs
        valid_prediction = p_valid and reconstructs

        if valid_prediction and p == t:
            wa_ok += 1

        if valid_prediction and [m for m, _ in p_parts] == [m for m, _ in t_parts]:
            uwa_ok += 1

        t_lab, t_unl = to_spans(t_parts)
        p_lab, p_unl = to_spans(p_parts)
        if valid_prediction:
            tp_lab += len(t_lab & p_lab)
            tp_unl += len(t_unl & p_unl)
        pred_lab += len(p_lab)
        gold_lab += len(t_lab)
        pred_unl += len(p_unl)
        gold_unl += len(t_unl)

        t_ct = to_char_tags(t_parts)
        p_ct = to_char_tags(p_parts)
        if valid_prediction:
            char_ok += sum(t_tag == p_tag for t_tag, p_tag in zip(t_ct, p_ct))
        char_tot += max(len(t_ct), len(p_ct))

    f1_lab = (200.0 * tp_lab / (pred_lab + gold_lab)) if (pred_lab + gold_lab) else 0.0
    f1_unl = (200.0 * tp_unl / (pred_unl + gold_unl)) if (pred_unl + gold_unl) else 0.0

    return {
        "n": float(n),
        "word_acc": 100.0 * wa_ok / n,
        "unlab_wa": 100.0 * uwa_ok / n,
        "morph_f1": f1_lab,
        "unlab_f1": f1_unl,
        "char_acc": 100.0 * char_ok / max(1, char_tot),
        "halluc_rate": 100.0 * (n - rec_ok) / n,
    }


def load_all_languages(test_dir: Path, use_nfc: bool) -> dict[str, dict[str, float]]:
    files = sorted(test_dir.glob("test_*_full.json"))
    if not files:
        raise FileNotFoundError(f"Не найдено файлов test_*_full.json в {test_dir}")

    results: dict[str, dict[str, float]] = {}
    for p in files:
        m = re.search(r"test_([a-z]{2,4})_ep\d+_full\.json$", p.name)
        lang = m.group(1) if m else p.stem.split("_")[1]
        results[lang] = compute_lang_metrics(p, use_nfc=use_nfc)
    return results


def load_train_counts(train_txt: Path | None) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not train_txt or not train_txt.exists():
        return counts
    with train_txt.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_lang = (line.split("\t") if "\t" in line else line.split())[0]
            short = raw_lang.split("[")[-1].rstrip("]") if "[" in raw_lang else raw_lang
            counts[short] = counts.get(short, 0) + 1
    return counts


def compute_macro(per_lang: dict[str, dict[str, float]]) -> dict[str, float]:
    keys = ("word_acc", "unlab_wa", "morph_f1", "unlab_f1", "char_acc", "halluc_rate")
    n_langs = len(per_lang)
    return {k: sum(v[k] for v in per_lang.values()) / n_langs for k in keys}


def plot_macro_panel(ax: plt.Axes, macro: dict[str, float], n_langs: int) -> None:
    metrics = [
        ("Word Accuracy", macro["word_acc"], C_BLUE),
        ("Unlabeled Word Acc", macro["unlab_wa"], C_DARK),
        ("Morpheme F1", macro["morph_f1"], C_TEAL),
        ("Unlabeled Morph F1", macro["unlab_f1"], "#14B8A6"),
        ("Char Accuracy", macro["char_acc"], C_INDIGO),
    ]
    labels = [m[0] for m in metrics]
    values = [m[1] for m in metrics]
    colors = [m[2] for m in metrics]
    y = np.arange(len(labels))

    bars = ax.barh(y, values, height=0.58, color=colors, edgecolor="none", zorder=3)
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 109)
    ax.set_xlabel("Score (%)")
    ax.set_title(f"A. Macro-Average Metrics ({n_langs} Languages)", pad=10, loc="left")
    style_axes(ax, "x")

    for bar, val in zip(bars, values):
        ax.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#1E293B",
        )

    tag_gap = macro["unlab_wa"] - macro["word_acc"]
    callout = (
        f"Hallucination Rate: {macro['halluc_rate']:.2f}%\n"
        f"Tagset Gap (Unl WA − WA): +{tag_gap:.2f} pp"
    )
    ax.text(
        0.98,
        0.06,
        callout,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.8,
        color="#1E293B",
        bbox=dict(
            boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9
        ),
    )


def plot_top_panel(
    ax: plt.Axes,
    per_lang: dict[str, dict[str, float]],
    macro: dict[str, float],
    top_k: int = 6,
) -> None:
    ranked = sorted(per_lang.items(), key=lambda kv: kv[1]["word_acc"], reverse=True)[
        :top_k
    ]
    labels = [LANG_NAMES.get(l, l) for l, _ in ranked]
    wa_vals = [m["word_acc"] for _, m in ranked]
    f1_vals = [m["morph_f1"] for _, m in ranked]

    y = np.arange(len(ranked))
    h = 0.36

    b1 = ax.barh(y - h / 2, wa_vals, height=h, color=C_BLUE, label="Word Acc", zorder=3)
    b2 = ax.barh(
        y + h / 2, f1_vals, height=h, color=C_TEAL, label="Morpheme F1", zorder=3
    )

    ax.axvline(
        macro["word_acc"],
        color=C_BLUE,
        linestyle=":",
        linewidth=1.3,
        alpha=0.85,
        zorder=2,
    )
    ax.axvline(
        macro["morph_f1"],
        color=C_TEAL,
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        zorder=2,
    )

    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(40, 108)
    ax.set_xlabel("Score (%)")
    ax.set_title(f"B. Top-{top_k} Strongest Languages", pad=10, loc="left")
    style_axes(ax, "x")

    for bar, val in zip(b1, wa_vals):
        ax.text(
            val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=8.5,
            color=C_DARK,
            fontweight="bold",
        )
    for bar, val in zip(b2, f1_vals):
        ax.text(
            val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=8.5,
            color="#115E59",
        )

    handles = [
        Patch(facecolor=C_BLUE, label="Word Acc"),
        Patch(facecolor=C_TEAL, label="Morpheme F1"),
        Line2D(
            [0],
            [0],
            color=C_BLUE,
            lw=1.3,
            ls=":",
            label=f"Macro WA ({macro['word_acc']:.1f}%)",
        ),
        Line2D(
            [0],
            [0],
            color=C_TEAL,
            lw=1.3,
            ls="--",
            label=f"Macro F1 ({macro['morph_f1']:.1f}%)",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.3)


def plot_low_resource_panel(
    ax: plt.Axes,
    per_lang: dict[str, dict[str, float]],
    macro: dict[str, float],
    low_langs: list[str],
    train_counts: dict[str, int],
) -> None:
    present = [l for l in low_langs if l in per_lang]
    present = sorted(present, key=lambda l: per_lang[l]["word_acc"], reverse=True)

    labels = []
    for l in present:
        base = LANG_NAMES.get(l, l)
        if l in train_counts:
            labels.append(f"{base}\ntrain={train_counts[l]:,}")
        else:
            labels.append(f"{base}\ntest={int(per_lang[l]['n']):,}")

    wa_vals = [per_lang[l]["word_acc"] for l in present]
    uwa_vals = [per_lang[l]["unlab_wa"] for l in present]
    f1_vals = [per_lang[l]["morph_f1"] for l in present]

    x = np.arange(len(present))
    w = 0.25

    b1 = ax.bar(x - w, wa_vals, width=w, color=C_AMBER, label="Word Acc", zorder=3)
    b2 = ax.bar(
        x,
        uwa_vals,
        width=w,
        color="#F59E0B",
        alpha=0.75,
        label="Unlabeled WA",
        zorder=3,
    )
    b3 = ax.bar(x + w, f1_vals, width=w, color=C_TEAL, label="Morpheme F1", zorder=3)

    ax.axhline(macro["word_acc"], color=C_BLUE, linestyle=":", linewidth=1.4, zorder=2)
    ax.axhline(macro["morph_f1"], color=C_TEAL, linestyle="--", linewidth=1.4, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Score (%)")
    ax.set_title(
        "C. Low-Resource Languages vs. 18-Lang Macro Average", pad=10, loc="left"
    )
    style_axes(ax, "y")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.1,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#1E293B",
            )

    handles = [
        Patch(facecolor=C_AMBER, label="Word Acc"),
        Patch(facecolor="#F59E0B", alpha=0.75, label="Unlabeled WA"),
        Patch(facecolor=C_TEAL, label="Morpheme F1"),
        Line2D(
            [0],
            [0],
            color=C_BLUE,
            lw=1.4,
            ls=":",
            label=f"18-lang Macro WA ({macro['word_acc']:.1f}%)",
        ),
        Line2D(
            [0],
            [0],
            color=C_TEAL,
            lw=1.4,
            ls="--",
            label=f"18-lang Macro F1 ({macro['morph_f1']:.1f}%)",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.0, ncol=2)


def plot_all18_panel(
    ax: plt.Axes,
    per_lang: dict[str, dict[str, float]],
    macro: dict[str, float],
    low_set: set[str],
) -> None:
    ranked = sorted(per_lang.items(), key=lambda kv: kv[1]["word_acc"], reverse=True)
    langs = [l for l, _ in ranked]
    wa_vals = [m["word_acc"] for _, m in ranked]
    uwa_vals = [m["unlab_wa"] for _, m in ranked]
    f1_vals = [m["morph_f1"] for _, m in ranked]
    colors = [C_AMBER if l in low_set else C_BLUE for l in langs]

    y = np.arange(len(langs))
    ax.barh(y, wa_vals, height=0.64, color=colors, alpha=0.90, zorder=3)
    ax.scatter(uwa_vals, y, color=C_ROSE, s=26, zorder=4, label="Unlabeled WA")
    ax.scatter(
        f1_vals, y, color=C_TEAL, marker="D", s=24, zorder=4, label="Morpheme F1"
    )
    ax.axvline(macro["word_acc"], color=C_SLATE, linestyle=":", linewidth=1.3, zorder=2)

    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels([f"{l}" for l in langs], fontsize=8.8)
    ax.set_xlim(35, 105)
    ax.set_xlabel("Score (%)")
    ax.set_title(
        "D. All 18 Languages Overview (Word Acc, Unlabeled WA & F1)", pad=10, loc="left"
    )
    style_axes(ax, "x")

    for yi, (wa, f1) in enumerate(zip(wa_vals, f1_vals)):
        xmax = max(wa, f1, uwa_vals[yi])
        ax.text(
            xmax + 1.0, yi, f"{wa:.1f}%", va="center", fontsize=7.8, color="#334155"
        )

    handles = [
        Patch(facecolor=C_BLUE, alpha=0.9, label="Word Acc (Standard)"),
        Patch(facecolor=C_AMBER, alpha=0.9, label="Word Acc (Low-Resource)"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=C_ROSE,
            markersize=6,
            label="Unlabeled WA",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor=C_TEAL,
            markersize=5.5,
            label="Morpheme F1",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path(
            "cluster_results/LLM-Morphseg-Research/outputs/2026-12-16/19-28-38_multilang-18-root/test"
        ),
        help="Папка с файлами test_<lang>_ep000_full.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("plots/multi18_4b"),
        help="Куда сохранить графики",
    )
    parser.add_argument(
        "--train-txt",
        type=Path,
        default=Path("data/private/multi18-roots/1/train.txt"),
        help="Опционально: train.txt для подписей числа примеров у малоресурсных языков",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Qwen3-4B LoRA — Multilingual Morpheme Segmentation (multi18-roots, OOV roots)",
    )
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--low-resource", nargs="+", default=DEFAULT_LOW_RESOURCE)
    parser.add_argument(
        "--nfc",
        action="store_true",
        help="Пересчитать метрики в NFC (убирает артефакт mal/kan)",
    )
    args = parser.parse_args()

    apply_style()
    per_lang = load_all_languages(args.test_dir, use_nfc=args.nfc)
    macro = compute_macro(per_lang)
    train_counts = load_train_counts(args.train_txt)
    low_set = set(args.low_resource)

    # Печать таблицы в консоль для быстрой сверки
    mode_tag = "NFC-normalized" if args.nfc else "raw"
    print(f"\n=== Loaded {len(per_lang)} languages ({mode_tag}) ===")
    print(
        f"{'LANG':<5} | {'N':>6} | {'WA%':>6} | {'UNL_WA%':>7} | {'F1%':>6} | {'UNL_F1%':>7} | {'CHAR%':>6} | {'HALLUC%':>7}"
    )
    print("-" * 68)
    for l, m in sorted(
        per_lang.items(), key=lambda kv: kv[1]["word_acc"], reverse=True
    ):
        mark = "*" if l in low_set else " "
        print(
            f"{l:<4}{mark} | {int(m['n']):>6} | {m['word_acc']:>5.2f}% | {m['unlab_wa']:>6.2f}% | "
            f"{m['morph_f1']:>5.2f}% | {m['unlab_f1']:>6.2f}% | {m['char_acc']:>5.2f}% | {m['halluc_rate']:>6.2f}%"
        )
    print("-" * 68)
    print(
        f"{'MACRO':<5} | {'—':>6} | {macro['word_acc']:>5.2f}% | {macro['unlab_wa']:>6.2f}% | "
        f"{macro['morph_f1']:>5.2f}% | {macro['unlab_f1']:>6.2f}% | {macro['char_acc']:>5.2f}% | {macro['halluc_rate']:>6.2f}%"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    subtitle = f"Evaluation mode: {mode_tag} | Macro Word Acc = {macro['word_acc']:.2f}%, Macro F1 = {macro['morph_f1']:.2f}%"

    # 1. Единый дашборд (2x2)
    fig = plt.figure(figsize=(15.5, 10.8))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.25], wspace=0.28, hspace=0.32)
    plot_macro_panel(fig.add_subplot(gs[0, 0]), macro, len(per_lang))
    plot_top_panel(fig.add_subplot(gs[0, 1]), per_lang, macro, top_k=args.top_k)
    plot_low_resource_panel(
        fig.add_subplot(gs[1, 0]), per_lang, macro, args.low_resource, train_counts
    )
    plot_all18_panel(fig.add_subplot(gs[1, 1]), per_lang, macro, low_set)

    fig.suptitle(args.title, fontsize=14.5, fontweight="bold", y=0.985, color="#0F172A")
    fig.text(0.5, 0.952, subtitle, ha="center", fontsize=10.2, color=C_SLATE)

    fig.savefig(args.out_dir / "multi18_dashboard.png", dpi=220, bbox_inches="tight")
    fig.savefig(args.out_dir / "multi18_dashboard.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. Три отдельных графика (удобно вставлять в слайды или кидать в мессенджер по одному)
    for fname, figsize, draw_fn in (
        (
            "01_macro_metrics.png",
            (7.4, 4.4),
            lambda ax: plot_macro_panel(ax, macro, len(per_lang)),
        ),
        (
            "02_top_languages.png",
            (7.8, 4.8),
            lambda ax: plot_top_panel(ax, per_lang, macro, top_k=args.top_k),
        ),
        (
            "03_low_resource.png",
            (8.2, 4.8),
            lambda ax: plot_low_resource_panel(
                ax, per_lang, macro, args.low_resource, train_counts
            ),
        ),
    ):
        fig_s, ax_s = plt.subplots(figsize=figsize)
        draw_fn(ax_s)
        fig_s.tight_layout()
        fig_s.savefig(args.out_dir / fname, dpi=220, bbox_inches="tight")
        plt.close(fig_s)

    print(f"\n[SAVED] Dashboard + 3 standalone plots -> {args.out_dir}")


if __name__ == "__main__":
    main()
