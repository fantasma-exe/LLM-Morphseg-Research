#!/usr/bin/env python3
"""Подсчёт строк с пробелами внутри слов/разборов (без вывода самих слов)."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

_LANG_CODE_RE = re.compile(r"^[a-z]{2,3}$")
_TAG_TOKEN_RE = re.compile(r":[A-Z]+(?:/|$)")


def _reconstruct_morph(morph: str) -> str:
    parts = []
    for seg in morph.split("/"):
        if ":" not in seg:
            return ""
        text, _ = seg.rsplit(":", 1)
        parts.append(text)
    return "".join(parts)


def _parse_txt_line(line: str, default_lang: str = "") -> tuple[str, str, str]:
    if "\t" in line:
        tab_parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(tab_parts) == 3:
            return tab_parts[0], tab_parts[1], tab_parts[2]
        if len(tab_parts) == 2:
            left, right = tab_parts
            if not default_lang and " " in left:
                maybe_lang, rest = left.split(None, 1)
                if _LANG_CODE_RE.match(maybe_lang):
                    return maybe_lang, rest.strip(), right
            return default_lang, left, right

    parts = line.split()
    if len(parts) == 2:
        return default_lang, parts[0], parts[1]
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) < 2:
        raise ValueError(f"too few tokens: {len(parts)}")

    row_lang = default_lang
    rest = parts
    if not default_lang and _LANG_CODE_RE.match(parts[0]):
        row_lang = parts[0]
        rest = parts[1:]

    for k in range(1, len(rest)):
        cand_word = " ".join(rest[:k])
        cand_morph = " ".join(rest[k:])
        rec = _reconstruct_morph(cand_morph)
        if rec and (
            rec == cand_word or rec.replace(" ", "") == cand_word.replace(" ", "")
        ):
            return row_lang, cand_word, cand_morph

    for k in range(1, len(rest)):
        if _TAG_TOKEN_RE.search(rest[k]):
            return row_lang, " ".join(rest[:k]), " ".join(rest[k:])

    raise ValueError(f"unparseable line ({len(parts)} tokens)")


def check_file(path: Path) -> None:
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    total_err = 0

    with path.open(encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            gt3 = len(line.split()) > 3
            try:
                lang, word, morph = _parse_txt_line(line)
            except ValueError:
                total_err += 1
                stats["<ERR>"]["parse_err"] += 1
                stats["<ERR>"]["total"] += 1
                continue

            lang = lang or "default"
            c = stats[lang]
            c["total"] += 1
            if gt3:
                c["gt3_toks"] += 1
            if " " in word:
                c["word_sp"] += 1
            if " " in morph:
                c["morph_sp"] += 1

            rec = _reconstruct_morph(morph)
            if rec != word and rec.replace(" ", "") != word.replace(" ", ""):
                c["bad_rec"] += 1

    affected = {
        lang: c
        for lang, c in stats.items()
        if c["gt3_toks"] or c["word_sp"] or c["morph_sp"] or c["parse_err"]
    }

    total_rows = sum(c["total"] for c in stats.values())
    total_gt3 = sum(c["gt3_toks"] for c in stats.values())
    total_wsp = sum(c["word_sp"] for c in stats.values())
    total_msp = sum(c["morph_sp"] for c in stats.values())

    print(
        f"\n=== {path} (total={total_rows}, gt3_toks={total_gt3}, word_sp={total_wsp}, morph_sp={total_msp}, parse_err={total_err}) ==="
    )
    if not affected:
        print("  Чисто: строк с пробелами внутри слов/разборов нет.")
        return

    print(
        f"{'Lang':<8} | {'total':>7} | {'gt3_toks':>8} | {'word_sp':>7} | "
        f"{'morph_sp':>8} | {'word_sp%':>8} | {'bad_rec':>7} | {'parse_err':>9}"
    )
    print("-" * 82)
    for lang in sorted(affected):
        c = affected[lang]
        pct = 100.0 * c["word_sp"] / max(1, c["total"])
        print(
            f"{lang:<8} | {c['total']:>7} | {c['gt3_toks']:>8} | {c['word_sp']:>7} | "
            f"{c['morph_sp']:>8} | {pct:>7.2f}% | {c['bad_rec']:>7} | {c['parse_err']:>9}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/private"))
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["multi18-roots", "multi14-roots", "multi18-random", "multi25-random"],
    )
    parser.add_argument("--folds", nargs="+", default=["1"])
    args = parser.parse_args()

    for bench in args.benchmarks:
        for fold in args.folds:
            fold_dir = args.data_dir / bench / fold
            if not fold_dir.exists():
                continue
            for file_path in sorted(fold_dir.iterdir()):
                if file_path.is_file():
                    check_file(file_path)


if __name__ == "__main__":
    main()
