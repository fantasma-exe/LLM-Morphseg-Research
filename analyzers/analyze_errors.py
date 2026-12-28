#!/usr/bin/env python3
"""Локальный анализ галлюцинаций (mal/kan) и путаницы тегов (swe и др.)."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def parse_morphs(s: str) -> tuple[list[tuple[str, str]], bool]:
    """Разбирает 'a:ROOT/b:SUFF' -> ([(a, ROOT), (b, SUFF)], format_ok)."""
    if not s:
        return [], False
    out: list[tuple[str, str]] = []
    ok = True
    for part in s.split("/"):
        if ":" not in part:
            ok = False
            out.append((part, ""))
            continue
        morph, tag = part.rsplit(":", 1)
        if not morph or not tag:
            ok = False
        out.append((morph, tag))
    return out, ok


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def strip_zw(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return s.replace("\u200c", "").replace("\u200d", "")


def load_records(test_dir: Path, lang: str) -> tuple[list[dict], int | None]:
    full_files = sorted(test_dir.glob(f"*_{lang}_ep*_full.json"))
    if full_files:
        data = json.loads(full_files[-1].read_text(encoding="utf-8"))
        return data["examples"], data.get("n_total", len(data["examples"]))

    err_files = sorted(test_dir.glob(f"*_{lang}_ep*_errors.json"))
    if err_files:
        return json.loads(err_files[-1].read_text(encoding="utf-8")), None

    raise FileNotFoundError(f"Не найдены JSON-файлы для языка '{lang}' в {test_dir}")


def classify_hallucination(
    word: str,
    pred: str,
    valid_tags: set[str],
    pred_tok_len: int | None = None,
    max_new_tokens: int = 128,
) -> str:
    if not pred.strip():
        return "empty_pred"

    parts, fmt_ok = parse_morphs(pred)
    rec = "".join(m for m, _ in parts)
    tags = [t for _, t in parts]

    # 1. Явный упор в max_new_tokens (если передан токенизатор)
    if pred_tok_len is not None and pred_tok_len >= max_new_tokens - 1:
        return f"hit_max_tokens(>={max_new_tokens - 1})"

    # 2. Символы совпали 1-в-1, но сломался тег (утечка чужого тега / пустой тег)
    if rec == word:
        bad_tags = [t for t in tags if t not in valid_tags]
        if bad_tags:
            return f"invalid_tag_only({','.join(sorted(set(bad_tags)))})"
        return "format_glitch_same_chars"

    # 3. Обрыв формата в хвосте (часто признак max_new_tokens даже без токенизатора)
    last_m, last_t = parts[-1]
    if (not fmt_ok or last_t not in valid_tags) and word.startswith(
        "".join(m for m, _ in parts[:-1])
    ):
        return "cutoff_broken_tail"

    # 4. Только невидимые символы ZWJ/ZWNJ или NFC/NFD
    if strip_zw(rec) == strip_zw(word):
        return "unicode_zwj_or_nfc_only"

    # 5. Валидный формат, но модель остановилась раньше конца слова
    if fmt_ok and word.startswith(rec) and len(rec) < len(word):
        return "stopped_early_prefix"

    # 6. Зацикливание / лишние символы
    if len(rec) > len(word):
        return "longer_or_repetition"

    # 7. Мелкий дрейф символов (диакритики / 1-2 буквы)
    dist = levenshtein(rec, word)
    if dist <= 2:
        return f"char_drift_ed{dist}"

    return "other_mismatch"


def analyze_hallucinations(
    lang: str,
    records: list[dict],
    n_total: int | None,
    tokenizer=None,
    max_new_tokens: int = 128,
    show_examples: int = 0,
) -> None:
    valid_tags = {t for r in records for _, t in parse_morphs(r["target"])[0] if t}
    fails = [r for r in records if not r.get("reconstructs", True)]
    oks = [r for r in records if r.get("reconstructs", True)]

    denom = n_total or len(records)
    print(
        f"\n=== [{lang}] ГАЛЛЮЦИНАЦИИ: {len(fails)} / {denom} ({100 * len(fails) / max(1, denom):.2f}%) ==="
    )
    if not fails:
        return

    buckets: Counter[str] = Counter()
    examples_by_bucket: dict[str, list[dict]] = defaultdict(list)
    fail_word_lens: list[int] = []
    fail_tok_lens: list[int] = []

    for r in fails:
        tok_len = (
            len(tokenizer.encode(r["pred"], add_special_tokens=False))
            if tokenizer
            else None
        )
        if tok_len is not None:
            fail_tok_lens.append(tok_len)
        fail_word_lens.append(len(r["word"]))

        bucket = classify_hallucination(
            r["word"], r["pred"], valid_tags, tok_len, max_new_tokens
        )
        buckets[bucket] += 1
        if len(examples_by_bucket[bucket]) < show_examples:
            examples_by_bucket[bucket].append({**r, "tok_len": tok_len})

    ok_lens = [len(r["word"]) for r in oks]
    avg_fail = sum(fail_word_lens) / len(fail_word_lens)
    avg_ok = sum(ok_lens) / max(1, len(ok_lens))
    print(
        f"Длина слова (символы): fail avg={avg_fail:.1f}, max={max(fail_word_lens)} "
        f"| ok avg={avg_ok:.1f}, max={max(ok_lens) if ok_lens else 0}"
    )
    if fail_tok_lens:
        near_cap = sum(1 for x in fail_tok_lens if x >= max_new_tokens - 1)
        print(
            f"Длина pred (токены):   avg={sum(fail_tok_lens) / len(fail_tok_lens):.1f}, "
            f"max={max(fail_tok_lens)}, hit_cap(>={max_new_tokens - 1})={near_cap}"
        )

    print(f"\n{'Категория':<36} | {'Кол-во':>6} | {'Доля':>6}")
    print("-" * 55)
    for bucket, cnt in buckets.most_common():
        print(f"{bucket:<36} | {cnt:>6} | {100 * cnt / len(fails):>5.1f}%")

    if show_examples > 0:
        print("\n--- Примеры (локально) ---")
        for bucket, _ in buckets.most_common():
            print(f"\n[{bucket}]")
            for ex in examples_by_bucket[bucket]:
                tinfo = f" (tok={ex['tok_len']})" if ex["tok_len"] is not None else ""
                print(f"  word:   {ex['word']!r}")
                print(f"  target: {ex['target']!r}")
                print(f"  pred:   {ex['pred']!r}{tinfo}")


def analyze_tag_confusions(
    lang: str,
    records: list[dict],
    n_total: int | None,
    show_examples: int = 0,
) -> None:
    errors = [r for r in records if not r.get("correct", False)]
    recon_fail = 0
    boundary_err = 0
    tag_only_err = 0

    pair_counts: Counter[tuple[str, str]] = Counter()
    morph_by_pair: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    examples_by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for r in errors:
        if not r.get("reconstructs", True):
            recon_fail += 1
            continue
        t_parts, _ = parse_morphs(r["target"])
        p_parts, _ = parse_morphs(r["pred"])

        t_morphs = [m for m, _ in t_parts]
        p_morphs = [m for m, _ in p_parts]

        if t_morphs != p_morphs:
            boundary_err += 1
            continue

        tag_only_err += 1
        for (m, t_tag), (_, p_tag) in zip(t_parts, p_parts):
            if t_tag != p_tag:
                pair = (t_tag, p_tag)
                pair_counts[pair] += 1
                morph_by_pair[pair][m] += 1
                if len(examples_by_pair[pair]) < show_examples:
                    examples_by_pair[pair].append(r)

    denom = n_total or len(records)
    print(f"\n=== [{lang}] РАЗБОР ОШИБОК (n_total={denom}, errors={len(errors)}) ===")
    print(
        f"  recon_fail (галлюцинации):          {recon_fail:>5} ({100 * recon_fail / max(1, denom):.2f}% от всех слов)"
    )
    print(
        f"  wrong_boundaries (границы не те):   {boundary_err:>5} ({100 * boundary_err / max(1, denom):.2f}% от всех слов)"
    )
    print(
        f"  exact_boundaries_wrong_tag (теги):  {tag_only_err:>5} ({100 * tag_only_err / max(1, denom):.2f}% от всех слов)"
    )

    if not pair_counts:
        return

    total_tag_swaps = sum(pair_counts.values())
    print(
        f"\nМатрица путаницы тегов на словах с ИДЕАЛЬНЫМИ границами (всего замен: {total_tag_swaps}):"
    )
    print(f"{'GOLD -> PRED':<24} | {'Кол-во':>6} | {'Доля':>6}")
    print("-" * 43)
    for (g, p), cnt in pair_counts.most_common():
        print(f"{g + ' -> ' + p:<24} | {cnt:>6} | {100 * cnt / total_tag_swaps:>5.1f}%")

    if show_examples > 0:
        print("\n--- Топ морфем и примеров по парам (локально) ---")
        for pair, _ in pair_counts.most_common(6):
            g, p = pair
            top_m = ", ".join(
                f"{m}({c})" for m, c in morph_by_pair[pair].most_common(8)
            )
            print(f"\n[{g} -> {p}] топ морфем: {top_m}")
            for ex in examples_by_pair[pair][:show_examples]:
                print(f"  word={ex['word']} | gold={ex['target']} | pred={ex['pred']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("test_dir", type=Path, help="Папка test с test_*_full.json")
    parser.add_argument("--halluc-langs", nargs="+", default=["mal", "kan"])
    parser.add_argument("--tag-langs", nargs="+", default=["swe", "dan", "slv", "rus"])
    parser.add_argument(
        "--tokenizer", type=str, default=None, help="Путь к токенизатору (опционально)"
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--show-examples", type=int, default=0, help="Сколько примеров вывести локально"
    )
    args = parser.parse_args()

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    for lang in args.halluc_langs:
        records, n_total = load_records(args.test_dir, lang)
        analyze_hallucinations(
            lang, records, n_total, tokenizer, args.max_new_tokens, args.show_examples
        )

    for lang in args.tag_langs:
        records, n_total = load_records(args.test_dir, lang)
        analyze_tag_confusions(lang, records, n_total, args.show_examples)


if __name__ == "__main__":
    main()
