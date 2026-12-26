import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

DATA_DIR = Path("data/private")
TOKENIZER_PATH = "model/Qwen/Qwen3-32B"
BENCHMARKS = ["multi14-roots", "multi18-random", "multi18-roots", "multi25-random"]
MAX_TOK_SAMPLE_PER_LANG = 300


def sanitize_metadata(obj, key_name: str = ""):
    """Оставляет только структуру, коды языков и имена тегов, вырезая любые примеры слов."""
    sensitive_keys = {
        "example",
        "examples",
        "sample",
        "samples",
        "word",
        "words",
        "morph",
    }
    if key_name.lower() in sensitive_keys:
        return "<REDACTED>"
    if isinstance(obj, dict):
        return {str(k): sanitize_metadata(v, str(k)) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > 30:
            return f"<list len={len(obj)}>"
        return [sanitize_metadata(v, key_name) for v in obj]
    if isinstance(obj, str) and len(obj) > 25:
        return f"<str len={len(obj)}>"
    return obj


def audit_metadata_files() -> None:
    print("=" * 80)
    print("МЕТАДАННЫЕ В data/ (санитизированный вид)")
    print("=" * 80)
    for meta_path in sorted(DATA_DIR.glob("*.json")):
        with meta_path.open(encoding="utf-8") as f:
            raw = json.load(f)
        safe = sanitize_metadata(raw)
        print(f"\n--- {meta_path.name} ---")
        print(json.dumps(safe, ensure_ascii=False, indent=2))


def parse_line(line: str, fallback_lang: str = "unknown") -> tuple[str, str, str]:
    """Поддерживает 2 колонки (word, morph) и 3 колонки (lang, word, morph или word, morph, lang)."""
    parts = line.rstrip("\n").split("\t")
    if len(parts) == 2:
        return fallback_lang, parts[0].strip(), parts[1].strip()
    if len(parts) >= 3:
        if ":" in parts[1]:
            return parts[2].strip(), parts[0].strip(), parts[1].strip()
        if ":" in parts[2]:
            return parts[0].strip(), parts[1].strip(), parts[2].strip()
    raise ValueError(f"Неожиданный формат колонок (n={len(parts)})")


def infer_split_and_lang(stem: str) -> tuple[str, str]:
    """Определяет сплит и язык по имени файла (например, 'train', 'rus.train', 'train_bel')."""
    lower = stem.lower()
    for split in ("train", "val", "dev", "test"):
        if lower == split:
            return split, "unknown"
        if lower.startswith(f"{split}.") or lower.startswith(f"{split}_"):
            return split, stem[len(split) + 1 :]
        if lower.endswith(f".{split}") or lower.endswith(f"_{split}"):
            return split, stem[: -(len(split) + 1)]
    return stem, "unknown"


def audit_benchmark(
    bench_name: str, fold: str = "1"
) -> dict[str, list[tuple[str, str]]]:
    fold_dir = DATA_DIR / bench_name / fold
    if not fold_dir.exists():
        return {}

    counts = defaultdict(Counter)
    train_tags = defaultdict(set)
    eval_tags = defaultdict(set)
    tag_freq = defaultdict(Counter)
    word_lens = defaultdict(list)
    morph_counts = defaultdict(list)
    tok_samples: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for file_path in sorted(fold_dir.iterdir()):
        if not file_path.is_file():
            continue
        split, fallback_lang = infer_split_and_lang(file_path.stem)
        with file_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                lang, word, morph = parse_line(line, fallback_lang=fallback_lang)
                counts[lang][split] += 1

                parts = [p for p in morph.split("/") if ":" in p]
                tags = [p.rsplit(":", 1)[1].strip() for p in parts]
                tag_freq[lang].update(tags)

                if split == "train":
                    train_tags[lang].update(tags)
                else:
                    eval_tags[lang].update(tags)

                word_lens[lang].append(len(word))
                morph_counts[lang].append(len(parts))

                if len(tok_samples[lang]) < MAX_TOK_SAMPLE_PER_LANG:
                    tok_samples[lang].append((word, morph))

    splits = sorted({s for c in counts.values() for s in c})
    print(f"\n{'=' * 95}")
    print(f"BENCHMARK: {bench_name} (fold {fold}) | Языков: {len(counts)}")
    print(f"{'=' * 95}")
    header = (
        f"{'Lang':<8} | "
        + " | ".join(f"{s:>7}" for s in splits)
        + " | {'len(p95)':>8} | {'morph':>5} | {'X%':>5} | UnseenEvalTags | TrainTags"
    )
    print(header)
    print("-" * len(header))

    totals = Counter()
    for lang in sorted(counts):
        for s in splits:
            totals[s] += counts[lang][s]
        p95_len = int(np.percentile(word_lens[lang], 95)) if word_lens[lang] else 0
        avg_morph = float(np.mean(morph_counts[lang])) if morph_counts[lang] else 0.0
        total_t = sum(tag_freq[lang].values()) or 1
        x_pct = 100.0 * tag_freq[lang].get("X", 0) / total_t
        unseen = sorted(eval_tags[lang] - train_tags[lang])
        unseen_str = ",".join(unseen) if unseen else "-"
        tags_str = ",".join(sorted(train_tags[lang] | eval_tags[lang]))

        row = (
            f"{lang:<8} | "
            + " | ".join(f"{counts[lang][s]:>7}" for s in splits)
            + f" | {p95_len:>8} | {avg_morph:>5.2f} | {x_pct:>4.1f}% | {unseen_str:<14} | {tags_str}"
        )
        print(row)

    print("-" * len(header))
    print(f"{'TOTAL':<8} | " + " | ".join(f"{totals[s]:>7}" for s in splits))

    if "train" in totals and totals["train"] > 0:
        train_sizes = [counts[l]["train"] for l in counts if counts[l]["train"] > 0]
        if train_sizes:
            ratio = max(train_sizes) / max(1, min(train_sizes))
            print(
                f"Train imbalance (max/min): {ratio:.1f}x "
                f"(min={min(train_sizes)}, max={max(train_sizes)})"
            )

    return tok_samples


def audit_tokenization_stats(samples_by_lang: dict[str, list[tuple[str, str]]]) -> None:
    if not Path(TOKENIZER_PATH).exists() or not samples_by_lang:
        return
    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH, local_files_only=True)

    print(f"\n{'=' * 95}")
    print("ТОКЕНИЗАЦИЯ QWEN3 (только агрегированные числа, без слов и токенов)")
    print(f"{'=' * 95}")
    header = (
        f"{'Lang':<8} | {'n_samp':>6} | {'tok/char':>8} | "
        f"{'bracket_merge%':>14} | {'clean_inp_p95':>13} | {'target_max_tok':>14}"
    )
    print(header)
    print("-" * len(header))

    for lang in sorted(samples_by_lang):
        pairs = samples_by_lang[lang]
        ratios = []
        merges = 0
        clean_inp_lens = []
        target_lens = []

        for word, morph in pairs:
            spaced = " ".join(word)
            spaced_ids = tok.encode(spaced, add_special_tokens=False)
            ratios.append(len(spaced_ids) / max(1, len(word)))

            old_toks = tok.tokenize(f"Word: {word} ({spaced})")
            if any(
                (t.startswith("(") and len(t) > 1) or (t.endswith(")") and len(t) > 1)
                for t in old_toks
            ):
                merges += 1

            clean_prompt = f"Language: {lang}\nWord: {word}\nLetters: {spaced}\nAnswer:"
            clean_inp_lens.append(
                len(tok.encode(clean_prompt, add_special_tokens=False))
            )
            target_lens.append(len(tok.encode(morph, add_special_tokens=False)))

        print(
            f"{lang:<8} | {len(pairs):>6} | {np.mean(ratios):>8.2f} | "
            f"{100.0 * merges / len(pairs):>13.1f}% | "
            f"{int(np.percentile(clean_inp_lens, 95)):>13} | {max(target_lens):>14}"
        )


if __name__ == "__main__":
    audit_metadata_files()
    merged_samples: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for bench in BENCHMARKS:
        bench_samples = audit_benchmark(bench, fold="1")
        for lang, pairs in bench_samples.items():
            if len(merged_samples[lang]) < MAX_TOK_SAMPLE_PER_LANG:
                need = MAX_TOK_SAMPLE_PER_LANG - len(merged_samples[lang])
                merged_samples[lang].extend(pairs[:need])
    audit_tokenization_stats(merged_samples)
