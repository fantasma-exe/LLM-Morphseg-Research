import json
from collections import defaultdict
from pathlib import Path
from transformers import AutoTokenizer


def parse_morphemes_with_tags(target_str: str) -> list[tuple[str, str]]:
    """Извлекает список (морфема, ТЕГ) из строки 'пере:PREF/смотр:ROOT/е:SUFF/ть:END'."""
    result = []
    for part in target_str.split("/"):
        if ":" in part:
            morph, tag = part.split(":", 1)
            result.append((morph, tag))
    return result


def get_morph_spans(
    morphemes_with_tags: list[tuple[str, str]],
) -> list[tuple[int, int, str, str]]:
    """Возвращает символьные спаны (start, end, morph, tag) для каждой морфемы."""
    spans = []
    pos = 0
    for morph, tag in morphemes_with_tags:
        spans.append((pos, pos + len(morph), morph, tag))
        pos += len(morph)
    return spans


def analyze_dataset(
    txt_path: str,
    tokenizer,
    full_json_path: str | None = None,
    sample_examples: int = 5,
):
    # Подгружаем предсказания модели, если передан *_full.json
    pred_map: dict[str, tuple[str, bool]] = {}
    if full_json_path and Path(full_json_path).exists():
        data = json.loads(Path(full_json_path).read_text(encoding="utf-8"))
        for ex in data.get("examples", []):
            pred_map[ex["word"]] = (ex["pred"], ex["correct"])

    total_words = 0
    total_boundaries = 0
    violated_boundaries = 0
    words_with_violation = 0

    clean_words_total, clean_words_correct = 0, 0
    violated_words_total, violated_words_correct = 0, 0

    # Статистика по типам морфем:
    # tag -> [total_instances, violated_instances]
    tag_boundary_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    # Для подсчёта F1 по тегам в двух корзинах (clean vs violated):
    # bucket -> tag -> [tp, fp, fn]
    f1_stats: dict[str, dict[str, list[int]]] = {
        "clean": defaultdict(lambda: [0, 0, 0]),
        "violated": defaultdict(lambda: [0, 0, 0]),
    }

    worst_examples = []

    with open(txt_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "\t" not in line:
                continue
            word, target = line.split("\t", 1)
            gold_items = parse_morphemes_with_tags(target)
            if len(gold_items) <= 1:
                continue

            gold_spans = get_morph_spans(gold_items)
            gold_bounds = {end for (_, end, _, _) in gold_spans[:-1]}

            # Получаем точные символьные спаны BPE-токенов
            enc = tokenizer(word, add_special_tokens=False, return_offsets_mapping=True)
            offsets = enc["offset_mapping"]
            # Множество всех допустимых стыков BPE (включая начало 0 и конец len(word))
            bpe_cuts = {0, len(word)} | {end for (_, end) in offsets[:-1]}
            bpe_inner_bounds = {end for (_, end) in offsets[:-1]}

            missed = gold_bounds - bpe_inner_bounds

            total_words += 1
            total_boundaries += len(gold_bounds)
            violated_boundaries += len(missed)
            if missed:
                words_with_violation += 1

            # --- 1. Считаем BPE-нарушения для каждого типа морфемы ---
            # Морфема считается "разорванной/склеенной", если её начало ИЛИ конец
            # не совпадает с разрезом BPE-токена
            morph_is_violated: list[bool] = []
            for start, end, morph, tag in gold_spans:
                is_viol = (start not in bpe_cuts) or (end not in bpe_cuts)
                morph_is_violated.append(is_viol)
                tag_boundary_stats[tag][0] += 1
                if is_viol:
                    tag_boundary_stats[tag][1] += 1

            # --- 2. Если есть предсказания модели, считаем Word Acc и F1 по тегам ---
            if word in pred_map:
                pred_str, is_ok = pred_map[word]
                if missed:
                    violated_words_total += 1
                    violated_words_correct += int(is_ok)
                else:
                    clean_words_total += 1
                    clean_words_correct += int(is_ok)

                # Сравниваем спаны (start, end, tag) для точного F1 по каждому типу морфемы
                pred_items = parse_morphemes_with_tags(pred_str)
                pred_spans_set = {
                    (s, e, t) for (s, e, _, t) in get_morph_spans(pred_items)
                }

                for (start, end, _, tag), is_viol in zip(gold_spans, morph_is_violated):
                    bucket = "violated" if is_viol else "clean"
                    if (start, end, tag) in pred_spans_set:
                        f1_stats[bucket][tag][0] += 1  # TP
                    else:
                        f1_stats[bucket][tag][2] += 1  # FN

                # Считаем FP по предсказанным морфемам, которых нет в эталоне
                gold_spans_set = {(s, e, t) for (s, e, _, t) in gold_spans}
                for s, e, _, tag in get_morph_spans(pred_items):
                    if (s, e, tag) not in gold_spans_set:
                        # Относим FP в ту корзину, в которой находится эталонный спан
                        bucket = (
                            "violated"
                            if ((s not in bpe_cuts) or (e not in bpe_cuts))
                            else "clean"
                        )
                        f1_stats[bucket][tag][1] += 1  # FP

            if len(missed) >= 2 and len(worst_examples) < sample_examples:
                tokens = [tokenizer.decode([tid]) for tid in enc["input_ids"]]
                worst_examples.append(
                    (word, "/".join(m for m, _ in gold_items), tokens)
                )

    print(f"\n{'=' * 75}")
    print(f"Анализ файла: {txt_path}")
    print(f"{'=' * 75}")
    print(f"Многоморфемных слов: {total_words}")
    print(
        f"Boundary Crossing Rate: {violated_boundaries / max(1, total_boundaries):.2%} "
        f"({violated_boundaries}/{total_boundaries})"
    )
    print(
        f"Слов с >=1 нарушением BPE: {words_with_violation / max(1, total_words):.2%}"
    )

    if pred_map:
        print("\n--- Общая Word Accuracy по корзинам ---")
        if clean_words_total:
            print(
                f"  Без нарушений BPE (n={clean_words_total:5d}): "
                f"Acc = {clean_words_correct / clean_words_total:.2%}"
            )
        if violated_words_total:
            print(
                f"  С нарушением BPE  (n={violated_words_total:5d}): "
                f"Acc = {violated_words_correct / violated_words_total:.2%}"
            )

    print("\n--- Разбивка по типам морфем (BPE-нарушения и F1) ---")
    header = f"{'Тег':<6} | {'Всего':>7} | {'Наруш. BPE':>11} | {'F1 (чистые BPE)':>16} | {'F1 (рваные BPE)':>16} | {'Дельта F1':>10}"
    print(header)
    print("-" * len(header))

    for tag, (tot, viol) in sorted(
        tag_boundary_stats.items(), key=lambda x: -x[1][1] / max(1, x[1][0])
    ):
        viol_rate = viol / max(1, tot)

        def _calc_f1(b: str) -> float | None:
            tp, fp, fn = f1_stats[b][tag]
            denom = 2 * tp + fp + fn
            return (2 * tp / denom) if denom > 0 else None

        f1_clean = _calc_f1("clean") if pred_map else None
        f1_viol = _calc_f1("violated") if pred_map else None

        s_clean = f"{f1_clean:.2%}" if f1_clean is not None else "n/a"
        s_viol = f"{f1_viol:.2%}" if f1_viol is not None else "n/a"
        s_delta = (
            f"{(f1_viol - f1_clean):+.2%}"
            if (f1_clean is not None and f1_viol is not None)
            else "n/a"
        )

        print(
            f"{tag:<6} | {tot:>7d} | {viol_rate:>10.2%} | {s_clean:>16} | {s_viol:>16} | {s_delta:>10}"
        )


if __name__ == "__main__":
    model_path = "model/Qwen/Qwen3-32B"
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    for w in ["подводный", "překvapení", "przyjaciel", "odgovor"]:
        s = f"Word: {w} ({' '.join(w)})"
        print(w, "->", tok.tokenize(s))
    exit(0)
    # 1. Прогон БЕЗ spaced_word (чтобы увидеть просадку по тегам на рваных BPE)
    print(">>> МОДЕЛЬ БЕЗ SPACED_WORD:")
    analyze_dataset(
        txt_path="data/morphodict/morphodict-bel/1/test.txt",
        tokenizer=tok,
        full_json_path="cluster_results/2026-11-15/17-58-57_bel-ru-joint-with-code-upsample/test/test_bel_ep000_full.json",
    )
    analyze_dataset(
        txt_path="data/morphodict/morphodict-k/1/test.txt",
        tokenizer=tok,
        full_json_path="cluster_results/2026-11-15/17-58-57_bel-ru-joint-with-code-upsample/test/test_ru_ep000_full.json",
    )

    # 2. Прогон СО spaced_word (чтобы увидеть, как выровнялись все теги)
    print("\n\n>>> МОДЕЛЬ СО SPACED_WORD:")
    analyze_dataset(
        txt_path="data/morphodict/morphodict-bel/1/test.txt",
        tokenizer=tok,
        full_json_path="cluster_results/2026-11-21/15-49-02_bel-ru-joint-with-code-upsample-char-like-tok-simple-code/test/test_bel_ep000_full.json",
    )
    analyze_dataset(
        txt_path="data/morphodict/morphodict-k/1/test.txt",
        tokenizer=tok,
        full_json_path="cluster_results/2026-11-21/15-49-02_bel-ru-joint-with-code-upsample-char-like-tok-simple-code/test/test_ru_ep000_full.json",
    )
