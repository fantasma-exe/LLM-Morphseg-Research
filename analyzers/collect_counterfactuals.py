#!/usr/bin/env python3
"""Шаг 1: поведенческий аудит влияния кода языка и сбор контрафактных пар для патчинга."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer


DEFAULT_PAIRS: list[tuple[str, str, str]] = [
    # --- 1-токенные пары: переключение тегсета (ROOT <-> STEM) ---
    ("rus", "pol", "tagset_slav_1tok"),
    ("rus", "ces", "tagset_slav_1tok"),
    ("pol", "rus", "tagset_slav_1tok"),
    ("bel", "pol", "tagset_slav_1tok"),
    ("eng", "pol", "tagset_lat_1tok"),
    ("eng", "ces", "tagset_lat_1tok"),
    # --- 1-токенные пары: переключение границ морфем (одинаковый тегсет) ---
    ("rus", "bel", "boundary_cyr_1tok"),
    ("bel", "rus", "boundary_cyr_1tok"),
    ("ces", "pol", "boundary_lat_1tok"),
    ("pol", "ces", "boundary_lat_1tok"),
    ("eng", "fra", "boundary_lat_1tok"),
    # --- 1-токенные пары: конфликт «код языка vs письменность» ---
    ("hin", "rus", "script_vs_code_1tok"),
    ("hin", "mar", "script_vs_code_1tok"),
    ("rus", "eng", "script_vs_code_1tok"),
    # --- 2-токенные пары (выровнены между собой) ---
    ("hrv", "slv", "boundary_slav_2tok"),
    ("hrv", "swe", "tagset_lat_2tok"),
    ("sah", "xal", "boundary_cyr_2tok"),
]


def parse_morphs(s: str) -> tuple[list[tuple[str, str]], bool]:
    if not s:
        return [], False
    parts: list[tuple[str, str]] = []
    ok = True
    for chunk in s.split("/"):
        if ":" not in chunk:
            ok = False
            parts.append((chunk, ""))
            continue
        m, t = chunk.rsplit(":", 1)
        if not m or not t:
            ok = False
        parts.append((m, t))
    return parts, ok


def reconstructs(pred: str, word: str) -> bool:
    parts, ok = parse_morphs(pred)
    if not ok or not parts:
        return False
    rec = unicodedata.normalize("NFC", "".join(m for m, _ in parts))
    return rec == unicodedata.normalize("NFC", word)


def extract_tags(pred: str) -> set[str]:
    parts, _ = parse_morphs(pred)
    return {t for _, t in parts if t}


def detect_raw_lang_tokens(test_txt: Path) -> dict[str, str]:
    """Читает реальное представление кода языка в test.txt (напр. 'rus' или '[rus]')."""
    mapping: dict[str, str] = {}
    if not test_txt.exists():
        return mapping
    with test_txt.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) < 3:
                continue
            raw_lang = parts[0]
            short = raw_lang.split("[")[-1].rstrip("]") if "[" in raw_lang else raw_lang
            mapping.setdefault(short, raw_lang)
            if len(mapping) >= 18:
                break
    return mapping


def build_prompt_text(
    prompt_cfg: Any,
    tokenizer: AutoTokenizer,
    word: str,
    raw_lang: str,
) -> str:
    """Форматирует промпт строго по cfg.datamodule.prompt."""
    cfg_dict = OmegaConf.to_container(prompt_cfg, resolve=True)
    assert isinstance(cfg_dict, dict), (
        f"Неожиданный формат prompt_cfg: {type(cfg_dict)}"
    )

    fmt_vars = {
        "word": word,
        "spaced_word": " ".join(list(word)),
        "lang": raw_lang,
        "code": raw_lang,
        "language": raw_lang,
    }

    sys_key = next(
        (k for k in ("system", "system_prompt", "sys_prompt") if cfg_dict.get(k)), None
    )
    usr_key = next(
        (k for k in ("user", "user_prompt", "template", "prompt") if cfg_dict.get(k)),
        None,
    )
    if usr_key is None:
        raise KeyError(
            f"Не удалось найти ключ user-промпта в prompt_cfg. Доступные ключи: {list(cfg_dict.keys())}\n"
            f"Содержимое: {cfg_dict}"
        )

    messages: list[dict[str, str]] = []
    if sys_key is not None:
        messages.append(
            {"role": "system", "content": str(cfg_dict[sys_key]).format(**fmt_vars)}
        )
    messages.append(
        {"role": "user", "content": str(cfg_dict[usr_key]).format(**fmt_vars)}
    )

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.inference_mode()
def greedy_generate(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    batch_size: int = 32,
    max_new_tokens: int = 128,
) -> tuple[list[str], list[list[int]]]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_ids = getattr(model.generation_config, "eos_token_id", None)
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id

    all_texts: list[str] = []
    all_gen_ids: list[list[int]] = []

    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tokenizer(
            chunk, return_tensors="pt", padding=True, add_special_tokens=False
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}
        in_len = enc["input_ids"].shape[1]

        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
            temperature=None,
            top_p=None,
            top_k=None,
        )
        gen = out[:, in_len:].cpu()
        decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)

        eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else {eos_ids}
        if tokenizer.pad_token_id is not None:
            eos_set.add(tokenizer.pad_token_id)

        for row_ids, text in zip(gen.tolist(), decoded):
            clean_text = text.split("\n")[0].strip()
            # Обрезаем хвост после первого EOS/PAD
            trimmed = []
            for tid in row_ids:
                if tid in eos_set:
                    break
                trimmed.append(tid)
            all_texts.append(clean_text)
            all_gen_ids.append(trimmed)

    return all_texts, all_gen_ids


def find_first_diff(a: list[int], b: list[int]) -> int | None:
    for idx, (xa, xb) in enumerate(zip(a, b)):
        if xa != xb:
            return idx
    return None


def main() -> None:
    if sys.argv[1:2] == ["held-out"]:
        from held_out_counterfactuals import main as collect_held_out

        collect_held_out(sys.argv[2:])
        return

    parser = argparse.ArgumentParser(
        epilog="Use `held-out --help` for the run 140809 code-swap protocol."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/2026-12-16/19-28-38_multilang-18-root"),
        help="Папка запуска с train/, test/ и run_info.json",
    )
    parser.add_argument(
        "--n-words", type=int, default=200, help="Сколько корректных слов брать на язык"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--out", type=Path, default=Path("analyzers/counterfactual_pairs_4b.json")
    )
    args = parser.parse_args()

    run_info = json.loads((args.run_dir / "run_info.json").read_text(encoding="utf-8"))
    ckpt_path = run_info["stages"]["target"]["best_ckpt"]
    train_cfg = OmegaConf.load(args.run_dir / "train/.hydra/config.yaml")

    model_name = train_cfg.model.model_cfg.model_name
    print(f"[INFO] Model: {model_name}")
    print(f"[INFO] Ckpt:  {ckpt_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    module = hydra.utils.instantiate(
        train_cfg.model,
        tokenizer=tokenizer,
        ckpt_path=ckpt_path,
        save_path=str(args.run_dir / "test"),
        _recursive_=False,
    )
    model = module.model.merge_and_unload().to("cuda").eval()
    print("[INFO] LoRA merged and model ready on CUDA.")

    test_txt = Path(train_cfg.datamodule.data_paths.test.path)
    raw_lang_map = detect_raw_lang_tokens(test_txt)
    print(
        f"[INFO] Detected raw lang strings (sample): {dict(list(raw_lang_map.items())[:6])}"
    )

    prompt_cfg = train_cfg.datamodule.prompt
    test_dir = args.run_dir / "test"

    # --- Sanity check: проверяем 100% совпадение нашего промпта с сохранённым тестом ---
    rus_examples = json.loads(
        (test_dir / "test_rus_ep000_full.json").read_text(encoding="utf-8")
    )["examples"]
    check_ex = [r for r in rus_examples if r["correct"]][:10]
    check_prompts = [
        build_prompt_text(
            prompt_cfg, tokenizer, r["word"], raw_lang_map.get("rus", "rus")
        )
        for r in check_ex
    ]
    check_preds, _ = greedy_generate(model, tokenizer, check_prompts, batch_size=10)
    matches = sum(p == r["pred"] for p, r in zip(check_preds, check_ex))
    print(f"[SANITY CHECK] rus prompt match with saved test: {matches}/10")
    if matches < 9:
        raise RuntimeError(
            f"Sanity check не пройден ({matches}/10)! Проверь формат prompt_cfg и raw_lang_map.\n"
            f"Пример промпта:\n{check_prompts[0]}\n"
            f"Saved pred: {check_ex[0]['pred']} | Our pred: {check_preds[0]}"
        )

    # --- Загружаем по n_words корректных слов для каждого исходного языка ---
    src_langs = sorted({s for s, _, _ in DEFAULT_PAIRS})
    words_by_lang: dict[str, list[dict[str, Any]]] = {}
    for lang in src_langs:
        f_path = test_dir / f"test_{lang}_ep000_full.json"
        exs = json.loads(f_path.read_text(encoding="utf-8"))["examples"]
        # Берём только слова, которые модель верно разобрала на родном языке, с длиной >= 5 символов
        good = [
            r for r in exs if r["correct"] and r["reconstructs"] and len(r["word"]) >= 5
        ]
        # Равномерный срез по всему файлу (разные длины и корни)
        step = max(1, len(good) // args.n_words)
        words_by_lang[lang] = good[::step][: args.n_words]

    # --- Прогоняем clean один раз на каждый исходный язык (чтобы получить точные token ids) ---
    clean_cache: dict[str, list[dict[str, Any]]] = {}
    for lang, items in words_by_lang.items():
        raw_l = raw_lang_map.get(lang, lang)
        prompts = [
            build_prompt_text(prompt_cfg, tokenizer, r["word"], raw_l) for r in items
        ]
        preds, gen_ids = greedy_generate(
            model, tokenizer, prompts, batch_size=args.batch_size
        )
        clean_cache[lang] = [
            {
                "word": r["word"],
                "target": r["target"],
                "prompt": pr,
                "prompt_ids": tokenizer.encode(pr, add_special_tokens=False),
                "pred": pred,
                "gen_ids": gids,
            }
            for r, pr, pred, gids in zip(items, prompts, preds, gen_ids)
        ]

    # --- Прогоняем контрафактные пары ---
    saved_pairs: list[dict[str, Any]] = []
    header = (
        f"{'PAIR':<10} | {'GROUP':<18} | {'ALIGN':>5} | {'DIFF_POS':>8} | "
        f"{'CHG%':>6} | {'TAG_SW%':>7} | {'BND_CHG%':>8} | {'RECON%':>6} | {'SAVED':>5}"
    )
    print("\n" + header)
    print("-" * len(header))

    for src, dst, group in DEFAULT_PAIRS:
        clean_items = clean_cache[src]
        raw_dst = raw_lang_map.get(dst, dst)
        corrupt_prompts = [
            build_prompt_text(prompt_cfg, tokenizer, it["word"], raw_dst)
            for it in clean_items
        ]
        corrupt_preds, corrupt_gids = greedy_generate(
            model, tokenizer, corrupt_prompts, batch_size=args.batch_size
        )

        n = len(clean_items)
        n_aligned = 0
        n_changed = 0
        n_tag_switch = 0
        n_bnd_change = 0
        n_recon_ok = 0
        n_saved = 0
        diff_positions_sample: list[int] = []

        for it, c_pr, c_pred, c_gids in zip(
            clean_items, corrupt_prompts, corrupt_preds, corrupt_gids
        ):
            c_pr_ids = tokenizer.encode(c_pr, add_special_tokens=False)
            aligned = len(it["prompt_ids"]) == len(c_pr_ids)
            if aligned:
                n_aligned += 1
                if not diff_positions_sample:
                    diff_positions_sample = [
                        idx
                        for idx, (a, b) in enumerate(zip(it["prompt_ids"], c_pr_ids))
                        if a != b
                    ]

            rec_ok = reconstructs(c_pred, it["word"])
            if rec_ok:
                n_recon_ok += 1

            if c_pred == it["pred"]:
                continue
            n_changed += 1

            p_clean, _ = parse_morphs(it["pred"])
            p_corr, _ = parse_morphs(c_pred)
            m_clean = [m for m, _ in p_clean]
            m_corr = [m for m, _ in p_corr]

            t_clean = extract_tags(it["pred"])
            t_corr = extract_tags(c_pred)
            tagset_flipped = ("ROOT" in t_clean and "STEM" in t_corr) or (
                "STEM" in t_clean and "ROOT" in t_corr
            )
            if tagset_flipped:
                n_tag_switch += 1

            bnd_changed = rec_ok and (m_clean != m_corr)
            if bnd_changed:
                n_bnd_change += 1

            if not (aligned and rec_ok):
                continue

            k = find_first_diff(it["gen_ids"], c_gids)
            if k is None:
                continue

            prefix_ids = it["gen_ids"][:k]
            prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=True)
            div_type = (
                "tag_only"
                if m_clean == m_corr
                else (
                    "tag_at_diff" if prefix_text.endswith(":") else "boundary_at_diff"
                )
            )

            diff_pos = [
                idx
                for idx, (a, b) in enumerate(zip(it["prompt_ids"], c_pr_ids))
                if a != b
            ]

            saved_pairs.append(
                {
                    "pair": f"{src}->{dst}",
                    "group": group,
                    "src_lang": src,
                    "dst_lang": dst,
                    "word": it["word"],
                    "clean_pred": it["pred"],
                    "corrupt_pred": c_pred,
                    "divergence_type": div_type,
                    "clean_prompt_ids": it["prompt_ids"],
                    "corrupt_prompt_ids": c_pr_ids,
                    "lang_diff_positions": diff_pos,
                    "prefix_ids": prefix_ids,
                    "clean_tok_id": it["gen_ids"][k],
                    "corrupt_tok_id": c_gids[k],
                    "clean_tok_str": tokenizer.decode([it["gen_ids"][k]]),
                    "corrupt_tok_str": tokenizer.decode([c_gids[k]]),
                }
            )
            n_saved += 1

        align_str = "YES" if n_aligned == n else f"{n_aligned}/{n}"
        pos_str = (
            ",".join(map(str, diff_positions_sample)) if diff_positions_sample else "-"
        )
        print(
            f"{src + '->' + dst:<10} | {group:<18} | {align_str:>5} | {pos_str:>8} | "
            f"{100 * n_changed / n:>5.1f}% | {100 * n_tag_switch / n:>6.1f}% | "
            f"{100 * n_bnd_change / n:>7.1f}% | {100 * n_recon_ok / n:>5.1f}% | {n_saved:>5}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(saved_pairs, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Сводка по типам расхождений в сохранённых парах
    from collections import Counter

    by_type = Counter((p["pair"], p["divergence_type"]) for p in saved_pairs)
    print(f"\n[SAVED] {len(saved_pairs)} aligned counterfactual pairs -> {args.out}")
    print("\nBreakdown by (pair, divergence_type):")
    for (pair, dtype), cnt in sorted(by_type.items()):
        print(f"  {pair:<10} | {dtype:<18} : {cnt}")


if __name__ == "__main__":
    main()
