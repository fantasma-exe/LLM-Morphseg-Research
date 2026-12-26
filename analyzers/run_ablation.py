#!/usr/bin/env python3
"""Шаг 3: тест необходимости (Mean/Zero Ablation найденного языкового контура при реальной генерации)."""

from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer


SAME_TAGSET_PAIRS = {"rus->bel", "bel->rus", "ces->pol", "pol->ces", "eng->fra"}
NATIVE_LANGS = ("rus", "bel", "pol", "ces", "eng", "fra", "sah")

TAG_CORE_2 = [(24, 25), (24, 26)]
BND_CORE_4 = [(24, 27), (4, 1), (23, 8), (1, 3)]
FULL_CIRCUIT_6 = TAG_CORE_2 + BND_CORE_4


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


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def reconstructs(pred: str, word: str) -> bool:
    parts, ok = parse_morphs(pred)
    if not ok or not parts:
        return False
    return nfc("".join(m for m, _ in parts)) == nfc(word)


def morphs_and_tags(s: str) -> tuple[list[str], set[str]]:
    parts, _ = parse_morphs(s)
    return [nfc(m) for m, _ in parts], {t for _, t in parts if t}


def detect_raw_lang_tokens(test_txt: Path) -> dict[str, str]:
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
    cfg_dict = OmegaConf.to_container(prompt_cfg, resolve=True)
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


def select_cf_pairs(
    all_pairs: list[dict[str, Any]], mode: str, max_examples: int
) -> list[dict[str, Any]]:
    if mode == "tag_switch":
        pool = []
        for p in all_pairs:
            if p["divergence_type"] != "tag_only" or len(p["lang_diff_positions"]) != 1:
                continue
            _, t_c = morphs_and_tags(p["clean_pred"])
            _, t_k = morphs_and_tags(p["corrupt_pred"])
            if ("ROOT" in t_c and "STEM" in t_k) or ("STEM" in t_c and "ROOT" in t_k):
                pool.append(p)
    elif mode == "boundary_same":
        pool = [
            p
            for p in all_pairs
            if p["divergence_type"] == "boundary_at_diff"
            and len(p["lang_diff_positions"]) == 1
            and p["pair"] in SAME_TAGSET_PAIRS
        ]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pool:
        by_pair[p["pair"]].append(p)

    selected: list[dict[str, Any]] = []
    keys = sorted(by_pair.keys())
    idx = 0
    while len(selected) < max_examples:
        added = False
        for k in keys:
            if idx < len(by_pair[k]):
                selected.append(by_pair[k][idx])
                added = True
                if len(selected) >= max_examples:
                    break
        if not added:
            break
        idx += 1
    return selected


def sample_layer_matched_random_heads(
    circuit: list[tuple[int, int]],
    n_heads: int,
    exclude: set[tuple[int, int]],
    seed: int,
) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    per_layer: dict[int, int] = defaultdict(int)
    for li, _ in circuit:
        per_layer[li] += 1

    chosen: list[tuple[int, int]] = []
    for li, cnt in sorted(per_layer.items()):
        candidates = [hi for hi in range(n_heads) if (li, hi) not in exclude]
        picked = rng.sample(candidates, cnt)
        chosen.extend((li, hi) for hi in sorted(picked))
    return chosen


@torch.inference_mode()
def compute_head_means(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    calibration_texts: list[str],
    target_layers: list[int],
    batch_size: int = 32,
) -> dict[int, torch.Tensor]:
    """Средний вход в o_proj по всем не-паддинг токенам калибровочной выборки: layer -> [o_in]."""
    layers = model.model.layers
    o_in = layers[0].self_attn.o_proj.in_features
    device = next(model.parameters()).device

    sums = {
        li: torch.zeros(o_in, dtype=torch.float64, device=device)
        for li in target_layers
    }
    counts = {li: 0 for li in target_layers}

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    for i in range(0, len(calibration_texts), batch_size):
        chunk = calibration_texts[i : i + batch_size]
        enc = tokenizer(
            chunk, return_tensors="pt", padding=True, add_special_tokens=False
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        valid_mask = enc["attention_mask"].bool()

        handles = []
        for li in target_layers:

            def _make_hook(l_local: int):
                def _hook(_mod, inp):
                    x = inp[0].detach()[valid_mask].double()  # [N_tok, o_in]
                    sums[l_local] += x.sum(dim=0)
                    counts[l_local] += x.shape[0]

                return _hook

            handles.append(
                layers[li].self_attn.o_proj.register_forward_pre_hook(_make_hook(li))
            )

        try:
            _ = model(**enc, use_cache=False)
        finally:
            for h in handles:
                h.remove()

    return {li: (sums[li] / max(1, counts[li])).float() for li in target_layers}


def register_ablation_hooks(
    model: torch.nn.Module,
    heads: list[tuple[int, int]],
    head_dim: int,
    layer_means: dict[int, torch.Tensor] | None,
    mode: str,
) -> list[Any]:
    if not heads:
        return []
    by_layer: dict[int, list[int]] = defaultdict(list)
    for li, hi in heads:
        by_layer[li].append(hi)

    handles = []
    layers = model.model.layers
    for li, hlist in by_layer.items():
        slices: list[tuple[int, int, torch.Tensor | None]] = []
        for hi in hlist:
            s0, s1 = hi * head_dim, (hi + 1) * head_dim
            vec = None if mode == "zero" else layer_means[li][s0:s1]
            slices.append((s0, s1, vec))

        def _make_hook(_slices=slices):
            def _hook(_mod, inp):
                x = inp[0].clone()
                for s0, s1, vec in _slices:
                    if vec is None:
                        x[:, :, s0:s1] = 0.0
                    else:
                        x[:, :, s0:s1] = vec.to(device=x.device, dtype=x.dtype)
                return (x,) + inp[1:]

            return _hook

        handles.append(
            layers[li].self_attn.o_proj.register_forward_pre_hook(_make_hook())
        )
    return handles


@torch.inference_mode()
def greedy_generate(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    batch_size: int = 64,
    max_new_tokens: int = 128,
) -> list[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_ids = getattr(model.generation_config, "eos_token_id", None)
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id

    all_texts: list[str] = []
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
        for text in decoded:
            all_texts.append(text.split("\n")[0].strip())
    return all_texts


def evaluate_condition(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    prompt_cfg: Any,
    raw_lang_map: dict[str, str],
    tag_pairs: list[dict[str, Any]],
    bnd_pairs: list[dict[str, Any]],
    native_by_lang: dict[str, list[dict[str, Any]]],
    lang_main_tag: dict[str, str],
    heads: list[tuple[int, int]],
    head_dim: int,
    layer_means: dict[int, torch.Tensor],
    ablation_mode: str,
    batch_size: int,
) -> dict[str, Any]:
    handles = register_ablation_hooks(
        model, heads, head_dim, layer_means, ablation_mode
    )
    try:
        # --- A. Контрафактные пары: tag_switch и boundary_same ---
        cf_results: dict[str, dict[str, float]] = {}
        for bname, pairs in (("tag_switch", tag_pairs), ("boundary_same", bnd_pairs)):
            src_prompts = [
                build_prompt_text(
                    prompt_cfg,
                    tokenizer,
                    p["word"],
                    raw_lang_map.get(p["src_lang"], p["src_lang"]),
                )
                for p in pairs
            ]
            dst_prompts = [
                build_prompt_text(
                    prompt_cfg,
                    tokenizer,
                    p["word"],
                    raw_lang_map.get(p["dst_lang"], p["dst_lang"]),
                )
                for p in pairs
            ]
            src_preds = greedy_generate(
                model, tokenizer, src_prompts, batch_size=batch_size
            )
            dst_preds = greedy_generate(
                model, tokenizer, dst_prompts, batch_size=batch_size
            )

            n = len(pairs)
            n_recon_both = 0
            n_recon_any = 0
            n_diff = 0
            n_rs_flip = 0
            n_bnd_chg = 0
            n_match_orig_src = 0
            n_match_orig_dst = 0

            for p, ps, pd in zip(pairs, src_preds, dst_preds):
                rs = reconstructs(ps, p["word"])
                rd = reconstructs(pd, p["word"])
                n_recon_any += int(rs) + int(rd)
                if rs and rd:
                    n_recon_both += 1
                if nfc(ps) != nfc(pd):
                    n_diff += 1
                if nfc(ps) == nfc(p["clean_pred"]):
                    n_match_orig_src += 1
                if nfc(pd) == nfc(p["corrupt_pred"]):
                    n_match_orig_dst += 1

                ms, ts = morphs_and_tags(ps)
                md, td = morphs_and_tags(pd)
                if ("ROOT" in ts and "STEM" in td) or ("STEM" in ts and "ROOT" in td):
                    n_rs_flip += 1
                if rs and rd and ms != md:
                    n_bnd_chg += 1

            cf_results[bname] = {
                "n": n,
                "diff_rate": n_diff / n,
                "root_stem_sw": n_rs_flip / n,
                "bnd_chg_rate": n_bnd_chg / n,
                "recon_rate": n_recon_any / (2 * n),
                "recon_both": n_recon_both / n,
                "match_orig_src": n_match_orig_src / n,
                "match_orig_dst": n_match_orig_dst / n,
            }

        # --- B. Реальный тест по 7 языкам ---
        native_results: dict[str, dict[str, float]] = {}
        for lang, exs in native_by_lang.items():
            raw_l = raw_lang_map.get(lang, lang)
            prompts = [
                build_prompt_text(prompt_cfg, tokenizer, r["word"], raw_l) for r in exs
            ]
            preds = greedy_generate(model, tokenizer, prompts, batch_size=batch_size)

            n = len(exs)
            wa = uwa = recon = wrong_rs = 0
            opp_tag = "STEM" if lang_main_tag[lang] == "ROOT" else "ROOT"
            for r, pr in zip(exs, preds):
                ok_rec = reconstructs(pr, r["word"])
                recon += int(ok_rec)
                if nfc(pr) == nfc(r["target"]):
                    wa += 1
                pm, pt = morphs_and_tags(pr)
                tm, _ = morphs_and_tags(r["target"])
                if ok_rec and pm == tm:
                    uwa += 1
                if opp_tag in pt:
                    wrong_rs += 1

            native_results[lang] = {
                "n": n,
                "wa": wa / n,
                "uwa": uwa / n,
                "tag_gap": (uwa - wa) / n,
                "recon": recon / n,
                "wrong_rs": wrong_rs / n,
            }

        langs = list(native_results.keys())
        native_macro = {
            "wa": sum(native_results[l]["wa"] for l in langs) / len(langs),
            "uwa": sum(native_results[l]["uwa"] for l in langs) / len(langs),
            "tag_gap": sum(native_results[l]["tag_gap"] for l in langs) / len(langs),
            "recon": sum(native_results[l]["recon"] for l in langs) / len(langs),
            "wrong_rs": sum(native_results[l]["wrong_rs"] for l in langs) / len(langs),
        }
        return {
            "heads": [f"L{l:02d}H{h:02d}" for l, h in heads],
            "ablation_mode": ablation_mode,
            "counterfactual": cf_results,
            "native_by_lang": native_results,
            "native_macro": native_macro,
        }
    finally:
        for h in handles:
            h.remove()


def save_plot(summary_rows: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    labels = [r[0] for r in summary_rows]
    x = np.arange(len(labels))
    w = 0.28

    tag_sw = [
        100 * r[1]["counterfactual"]["tag_switch"]["root_stem_sw"] for r in summary_rows
    ]
    bnd_chg = [
        100 * r[1]["counterfactual"]["boundary_same"]["bnd_chg_rate"]
        for r in summary_rows
    ]
    cf_rec = [
        50
        * (
            r[1]["counterfactual"]["tag_switch"]["recon_rate"]
            + r[1]["counterfactual"]["boundary_same"]["recon_rate"]
        )
        for r in summary_rows
    ]

    wa = [100 * r[1]["native_macro"]["wa"] for r in summary_rows]
    uwa = [100 * r[1]["native_macro"]["uwa"] for r in summary_rows]
    wrs = [100 * r[1]["native_macro"]["wrong_rs"] for r in summary_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2))

    ax1.bar(x - w / 2, tag_sw, width=w, label="tag_switch: ROOT↔STEM %")
    ax1.bar(x + w / 2, bnd_chg, width=w, label="boundary_same: BND_CHG %")
    ax1.plot(x, cf_rec, "ko--", linewidth=1.6, label="Format Recon %")
    ax1.set_title("Counterfactual Necessity & Double Dissociation")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax1.set_ylabel("%")
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.bar(x - w, wa, width=w, label="Labeled Word Acc %")
    ax2.bar(x, uwa, width=w, label="Unlabeled Word Acc %")
    ax2.bar(x + w, wrs, width=w, label="Wrong ROOT/STEM Tag %")
    ax2.set_title("Real Test Impact (7 Languages Macro)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax2.set_ylabel("%")
    ax2.set_ylim(0, 100)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[PLOT] Saved -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/2026-12-16/19-28-38_multilang-18-root"),
    )
    parser.add_argument(
        "--pairs-json",
        type=Path,
        default=Path(
            "outputs/2026-12-16/19-28-38_multilang-18-root/interp/counterfactual_pairs_4b.json"
        ),
    )
    parser.add_argument(
        "--patching-json",
        type=Path,
        default=Path(
            "outputs/2026-12-16/19-28-38_multilang-18-root/interp/patching_4b/patching_results_4b.json"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "outputs/2026-12-16/19-28-38_multilang-18-root/interp/ablation_4b"
        ),
    )
    parser.add_argument(
        "--cf-n", type=int, default=100, help="Пар на каждый контрафактный бенчмарк"
    )
    parser.add_argument(
        "--native-n", type=int, default=100, help="Слов на каждый из 7 языков теста"
    )
    parser.add_argument(
        "--random-seeds",
        type=int,
        default=3,
        help="Число случайных layer-matched контролей",
    )
    parser.add_argument("--batch-size", type=int, default=64)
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
    n_heads = model.config.num_attention_heads
    head_dim = model.model.layers[0].self_attn.o_proj.in_features // n_heads
    print(f"[INFO] Ready on CUDA | n_heads={n_heads}, head_dim={head_dim}")

    prompt_cfg = train_cfg.datamodule.prompt
    test_txt = Path(train_cfg.datamodule.data_paths.test.path)
    raw_lang_map = detect_raw_lang_tokens(test_txt)

    # Контрафактные бенчмарки
    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    tag_pairs = select_cf_pairs(all_pairs, "tag_switch", args.cf_n)
    bnd_pairs = select_cf_pairs(all_pairs, "boundary_same", args.cf_n)
    print(
        f"[INFO] CF sets: tag_switch={len(tag_pairs)}, boundary_same={len(bnd_pairs)}"
    )

    # Реальные тестовые слова по 7 языкам (без фильтрации по correct!)
    test_dir = args.run_dir / "test"
    native_by_lang: dict[str, list[dict[str, Any]]] = {}
    lang_main_tag: dict[str, str] = {}
    calib_texts: list[str] = []

    for lang in NATIVE_LANGS:
        exs = json.loads(
            (test_dir / f"test_{lang}_ep000_full.json").read_text(encoding="utf-8")
        )["examples"]
        step = max(1, len(exs) // args.native_n)
        chosen = exs[::step][: args.native_n]
        native_by_lang[lang] = chosen

        n_root = sum("ROOT" in morphs_and_tags(r["target"])[1] for r in chosen)
        n_stem = sum("STEM" in morphs_and_tags(r["target"])[1] for r in chosen)
        lang_main_tag[lang] = "ROOT" if n_root >= n_stem else "STEM"

        # Берём по 25 слов на язык (промпт + эталон) для калибровки средних векторов голов
        raw_l = raw_lang_map.get(lang, lang)
        for r in chosen[:25]:
            calib_texts.append(
                build_prompt_text(prompt_cfg, tokenizer, r["word"], raw_l) + r["target"]
            )

    print(
        f"[INFO] Native eval: {len(NATIVE_LANGS)} langs x {args.native_n} words | main tags: {lang_main_tag}"
    )

    # Исключаем все Top-20 головы из patching_results_4b.json при сэмплировании random control
    exclude_heads: set[tuple[int, int]] = set(FULL_CIRCUIT_6)
    if args.patching_json.exists():
        pdata = json.loads(args.patching_json.read_text(encoding="utf-8"))
        for bname in pdata:
            for rec in pdata[bname].get("top_heads", []):
                exclude_heads.add((rec["layer"], rec["head"]))

    # Условия абляции
    conditions: list[tuple[str, list[tuple[int, int]], str]] = [
        ("baseline", [], "mean"),
        ("tag_core_2", TAG_CORE_2, "mean"),
        ("bnd_core_4", BND_CORE_4, "mean"),
        ("full_circuit_6", FULL_CIRCUIT_6, "mean"),
        ("full_circuit_6_zero", FULL_CIRCUIT_6, "zero"),
    ]
    for s in range(args.random_seeds):
        rheads = sample_layer_matched_random_heads(
            FULL_CIRCUIT_6, n_heads, exclude_heads, seed=100 + s
        )
        conditions.append((f"rand_matched_6_s{s}", rheads, "mean"))

    needed_layers = sorted({li for _, hs, _ in conditions for li, _ in hs})
    print(
        f"[INFO] Computing head mean vectors on {len(calib_texts)} texts for layers {needed_layers}..."
    )
    layer_means = compute_head_means(
        model, tokenizer, calib_texts, needed_layers, batch_size=32
    )

    all_results: dict[str, dict[str, Any]] = {}
    for cname, heads, amode in conditions:
        hstr = ",".join(f"L{l:02d}H{h:02d}" for l, h in heads) if heads else "none"
        print(f"[RUN] {cname:<22} ({amode}) | heads={hstr}")
        all_results[cname] = evaluate_condition(
            model=model,
            tokenizer=tokenizer,
            prompt_cfg=prompt_cfg,
            raw_lang_map=raw_lang_map,
            tag_pairs=tag_pairs,
            bnd_pairs=bnd_pairs,
            native_by_lang=native_by_lang,
            lang_main_tag=lang_main_tag,
            heads=heads,
            head_dim=head_dim,
            layer_means=layer_means,
            ablation_mode=amode,
            batch_size=args.batch_size,
        )

    # Усредняем случайные layer-matched контроли для сводной таблицы
    rand_keys = [k for k in all_results if k.startswith("rand_matched_6_")]
    avg_rand = {
        "heads": [f"avg_of_{len(rand_keys)}_seeds"],
        "ablation_mode": "mean",
        "counterfactual": {
            bn: {
                m: sum(all_results[rk]["counterfactual"][bn][m] for rk in rand_keys)
                / len(rand_keys)
                for m in all_results[rand_keys[0]]["counterfactual"][bn]
            }
            for bn in ("tag_switch", "boundary_same")
        },
        "native_by_lang": {
            l: {
                m: sum(all_results[rk]["native_by_lang"][l][m] for rk in rand_keys)
                / len(rand_keys)
                for m in all_results[rand_keys[0]]["native_by_lang"][l]
            }
            for l in NATIVE_LANGS
        },
        "native_macro": {
            m: sum(all_results[rk]["native_macro"][m] for rk in rand_keys)
            / len(rand_keys)
            for m in all_results[rand_keys[0]]["native_macro"]
        },
    }
    all_results["rand_matched_6_avg"] = avg_rand

    summary_order = [
        "baseline",
        "rand_matched_6_avg",
        "tag_core_2",
        "bnd_core_4",
        "full_circuit_6",
        "full_circuit_6_zero",
    ]

    # --- Печать таблиц ---
    print("\n=== 1. COUNTERFACTUAL NECESSITY & DOUBLE DISSOCIATION ===")
    hdr1 = (
        f"{'CONDITION':<20} | {'TAG:SW%':>7} {'TAG:DF%':>7} {'TAG:RC%':>7} | "
        f"{'BND:CH%':>7} {'BND:DF%':>7} {'BND:RC%':>7}"
    )
    print(hdr1)
    print("-" * len(hdr1))
    for k in summary_order:
        ts = all_results[k]["counterfactual"]["tag_switch"]
        bs = all_results[k]["counterfactual"]["boundary_same"]
        print(
            f"{k:<20} | {100 * ts['root_stem_sw']:6.1f}% {100 * ts['diff_rate']:6.1f}% {100 * ts['recon_rate']:6.1f}% | "
            f"{100 * bs['bnd_chg_rate']:6.1f}% {100 * bs['diff_rate']:6.1f}% {100 * bs['recon_rate']:6.1f}%"
        )

    print("\n=== 2. REAL TEST IMPACT (7 LANGS MACRO) ===")
    hdr2 = f"{'CONDITION':<20} | {'WA%':>6} | {'UWA%':>6} | {'GAP':>6} | {'WRONG_RS%':>9} | {'RECON%':>6}"
    print(hdr2)
    print("-" * len(hdr2))
    for k in summary_order:
        nm = all_results[k]["native_macro"]
        print(
            f"{k:<20} | {100 * nm['wa']:5.1f}% | {100 * nm['uwa']:5.1f}% | {100 * nm['tag_gap']:+5.1f}% | "
            f"{100 * nm['wrong_rs']:8.1f}% | {100 * nm['recon']:5.1f}%"
        )

    print("\n=== 3. PER-LANGUAGE BREAKDOWN (WA / UWA / WRONG_RS%) ===")
    hdr3 = f"{'CONDITION':<20} | " + " | ".join(
        f"{l + '(' + lang_main_tag[l][0] + ')':^17}" for l in NATIVE_LANGS
    )
    print(hdr3)
    print("-" * len(hdr3))
    for k in summary_order:
        cells = []
        for l in NATIVE_LANGS:
            d = all_results[k]["native_by_lang"][l]
            cells.append(
                f"{100 * d['wa']:4.1f}/{100 * d['uwa']:4.1f}/{100 * d['wrong_rs']:4.1f}%"
            )
        print(f"{k:<20} | " + " | ".join(cells))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "ablation_results_4b.json"
    out_json.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[SAVED] JSON -> {out_json}")

    save_plot(
        [(k, all_results[k]) for k in summary_order],
        args.out_dir / "ablation_summary.png",
    )


if __name__ == "__main__":
    main()
