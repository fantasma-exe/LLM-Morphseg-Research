#!/usr/bin/env python3
"""Шаг 2: активационный патчинг (Residual Stream, Attn vs MLP, все головы + Attention weights)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer


REGIONS = (
    "lang_code",
    "word_and_user",
    "assist_header",
    "prefix_earlier",
    "last_tok",
    "all_pos",
)
SAME_TAGSET_PAIRS = {"rus->bel", "bel->rus", "ces->pol", "pol->ces", "eng->fra"}


def select_balanced_benchmark(
    all_pairs: list[dict[str, Any]],
    mode: str,
    max_examples: int,
) -> list[dict[str, Any]]:
    if mode == "tag_switch":
        pool = [
            p
            for p in all_pairs
            if p["divergence_type"] == "tag_only" and len(p["lang_diff_positions"]) == 1
        ]
    elif mode == "boundary_same":
        pool = [
            p
            for p in all_pairs
            if p["divergence_type"] == "boundary_at_diff"
            and len(p["lang_diff_positions"]) == 1
            and p["pair"] in SAME_TAGSET_PAIRS
        ]
    elif mode == "boundary_cross":
        pool = [
            p
            for p in all_pairs
            if p["divergence_type"] == "boundary_at_diff"
            and len(p["lang_diff_positions"]) == 1
            and p["pair"] in {"eng->ces", "eng->pol", "pol->rus"}
        ]
    else:
        raise ValueError(f"Unknown benchmark mode: {mode}")

    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pool:
        by_pair[p["pair"]].append(p)

    # Round-robin для ровного баланса между языковыми парами
    selected: list[dict[str, Any]] = []
    keys = sorted(by_pair.keys())
    idx = 0
    while len(selected) < max_examples:
        added_any = False
        for k in keys:
            if idx < len(by_pair[k]):
                selected.append(by_pair[k][idx])
                added_any = True
                if len(selected) >= max_examples:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def build_regions(
    item: dict[str, Any], im_start_id: int | None
) -> dict[str, list[int]]:
    prompt_ids = item["clean_prompt_ids"]
    prompt_len = len(prompt_ids)
    total_len = prompt_len + len(item["prefix_ids"])
    last_pos = total_len - 1
    lang_pos = list(item["lang_diff_positions"])
    lang_end = max(lang_pos) + 1

    # Находим начало блока assistant (<|im_start|>assistant\n<think>...)
    assist_start = prompt_len
    if im_start_id is not None:
        starts = [i for i, tid in enumerate(prompt_ids) if tid == im_start_id]
        if starts and starts[-1] >= lang_end:
            assist_start = starts[-1]

    word_and_user = [i for i in range(lang_end, assist_start) if i != last_pos]
    assist_header = [i for i in range(assist_start, prompt_len) if i != last_pos]
    prefix_earlier = [i for i in range(prompt_len, last_pos)]
    all_pos = list(range(total_len))

    return {
        "lang_code": lang_pos,
        "word_and_user": word_and_user,
        "assist_header": assist_header,
        "prefix_earlier": prefix_earlier,
        "last_tok": [last_pos],
        "all_pos": all_pos,
    }


def collate_batch(
    items: list[dict[str, Any]],
    pad_id: int,
    im_start_id: int | None,
    device: torch.device,
) -> dict[str, Any]:
    clean_seqs = [it["clean_prompt_ids"] + it["prefix_ids"] for it in items]
    corrupt_seqs = [it["corrupt_prompt_ids"] + it["prefix_ids"] for it in items]
    lengths = [len(s) for s in clean_seqs]
    max_len = max(lengths)
    bsz = len(items)

    clean_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    corrupt_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)

    region_masks = {
        r: torch.zeros((bsz, max_len), dtype=torch.bool, device=device) for r in REGIONS
    }
    lang_indices: list[int] = []
    word_spans: list[tuple[int, int]] = []

    for b, (cs, ks, it) in enumerate(zip(clean_seqs, corrupt_seqs, items)):
        L = len(cs)
        clean_ids[b, :L] = torch.tensor(cs, dtype=torch.long, device=device)
        corrupt_ids[b, :L] = torch.tensor(ks, dtype=torch.long, device=device)
        attn_mask[b, :L] = 1
        regs = build_regions(it, im_start_id)
        for r, idxs in regs.items():
            if idxs:
                region_masks[r][b, idxs] = True
        lang_indices.append(regs["lang_code"][0])
        if regs["word_and_user"]:
            word_spans.append((regs["word_and_user"][0], regs["word_and_user"][-1] + 1))
        else:
            word_spans.append((regs["lang_code"][0] + 1, regs["lang_code"][0] + 1))

    return {
        "clean_ids": clean_ids,
        "corrupt_ids": corrupt_ids,
        "attn_mask": attn_mask,
        "last_pos": torch.tensor(
            [L - 1 for L in lengths], dtype=torch.long, device=device
        ),
        "clean_tok": torch.tensor(
            [it["clean_tok_id"] for it in items], dtype=torch.long, device=device
        ),
        "corrupt_tok": torch.tensor(
            [it["corrupt_tok_id"] for it in items], dtype=torch.long, device=device
        ),
        "region_masks": region_masks,
        "lang_indices": lang_indices,
        "word_spans": word_spans,
    }


def logit_diff_from_logits(
    logits: torch.Tensor,
    last_pos: torch.Tensor,
    clean_tok: torch.Tensor,
    corrupt_tok: torch.Tensor,
) -> torch.Tensor:
    b_idx = torch.arange(logits.shape[0], device=logits.device)
    last_logits = logits[b_idx, last_pos, :].float()
    return last_logits[b_idx, clean_tok] - last_logits[b_idx, corrupt_tok]


def replace_first_tensor(output: Any, new_tensor: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        return (new_tensor,) + output[1:]
    return new_tensor


def get_first_tensor(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def run_benchmark(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    name: str,
    raw_items: list[dict[str, Any]],
    batch_size: int,
    top_k_heads: int = 20,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    layers = model.model.layers
    n_layers = len(layers)
    n_heads = model.config.num_attention_heads
    o_in = layers[0].self_attn.o_proj.in_features
    assert o_in % n_heads == 0, (
        f"Unexpected o_proj.in_features={o_in} for n_heads={n_heads}"
    )
    head_dim = o_in // n_heads

    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    if im_start_id == tokenizer.unk_token_id:
        im_start_id = None

    print(f"\n{'=' * 84}")
    print(
        f"[BENCHMARK: {name}] candidate items={len(raw_items)} | layers={n_layers}, heads={n_heads}, head_dim={head_dim}"
    )
    print(f"{'=' * 84}")

    # 0. Фильтруем пары с чётким контрастом логитов (clean_diff - corrupt_diff >= 0.5)
    valid_items: list[dict[str, Any]] = []
    clean_diffs_all: list[float] = []
    corrupt_diffs_all: list[float] = []

    for i in range(0, len(raw_items), batch_size):
        chunk = raw_items[i : i + batch_size]
        batch = collate_batch(chunk, pad_id, im_start_id, device)
        c_out = model(
            input_ids=batch["clean_ids"],
            attention_mask=batch["attn_mask"],
            use_cache=False,
        )
        k_out = model(
            input_ids=batch["corrupt_ids"],
            attention_mask=batch["attn_mask"],
            use_cache=False,
        )
        c_diff = (
            logit_diff_from_logits(
                c_out.logits,
                batch["last_pos"],
                batch["clean_tok"],
                batch["corrupt_tok"],
            )
            .cpu()
            .tolist()
        )
        k_diff = (
            logit_diff_from_logits(
                k_out.logits,
                batch["last_pos"],
                batch["clean_tok"],
                batch["corrupt_tok"],
            )
            .cpu()
            .tolist()
        )
        for it, cd, kd in zip(chunk, c_diff, k_diff):
            if cd > 0.0 and kd < 0.0 and (cd - kd) >= 0.5:
                valid_items.append(it)
                clean_diffs_all.append(cd)
                corrupt_diffs_all.append(kd)

    n_valid = len(valid_items)
    if n_valid == 0:
        raise RuntimeError(f"Нет валидных пар для бенчмарка {name}!")

    pair_counts: dict[str, int] = defaultdict(int)
    for it in valid_items:
        pair_counts[it["pair"]] += 1

    mean_clean = sum(clean_diffs_all) / n_valid
    mean_corrupt = sum(corrupt_diffs_all) / n_valid
    total_clean = sum(clean_diffs_all)
    total_corrupt = sum(corrupt_diffs_all)
    total_gap = total_clean - total_corrupt

    print(
        f"Valid items: {n_valid}/{len(raw_items)} | pairs: {dict(sorted(pair_counts.items()))}"
    )
    print(
        f"Baseline logit_diff: clean={mean_clean:+.3f}, corrupt={mean_corrupt:+.3f}, gap={mean_clean - mean_corrupt:.3f}"
    )

    # Показываем разметку зон на первом примере для визуальной проверки
    ex0 = valid_items[0]
    regs0 = build_regions(ex0, im_start_id)
    seq0 = ex0["clean_prompt_ids"] + ex0["prefix_ids"]
    print(
        f"Sample[0] ({ex0['pair']}): {ex0['clean_tok_str']!r} vs {ex0['corrupt_tok_str']!r} | "
        f"lang={regs0['lang_code']} ({tokenizer.decode([seq0[i] for i in regs0['lang_code']])!r}), "
        f"word_user={len(regs0['word_and_user'])}t, assist_hdr={len(regs0['assist_header'])}t, "
        f"prefix_prev={len(regs0['prefix_earlier'])}t, last_tok={regs0['last_tok']}"
    )

    # Аккумуляторы суммарных patched logit_diff
    resid_sum = torch.zeros((n_layers, len(REGIONS)), dtype=torch.float64)
    comp_names = ("attn_all", "mlp_all", "attn_last", "mlp_last")
    comp_sum = torch.zeros((n_layers, len(comp_names)), dtype=torch.float64)
    head_sum = torch.zeros((n_layers, n_heads), dtype=torch.float64)
    head_flip = torch.zeros((n_layers, n_heads), dtype=torch.float64)

    # Батчевый прогон Экспериментов 1, 2 и 3
    n_batches = (n_valid + batch_size - 1) // batch_size
    for b_idx in range(n_batches):
        chunk = valid_items[b_idx * batch_size : (b_idx + 1) * batch_size]
        batch = collate_batch(chunk, pad_id, im_start_id, device)
        print(
            f"  [{name}] batch {b_idx + 1}/{n_batches} (bs={len(chunk)}, T={batch['clean_ids'].shape[1]})..."
        )

        # --- Один clean forward pass: кэшируем resid, self_attn, mlp и вход o_proj ---
        clean_resid: list[torch.Tensor | None] = [None] * n_layers
        clean_attn: list[torch.Tensor | None] = [None] * n_layers
        clean_mlp: list[torch.Tensor | None] = [None] * n_layers
        clean_oproj_in: list[torch.Tensor | None] = [None] * n_layers

        handles = []
        for l_idx, layer in enumerate(layers):

            def _make_resid_hook(li: int):
                def _hook(_mod, _inp, out):
                    clean_resid[li] = get_first_tensor(out).detach().clone()

                return _hook

            def _make_attn_hook(li: int):
                def _hook(_mod, _inp, out):
                    clean_attn[li] = get_first_tensor(out).detach().clone()

                return _hook

            def _make_mlp_hook(li: int):
                def _hook(_mod, _inp, out):
                    clean_mlp[li] = get_first_tensor(out).detach().clone()

                return _hook

            def _make_oproj_pre(li: int):
                def _hook(_mod, inp):
                    clean_oproj_in[li] = inp[0].detach().clone()

                return _hook

            handles.append(layer.register_forward_hook(_make_resid_hook(l_idx)))
            handles.append(
                layer.self_attn.register_forward_hook(_make_attn_hook(l_idx))
            )
            handles.append(layer.mlp.register_forward_hook(_make_mlp_hook(l_idx)))
            handles.append(
                layer.self_attn.o_proj.register_forward_pre_hook(_make_oproj_pre(l_idx))
            )

        try:
            _ = model(
                input_ids=batch["clean_ids"],
                attention_mask=batch["attn_mask"],
                use_cache=False,
            )
        finally:
            for h in handles:
                h.remove()

        # --- Эксперимент 1: Residual Stream (layer x region) ---
        for l_idx, layer in enumerate(layers):
            c_act = clean_resid[l_idx]
            for r_idx, r_name in enumerate(REGIONS):
                mask_3d = batch["region_masks"][r_name].unsqueeze(-1)

                def _patch_resid(_mod, _inp, out, _c=c_act, _m=mask_3d):
                    t = get_first_tensor(out)
                    return replace_first_tensor(out, torch.where(_m, _c, t))

                h = layer.register_forward_hook(_patch_resid)
                try:
                    out = model(
                        input_ids=batch["corrupt_ids"],
                        attention_mask=batch["attn_mask"],
                        use_cache=False,
                    )
                finally:
                    h.remove()
                diff = logit_diff_from_logits(
                    out.logits,
                    batch["last_pos"],
                    batch["clean_tok"],
                    batch["corrupt_tok"],
                )
                resid_sum[l_idx, r_idx] += diff.sum().item()

        # --- Эксперимент 2: self_attn vs mlp (all_pos и last_tok) ---
        mask_all = batch["region_masks"]["all_pos"].unsqueeze(-1)
        mask_last = batch["region_masks"]["last_tok"].unsqueeze(-1)
        for l_idx, layer in enumerate(layers):
            configs = (
                (layer.self_attn, clean_attn[l_idx], mask_all),
                (layer.mlp, clean_mlp[l_idx], mask_all),
                (layer.self_attn, clean_attn[l_idx], mask_last),
                (layer.mlp, clean_mlp[l_idx], mask_last),
            )
            for c_idx, (submod, c_act, m3d) in enumerate(configs):

                def _patch_comp(_mod, _inp, out, _c=c_act, _m=m3d):
                    t = get_first_tensor(out)
                    return replace_first_tensor(out, torch.where(_m, _c, t))

                h = submod.register_forward_hook(_patch_comp)
                try:
                    out = model(
                        input_ids=batch["corrupt_ids"],
                        attention_mask=batch["attn_mask"],
                        use_cache=False,
                    )
                finally:
                    h.remove()
                diff = logit_diff_from_logits(
                    out.logits,
                    batch["last_pos"],
                    batch["clean_tok"],
                    batch["corrupt_tok"],
                )
                comp_sum[l_idx, c_idx] += diff.sum().item()

        # --- Эксперимент 3: Все 36 x 32 голов внимания (патч входа o_proj на всех позициях) ---
        for l_idx, layer in enumerate(layers):
            c_in = clean_oproj_in[l_idx]
            for h_idx in range(n_heads):
                s0 = h_idx * head_dim
                s1 = s0 + head_dim

                def _patch_head(_mod, inp, _c=c_in, _s0=s0, _s1=s1):
                    x = inp[0].clone()
                    x[:, :, _s0:_s1] = _c[:, :, _s0:_s1]
                    return (x,) + inp[1:]

                h = layer.self_attn.o_proj.register_forward_pre_hook(_patch_head)
                try:
                    out = model(
                        input_ids=batch["corrupt_ids"],
                        attention_mask=batch["attn_mask"],
                        use_cache=False,
                    )
                finally:
                    h.remove()
                diff = logit_diff_from_logits(
                    out.logits,
                    batch["last_pos"],
                    batch["clean_tok"],
                    batch["corrupt_tok"],
                )
                head_sum[l_idx, h_idx] += diff.sum().item()
                head_flip[l_idx, h_idx] += (diff > 0).float().sum().item()

        del clean_resid, clean_attn, clean_mlp, clean_oproj_in

    # Нормализация score = (sum_patched - sum_corrupt) / (sum_clean - sum_corrupt)
    resid_scores = (resid_sum - total_corrupt) / total_gap
    comp_scores = (comp_sum - total_corrupt) / total_gap
    head_scores = (head_sum - total_corrupt) / total_gap
    head_flips = head_flip / n_valid

    # Отбираем top_k_heads по restoration score
    flat_order = torch.argsort(head_scores.reshape(-1), descending=True).tolist()
    top_heads = [(idx // n_heads, idx % n_heads) for idx in flat_order[:top_k_heads]]

    # --- Доп. проверка для top_k_heads: патч только на last_tok + sufficiency (Top-1,3,5,10,20) ---
    top_last_sum = torch.zeros(len(top_heads), dtype=torch.float64)
    ks_circuit = [k for k in (1, 3, 5, 10, 20) if k <= len(top_heads)]
    circuit_sum = {k: 0.0 for k in ks_circuit}
    circuit_flip = {k: 0.0 for k in ks_circuit}

    needed_layers = sorted({l for l, _ in top_heads})
    for b_idx in range(n_batches):
        chunk = valid_items[b_idx * batch_size : (b_idx + 1) * batch_size]
        batch = collate_batch(chunk, pad_id, im_start_id, device)
        mask_last = batch["region_masks"]["last_tok"]

        c_oproj: dict[int, torch.Tensor] = {}
        handles = []
        for li in needed_layers:

            def _save(li_local: int):
                def _hook(_mod, inp):
                    c_oproj[li_local] = inp[0].detach().clone()

                return _hook

            handles.append(
                layers[li].self_attn.o_proj.register_forward_pre_hook(_save(li))
            )
        try:
            _ = model(
                input_ids=batch["clean_ids"],
                attention_mask=batch["attn_mask"],
                use_cache=False,
            )
        finally:
            for h in handles:
                h.remove()

        # Индивидуально на last_tok
        for ti, (li, hi) in enumerate(top_heads):
            s0, s1 = hi * head_dim, (hi + 1) * head_dim

            def _patch_head_last(
                _mod, inp, _c=c_oproj[li], _s0=s0, _s1=s1, _m=mask_last
            ):
                x = inp[0].clone()
                x[_m, _s0:_s1] = _c[_m, _s0:_s1]
                return (x,) + inp[1:]

            h = layers[li].self_attn.o_proj.register_forward_pre_hook(_patch_head_last)
            try:
                out = model(
                    input_ids=batch["corrupt_ids"],
                    attention_mask=batch["attn_mask"],
                    use_cache=False,
                )
            finally:
                h.remove()
            diff = logit_diff_from_logits(
                out.logits, batch["last_pos"], batch["clean_tok"], batch["corrupt_tok"]
            )
            top_last_sum[ti] += diff.sum().item()

        # Групповой патчинг Top-K голов одновременно (Circuit Sufficiency)
        for k in ks_circuit:
            by_layer: dict[int, list[int]] = defaultdict(list)
            for li, hi in top_heads[:k]:
                by_layer[li].append(hi)
            handles = []
            for li, hlist in by_layer.items():

                def _patch_multi(_mod, inp, _c=c_oproj[li], _hs=hlist):
                    x = inp[0].clone()
                    for hi in _hs:
                        x[:, :, hi * head_dim : (hi + 1) * head_dim] = _c[
                            :, :, hi * head_dim : (hi + 1) * head_dim
                        ]
                    return (x,) + inp[1:]

                handles.append(
                    layers[li].self_attn.o_proj.register_forward_pre_hook(_patch_multi)
                )
            try:
                out = model(
                    input_ids=batch["corrupt_ids"],
                    attention_mask=batch["attn_mask"],
                    use_cache=False,
                )
            finally:
                for h in handles:
                    h.remove()
            diff = logit_diff_from_logits(
                out.logits, batch["last_pos"], batch["clean_tok"], batch["corrupt_tok"]
            )
            circuit_sum[k] += diff.sum().item()
            circuit_flip[k] += (diff > 0).float().sum().item()

    top_last_scores = (top_last_sum - total_corrupt) / total_gap

    # --- Извлекаем реальные веса внимания топ-голов на токен кода языка (pos 44) ---
    attn_last_to_lang = torch.zeros(len(top_heads), dtype=torch.float64)
    attn_word_to_lang = torch.zeros(len(top_heads), dtype=torch.float64)
    attn_max_to_lang = torch.zeros(len(top_heads), dtype=torch.float64)

    orig_attn_impl = getattr(model.config, "_attn_implementation", None)
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    else:
        model.config._attn_implementation = "eager"

    attn_ok = True
    try:
        for b_idx in range(n_batches):
            chunk = valid_items[b_idx * batch_size : (b_idx + 1) * batch_size]
            batch = collate_batch(chunk, pad_id, im_start_id, device)
            out = model(
                input_ids=batch["clean_ids"],
                attention_mask=batch["attn_mask"],
                use_cache=False,
                output_attentions=True,
            )
            if not out.attentions or out.attentions[0] is None:
                attn_ok = False
                break
            for ti, (li, hi) in enumerate(top_heads):
                att = out.attentions[li][:, hi, :, :].float()  # [B, T, T]
                for b in range(len(chunk)):
                    lp = batch["lang_indices"][b]
                    last_p = int(batch["last_pos"][b].item())
                    ws, we = batch["word_spans"][b]
                    attn_last_to_lang[ti] += att[b, last_p, lp].item()
                    if we > ws:
                        attn_word_to_lang[ti] += att[b, ws:we, lp].mean().item()
                    if last_p >= lp + 1:
                        attn_max_to_lang[ti] += (
                            att[b, lp + 1 : last_p + 1, lp].max().item()
                        )
    finally:
        if orig_attn_impl:
            if hasattr(model, "set_attn_implementation"):
                model.set_attn_implementation(orig_attn_impl)
            else:
                model.config._attn_implementation = orig_attn_impl

    if attn_ok:
        attn_last_to_lang /= n_valid
        attn_word_to_lang /= n_valid
        attn_max_to_lang /= n_valid

    # --- Печать компактных таблиц в stdout ---
    print(f"\n[{name}] 1. RESIDUAL STREAM PATCHING (layer x region):")
    print(
        f"{'L':>2} | {'lang_code':>9} | {'word_user':>9} | {'assist_hd':>9} | {'pref_prev':>9} | {'last_tok':>9} | {'all_pos':>9}"
    )
    print("-" * 73)
    for l_idx in range(n_layers):
        vals = [resid_scores[l_idx, r].item() for r in range(len(REGIONS))]
        print(
            f"{l_idx:2d} | {vals[0]:+9.3f} | {vals[1]:+9.3f} | {vals[2]:+9.3f} | "
            f"{vals[3]:+9.3f} | {vals[4]:+9.3f} | {vals[5]:+9.3f}"
        )

    print(f"\n[{name}] 2. COMPONENT PATCHING (self_attn vs mlp):")
    print(
        f"{'L':>2} | {'attn_all':>9} | {'mlp_all':>9} | {'attn_last':>9} | {'mlp_last':>9}"
    )
    print("-" * 50)
    for l_idx in range(n_layers):
        vals = [comp_scores[l_idx, c].item() for c in range(len(comp_names))]
        print(
            f"{l_idx:2d} | {vals[0]:+9.3f} | {vals[1]:+9.3f} | {vals[2]:+9.3f} | {vals[3]:+9.3f}"
        )

    print(f"\n[{name}] 3. TOP-{len(top_heads)} CAUSAL ATTENTION HEADS:")
    print(
        f"{'RANK':>4} | {'HEAD':<7} | {'SCORE_ALL':>9} | {'SCORE_LST':>9} | {'FLIP%':>6} | "
        f"{'ATT_LST->CD':>11} | {'ATT_WRD->CD':>11} | {'ATT_MAX->CD':>11}"
    )
    print("-" * 86)
    top_heads_records: list[dict[str, Any]] = []
    for ti, (li, hi) in enumerate(top_heads):
        sc_all = head_scores[li, hi].item()
        sc_lst = top_last_scores[ti].item()
        fl = 100.0 * head_flips[li, hi].item()
        a_l = attn_last_to_lang[ti].item() if attn_ok else float("nan")
        a_w = attn_word_to_lang[ti].item() if attn_ok else float("nan")
        a_m = attn_max_to_lang[ti].item() if attn_ok else float("nan")
        print(
            f"{ti + 1:4d} | L{li:02d}H{hi:02d}  | {sc_all:+9.3f} | {sc_lst:+9.3f} | {fl:5.1f}% | "
            f"{a_l:11.4f} | {a_w:11.4f} | {a_m:11.4f}"
        )
        top_heads_records.append(
            {
                "rank": ti + 1,
                "layer": li,
                "head": hi,
                "label": f"L{li:02d}H{hi:02d}",
                "score_all": sc_all,
                "score_last": sc_lst,
                "flip_rate": head_flips[li, hi].item(),
                "attn_last_to_lang": a_l if attn_ok else None,
                "attn_word_to_lang": a_w if attn_ok else None,
                "attn_max_to_lang": a_m if attn_ok else None,
            }
        )

    print(f"\n[{name}] 4. CIRCUIT SUFFICIENCY (patching Top-K heads together):")
    circuit_records: dict[str, dict[str, float]] = {}
    for k in ks_circuit:
        sc = (circuit_sum[k] - total_corrupt) / total_gap
        fl = circuit_flip[k] / n_valid
        print(
            f"  Top-{k:2d} heads -> restoration_score={sc:+.3f} | flip_rate={100 * fl:5.1f}%"
        )
        circuit_records[f"top_{k}"] = {"score": sc, "flip_rate": fl}

    return {
        "n_valid": n_valid,
        "pair_counts": dict(sorted(pair_counts.items())),
        "baseline": {
            "clean_diff": mean_clean,
            "corrupt_diff": mean_corrupt,
            "gap": mean_clean - mean_corrupt,
        },
        "regions": list(REGIONS),
        "resid_scores": resid_scores.tolist(),
        "comp_names": list(comp_names),
        "comp_scores": comp_scores.tolist(),
        "head_scores": head_scores.tolist(),
        "top_heads": top_heads_records,
        "circuit_sufficiency": circuit_records,
    }


def save_plots(results: dict[str, dict[str, Any]], plot_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print(
            "[WARN] matplotlib не установлен — пропускаю сохранение графиков (данные есть в JSON)."
        )
        return

    plot_dir.mkdir(parents=True, exist_ok=True)
    bench_names = list(results.keys())

    # 1. Residual Stream heatmaps (layer x region)
    fig, axes = plt.subplots(
        1, len(bench_names), figsize=(7 * len(bench_names), 8), squeeze=False
    )
    for col, bname in enumerate(bench_names):
        ax = axes[0, col]
        mat = np.array(results[bname]["resid_scores"])
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=1.0)
        ax.set_title(f"Residual Stream: {bname} (n={results[bname]['n_valid']})")
        ax.set_xticks(range(len(REGIONS)))
        ax.set_xticklabels(REGIONS, rotation=30, ha="right")
        ax.set_ylabel("Layer")
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(plot_dir / "resid_stream_heatmaps.png", dpi=180)
    plt.close(fig)

    # 2. self_attn vs mlp curves
    fig, axes = plt.subplots(
        1, len(bench_names), figsize=(7 * len(bench_names), 4.5), squeeze=False
    )
    for col, bname in enumerate(bench_names):
        ax = axes[0, col]
        mat = np.array(results[bname]["comp_scores"])
        layers = np.arange(mat.shape[0])
        ax.plot(layers, mat[:, 0], label="self_attn (all_pos)", linewidth=2)
        ax.plot(layers, mat[:, 1], label="mlp (all_pos)", linewidth=2)
        ax.plot(layers, mat[:, 2], "--", label="self_attn (last_tok)", alpha=0.8)
        ax.plot(layers, mat[:, 3], "--", label="mlp (last_tok)", alpha=0.8)
        ax.axhline(0.0, color="gray", linewidth=0.8)
        ax.set_title(f"Attn vs MLP: {bname}")
        ax.set_xlabel("Layer")
        ax.set_ylabel("Restoration score")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(plot_dir / "attn_vs_mlp.png", dpi=180)
    plt.close(fig)

    # 3. All heads heatmap (layers x heads)
    fig, axes = plt.subplots(
        1, len(bench_names), figsize=(8 * len(bench_names), 7), squeeze=False
    )
    for col, bname in enumerate(bench_names):
        ax = axes[0, col]
        mat = np.array(results[bname]["head_scores"])
        vmax = max(0.25, float(np.percentile(np.abs(mat), 99.5)))
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"Attention Heads (o_proj): {bname}")
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(plot_dir / "heads_heatmaps.png", dpi=180)
    plt.close(fig)
    print(f"[PLOTS] Saved 3 PNG figures -> {plot_dir}")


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
        "--out-dir",
        type=Path,
        default=Path(
            "outputs/2026-12-16/19-28-38_multilang-18-root/interp/patching_4b"
        ),
    )
    parser.add_argument(
        "--benchmarks", nargs="+", default=["tag_switch", "boundary_same"]
    )
    parser.add_argument("--max-examples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k-heads", type=int, default=20)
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

    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    results: dict[str, dict[str, Any]] = {}

    for bname in args.benchmarks:
        selected = select_balanced_benchmark(all_pairs, bname, args.max_examples)
        results[bname] = run_benchmark(
            model=model,
            tokenizer=tokenizer,
            name=bname,
            raw_items=selected,
            batch_size=args.batch_size,
            top_k_heads=args.top_k_heads,
        )

    # Сравнение пересечения голов между бенчмарками
    if "tag_switch" in results and "boundary_same" in results:
        t10 = {h["label"] for h in results["tag_switch"]["top_heads"][:10]}
        b10 = {h["label"] for h in results["boundary_same"]["top_heads"][:10]}
        t20 = {h["label"] for h in results["tag_switch"]["top_heads"][:20]}
        b20 = {h["label"] for h in results["boundary_same"]["top_heads"][:20]}
        print(f"\n{'=' * 84}")
        print("[CROSS-BENCHMARK HEAD OVERLAP: tag_switch vs boundary_same]")
        print(f"  Top-10 shared ({len(t10 & b10)}): {sorted(t10 & b10)}")
        print(f"  Top-20 shared ({len(t20 & b20)}): {sorted(t20 & b20)}")
        print(f"{'=' * 84}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "patching_results_4b.json"
    out_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[SAVED] JSON results -> {out_json}")

    save_plots(results, args.out_dir / "plots")


if __name__ == "__main__":
    main()
