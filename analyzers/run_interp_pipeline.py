#!/usr/bin/env python3
"""Единый 4-этапный пайплайн механистической интерпретации (Qwen3 / Gemma3):
1. collect       — поведенческий аудит и сбор выровненных контрафактных пар
2. patch         — активационный патчинг (Resid Stream, Attn vs MLP, все головы, Sufficiency)
3. ablate        — автоотбор ядра голов + mean/zero абляция (CF + орфографический приор)
4. base_vs_lora  — нормы дельт LoRA по головам + внимание на код языка (Base vs SFT)
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from interp_utils import (
    ALL_18_LANGS,
    CYR_STEM_LANGS,
    DIRECTED_PAIRS,
    LATIN_STEM_LANGS,
    NATIVE_EVAL_LANGS,
    ROOT_CTRL_LANGS,
    ModelAdapter,
    build_prompt_text,
    core_tag_of,
    encode_full_ids,
    encode_prompt_ids,
    extract_tensor,
    find_test_json,
    load_peft_adapter,
    load_run_metadata,
    morph_strings,
    nfc,
    parse_head_list,
    reconstructs,
    replace_tensor,
    select_auto_heads,
    select_balanced_pairs,
    unwrap_base,
)


ZONE_NAMES = (
    "sys_pre_lang",
    "lang_code",
    "word_and_user",
    "assist_header",
    "ans_prefix",
    "last_tok",
    "all_pos",
)


# ============================================================================
# STAGE 1: COLLECT (поведенческий аудит и выровненные контрафактные пары)
# ============================================================================
def stage_collect(
    adapter: ModelAdapter,
    meta: dict[str, Any],
    out_dir: Path,
    n_words_per_lang: int,
    batch_size: int,
) -> list[dict[str, Any]]:
    print("\n" + "=" * 90)
    print("STAGE 1 / 4: COLLECT COUNTERFACTUAL PAIRS & BEHAVIORAL AUDIT")
    print("=" * 90)

    prompt_cfg = meta["prompt_cfg"]
    raw_map = meta["raw_lang_map"]
    test_dir = meta["test_dir"]

    # Токенизация всех 18 кодов для отчёта
    one_tok = []
    for l in ALL_18_LANGS:
        ids = adapter.tokenizer.encode(raw_map.get(l, l), add_special_tokens=False)
        if len(ids) == 1:
            one_tok.append(l)
    print(f"[CODES] 1-token codes ({len(one_tok)}/18): {one_tok}")

    # Собираем по n_words_per_lang безошибочных слов длиной >= 5 на каждый исходный язык
    needed_src = sorted({src for src, _ in DIRECTED_PAIRS})
    clean_words_by_lang: dict[str, list[dict[str, str]]] = {}
    for lang in needed_src:
        exs = json.loads(find_test_json(test_dir, lang).read_text(encoding="utf-8"))[
            "examples"
        ]
        good = [r for r in exs if r.get("correct") and len(nfc(r["word"])) >= 5]
        step = max(1, len(good) // n_words_per_lang)
        clean_words_by_lang[lang] = good[::step][:n_words_per_lang]

    # Один раз генерируем на родном языке (clean), чтобы совпадало строго с текущим чекпоинтом
    clean_preds_cache: dict[str, list[str]] = {}
    for lang in needed_src:
        raw_l = raw_map.get(lang, lang)
        prompts = [
            build_prompt_text(prompt_cfg, adapter.tokenizer, r["word"], raw_l)
            for r in clean_words_by_lang[lang]
        ]
        clean_preds_cache[lang] = adapter.greedy_generate(
            prompts, batch_size=batch_size
        )

    all_pairs: list[dict[str, Any]] = []
    audit_summary: list[dict[str, Any]] = []

    print(
        f"\n{'PAIR':<10} | {'N':>4} | {'DIFF%':>6} | {'RECON%':>6} | {'TAG_SW%':>7} | {'BND_CHG%':>8} | {'ALIGNED':>7}"
    )
    print("-" * 68)

    for src, dst in DIRECTED_PAIRS:
        rows = clean_words_by_lang[src]
        src_preds = clean_preds_cache[src]
        raw_src = raw_map.get(src, src)
        raw_dst = raw_map.get(dst, dst)

        dst_prompts = [
            build_prompt_text(prompt_cfg, adapter.tokenizer, r["word"], raw_dst)
            for r in rows
        ]
        dst_preds = adapter.greedy_generate(dst_prompts, batch_size=batch_size)

        n = len(rows)
        n_diff = n_recon = n_tag_sw = n_bnd_chg = n_aligned = 0

        for r, c_pred, k_pred in zip(rows, src_preds, dst_preds):
            w = nfc(r["word"])
            c_rec = reconstructs(c_pred, w)
            k_rec = reconstructs(k_pred, w)
            if k_rec:
                n_recon += 1
            if c_pred == k_pred:
                continue
            n_diff += 1
            if not (c_rec and k_rec):
                continue

            c_morphs, k_morphs = morph_strings(c_pred), morph_strings(k_pred)
            c_core, k_core = core_tag_of(c_pred), core_tag_of(k_pred)
            tag_sw = (
                c_core in ("ROOT", "STEM")
                and k_core in ("ROOT", "STEM")
                and c_core != k_core
            )
            bnd_chg = c_morphs != k_morphs
            if tag_sw:
                n_tag_sw += 1
            if bnd_chg:
                n_bnd_chg += 1

            c_p_ids = encode_prompt_ids(prompt_cfg, adapter.tokenizer, w, raw_src)
            k_p_ids = encode_prompt_ids(prompt_cfg, adapter.tokenizer, w, raw_dst)
            if len(c_p_ids) != len(k_p_ids):
                continue
            diff_pos = [i for i, (a, b) in enumerate(zip(c_p_ids, k_p_ids)) if a != b]
            if not diff_pos:
                continue

            c_full = encode_full_ids(prompt_cfg, adapter.tokenizer, w, raw_src, c_pred)
            k_full = encode_full_ids(prompt_cfg, adapter.tokenizer, w, raw_dst, k_pred)
            if c_full[: len(c_p_ids)] != c_p_ids or k_full[: len(k_p_ids)] != k_p_ids:
                continue

            c_ans = c_full[len(c_p_ids) :]
            k_ans = k_full[len(k_p_ids) :]
            k_idx = next(
                (i for i, (a, b) in enumerate(zip(c_ans, k_ans)) if a != b), None
            )
            if k_idx is None:
                continue

            if not bnd_chg and tag_sw:
                div_type = "tag_only"
            elif bnd_chg and not tag_sw:
                div_type = "boundary_at_diff"
            else:
                div_type = "mixed"

            n_aligned += 1
            all_pairs.append(
                {
                    "pair": f"{src}->{dst}",
                    "src_lang": src,
                    "dst_lang": dst,
                    "word": w,
                    "clean_pred": c_pred,
                    "corrupt_pred": k_pred,
                    "divergence_type": div_type,
                    "lang_diff_positions": diff_pos,
                    "clean_prompt_ids": c_p_ids,
                    "corrupt_prompt_ids": k_p_ids,
                    "prefix_ids": c_ans[:k_idx],
                    "clean_tok": int(c_ans[k_idx]),
                    "corrupt_tok": int(k_ans[k_idx]),
                }
            )

        audit_summary.append(
            {
                "pair": f"{src}->{dst}",
                "n": n,
                "diff_rate": n_diff / max(1, n),
                "recon_rate": n_recon / max(1, n),
                "tag_sw_rate": n_tag_sw / max(1, n),
                "bnd_chg_rate": n_bnd_chg / max(1, n),
                "aligned": n_aligned,
            }
        )
        print(
            f"{src + '->' + dst:<10} | {n:4d} | {100 * n_diff / n:5.1f}% | {100 * n_recon / n:5.1f}% | "
            f"{100 * n_tag_sw / n:6.1f}% | {100 * n_bnd_chg / n:7.1f}% | {n_aligned:7d}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "counterfactual_pairs.json").write_text(
        json.dumps(all_pairs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "behavioral_audit.json").write_text(
        json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"\n[STAGE 1 DONE] Saved {len(all_pairs)} aligned pairs -> {out_dir / 'counterfactual_pairs.json'}"
    )
    return all_pairs


# ============================================================================
# STAGE 2: PATCH (Resid Stream, Attn vs MLP, All-Heads Scan, Attention, Sufficiency)
# ============================================================================
def _make_batch_tensors(
    items: list[dict[str, Any]],
    key: str,
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    seqs = [it[key] + it["prefix_ids"] for it in items]
    max_len = max(len(s) for s in seqs)
    bsz = len(items)
    ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    last_pos: list[int] = []
    for b, s in enumerate(seqs):
        ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[b, : len(s)] = 1
        last_pos.append(len(s) - 1)
    return ids, mask, last_pos


def _compute_zones(
    item: dict[str, Any], last_pos: int, turn_marker_id: int | None
) -> dict[str, list[int]]:
    prompt_ids = item["clean_prompt_ids"]
    prompt_len = len(prompt_ids)
    lp_list = sorted(item["lang_diff_positions"])
    lp0, lp1 = lp_list[0], lp_list[-1] + 1

    assist_start = prompt_len
    if turn_marker_id is not None:
        starts = [i for i, tid in enumerate(prompt_ids) if tid == turn_marker_id]
        if starts and starts[-1] >= lp1:
            assist_start = starts[-1]

    word_end = min(assist_start, last_pos)
    assist_end = min(prompt_len, last_pos)
    return {
        "sys_pre_lang": list(range(lp0)),
        "lang_code": lp_list,
        "word_and_user": list(range(lp1, word_end)),
        "assist_header": list(range(assist_start, assist_end)),
        "ans_prefix": list(range(prompt_len, last_pos)),
        "last_tok": [last_pos],
        "all_pos": list(range(last_pos + 1)),
    }


@torch.inference_mode()
def _eval_batch_diffs(
    adapter: ModelAdapter,
    ids: torch.Tensor,
    mask: torch.Tensor,
    last_pos: list[int],
    clean_toks: list[int],
    corrupt_toks: list[int],
) -> torch.Tensor:
    out = adapter.forward_pass(ids, mask)
    logits = out.logits.float()
    b_idx = torch.arange(len(last_pos), device=logits.device)
    lp = torch.tensor(last_pos, device=logits.device)
    ct = torch.tensor(clean_toks, device=logits.device)
    kt = torch.tensor(corrupt_toks, device=logits.device)
    return (logits[b_idx, lp, ct] - logits[b_idx, lp, kt]).cpu()


@torch.inference_mode()
def run_patching_benchmark(
    adapter: ModelAdapter,
    raw_items: list[dict[str, Any]],
    bname: str,
    batch_size: int,
) -> dict[str, Any]:
    pad_id = adapter.tokenizer.pad_token_id
    device = adapter.device

    # Фильтруем пары с чётким контрастом логитов (clean_diff > 0, corrupt_diff < 0, gap >= 0.5)
    valid_items: list[dict[str, Any]] = []
    clean_diffs_all: list[float] = []
    corrupt_diffs_all: list[float] = []

    for i in range(0, len(raw_items), batch_size):
        chunk = raw_items[i : i + batch_size]
        c_ids, c_mask, lp = _make_batch_tensors(
            chunk, "clean_prompt_ids", pad_id, device
        )
        k_ids, k_mask, _ = _make_batch_tensors(
            chunk, "corrupt_prompt_ids", pad_id, device
        )
        ct = [it["clean_tok"] for it in chunk]
        kt = [it["corrupt_tok"] for it in chunk]
        cd = _eval_batch_diffs(adapter, c_ids, c_mask, lp, ct, kt)
        kd = _eval_batch_diffs(adapter, k_ids, k_mask, lp, ct, kt)
        for it, c_v, k_v in zip(chunk, cd.tolist(), kd.tolist()):
            if c_v > 0.0 and k_v < 0.0 and (c_v - k_v) >= 0.5:
                valid_items.append(it)
                clean_diffs_all.append(c_v)
                corrupt_diffs_all.append(k_v)

    n = len(valid_items)
    if n == 0:
        print(f"[WARN] {bname}: 0 валидных пар после фильтра логитов!")
        return {"n": 0, "top_heads": []}

    gaps = np.array(clean_diffs_all) - np.array(corrupt_diffs_all)
    base_corrupt = np.array(corrupt_diffs_all)
    print(
        f"\n[PATCH:{bname}] n={n}/{len(raw_items)} | mean_gap={gaps.mean():.2f} | pair_counts={dict(Counter(it['pair'] for it in valid_items))}"
    )

    n_layers, n_heads, head_dim = adapter.n_layers, adapter.n_heads, adapter.head_dim
    resid_scores = np.zeros((n_layers, len(ZONE_NAMES)), dtype=np.float64)
    attn_all_scores = np.zeros(n_layers, dtype=np.float64)
    attn_last_scores = np.zeros(n_layers, dtype=np.float64)
    mlp_all_scores = np.zeros(n_layers, dtype=np.float64)
    mlp_last_scores = np.zeros(n_layers, dtype=np.float64)
    head_scores_all = np.zeros((n_layers, n_heads), dtype=np.float64)

    # По батчам: кэшируем clean-активации одного батча (экономия VRAM) и прогоняем патчинг
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = valid_items[start:end]
        bsz = len(chunk)
        c_ids, c_mask, lp = _make_batch_tensors(
            chunk, "clean_prompt_ids", pad_id, device
        )
        k_ids, k_mask, _ = _make_batch_tensors(
            chunk, "corrupt_prompt_ids", pad_id, device
        )
        ct = [it["clean_tok"] for it in chunk]
        kt = [it["corrupt_tok"] for it in chunk]
        zones_batch = [
            _compute_zones(it, lp[b], adapter.turn_marker_id)
            for b, it in enumerate(chunk)
        ]
        b_gaps = gaps[start:end]
        b_corr = base_corrupt[start:end]

        def _norm_sum(patched_diffs: torch.Tensor) -> float:
            return float(((patched_diffs.numpy() - b_corr) / b_gaps).sum())

        # Кэш clean-активаций на CPU (переносим на GPU только нужный слой)
        c_layer_out: list[torch.Tensor | None] = [None] * n_layers
        c_attn_out: list[torch.Tensor | None] = [None] * n_layers
        c_mlp_out: list[torch.Tensor | None] = [None] * n_layers
        c_oproj_in: list[torch.Tensor | None] = [None] * n_layers

        handles = []
        for li in range(n_layers):
            layer = adapter.layers[li]

            def _mk_cap(store: list, idx: int):
                def _h(_m, _i, out):
                    store[idx] = extract_tensor(out).detach().cpu()

                return _h

            def _mk_pre(store: list, idx: int):
                def _h(_m, inp):
                    store[idx] = inp[0].detach().cpu()

                return _h

            handles.append(layer.register_forward_hook(_mk_cap(c_layer_out, li)))
            handles.append(
                layer.self_attn.register_forward_hook(_mk_cap(c_attn_out, li))
            )
            handles.append(layer.mlp.register_forward_hook(_mk_cap(c_mlp_out, li)))
            handles.append(
                layer.self_attn.o_proj.register_forward_pre_hook(
                    _mk_pre(c_oproj_in, li)
                )
            )
        try:
            _ = adapter.forward_pass(c_ids, c_mask)
        finally:
            for h in handles:
                h.remove()

        # 2.1 Residual stream (n_layers x 7 zones)
        for li in range(n_layers):
            ref = c_layer_out[li].to(device)
            for zi, zname in enumerate(ZONE_NAMES):
                if all(len(zones_batch[b][zname]) == 0 for b in range(bsz)):
                    continue

                def _h_res(_m, _i, out, _ref=ref, _zn=zname):
                    h = extract_tensor(out).clone()
                    for b in range(bsz):
                        pos = zones_batch[b][_zn]
                        if pos:
                            h[b, pos, :] = _ref[b, pos, :]
                    return replace_tensor(out, h)

                hk = adapter.layers[li].register_forward_hook(_h_res)
                try:
                    d = _eval_batch_diffs(adapter, k_ids, k_mask, lp, ct, kt)
                finally:
                    hk.remove()
                resid_scores[li, zi] += _norm_sum(d)
            del ref

        # 2.2 Attn vs MLP (all_pos & last_tok)
        for li in range(n_layers):
            for mod, ref_cpu, arr_all, arr_last in (
                (
                    adapter.layers[li].self_attn,
                    c_attn_out[li],
                    attn_all_scores,
                    attn_last_scores,
                ),
                (
                    adapter.layers[li].mlp,
                    c_mlp_out[li],
                    mlp_all_scores,
                    mlp_last_scores,
                ),
            ):
                ref = ref_cpu.to(device)

                def _h_all(_m, _i, out, _ref=ref):
                    return replace_tensor(out, _ref.clone())

                def _h_last(_m, _i, out, _ref=ref):
                    h = extract_tensor(out).clone()
                    for b in range(bsz):
                        h[b, lp[b], :] = _ref[b, lp[b], :]
                    return replace_tensor(out, h)

                for fn, target_arr in ((_h_all, arr_all), (_h_last, arr_last)):
                    hk = mod.register_forward_hook(fn)
                    try:
                        d = _eval_batch_diffs(adapter, k_ids, k_mask, lp, ct, kt)
                    finally:
                        hk.remove()
                    target_arr[li] += _norm_sum(d)
                del ref

        # 2.3 Full Attention Head Scan (o_proj pre-hook, all positions)
        for li in range(n_layers):
            ref = c_oproj_in[li].to(device)
            for hi in range(n_heads):
                s0, s1 = hi * head_dim, (hi + 1) * head_dim

                def _h_head(_m, inp, _ref=ref, _s0=s0, _s1=s1):
                    x = inp[0].clone()
                    x[:, :, _s0:_s1] = _ref[:, :, _s0:_s1]
                    return (x,) + inp[1:]

                hk = adapter.layers[li].self_attn.o_proj.register_forward_pre_hook(
                    _h_head
                )
                try:
                    d = _eval_batch_diffs(adapter, k_ids, k_mask, lp, ct, kt)
                finally:
                    hk.remove()
                head_scores_all[li, hi] += _norm_sum(d)
            del ref

    resid_scores /= n
    attn_all_scores /= n
    attn_last_scores /= n
    mlp_all_scores /= n
    mlp_last_scores /= n
    head_scores_all /= n

    # Топ-20 голов + замер score_last, реальных весов внимания и кривой Sufficiency (Top-K)
    flat_order = np.argsort(-head_scores_all.ravel())
    top20 = [(int(idx // n_heads), int(idx % n_heads)) for idx in flat_order[:20]]

    # score_last для Top-20
    top20_last: dict[tuple[int, int], float] = {h: 0.0 for h in top20}
    suff_ks = [k for k in (1, 2, 3, 5, 10, 20) if k <= len(top20)]
    suff_scores = {k: 0.0 for k in suff_ks}
    suff_flips = {k: 0 for k in suff_ks}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = valid_items[start:end]
        bsz = len(chunk)
        c_ids, c_mask, lp = _make_batch_tensors(
            chunk, "clean_prompt_ids", pad_id, device
        )
        k_ids, k_mask, _ = _make_batch_tensors(
            chunk, "corrupt_prompt_ids", pad_id, device
        )
        ct = [it["clean_tok"] for it in chunk]
        kt = [it["corrupt_tok"] for it in chunk]
        b_gaps = gaps[start:end]
        b_corr = base_corrupt[start:end]

        needed_layers = sorted({l for l, _ in top20})
        c_op: dict[int, torch.Tensor] = {}
        handles = []
        for li in needed_layers:

            def _mk_pre(idx: int):
                def _h(_m, inp):
                    c_op[idx] = inp[0].detach()

                return _h

            handles.append(
                adapter.layers[li].self_attn.o_proj.register_forward_pre_hook(
                    _mk_pre(li)
                )
            )
        try:
            _ = adapter.forward_pass(c_ids, c_mask)
        finally:
            for h in handles:
                h.remove()

        # score_last для каждой из Top-20
        for li, hi in top20:
            s0, s1 = hi * head_dim, (hi + 1) * head_dim
            ref = c_op[li]

            def _h_hl(_m, inp, _ref=ref, _s0=s0, _s1=s1):
                x = inp[0].clone()
                for b in range(bsz):
                    x[b, lp[b], _s0:_s1] = _ref[b, lp[b], _s0:_s1]
                return (x,) + inp[1:]

            hk = adapter.layers[li].self_attn.o_proj.register_forward_pre_hook(_h_hl)
            try:
                d = _eval_batch_diffs(adapter, k_ids, k_mask, lp, ct, kt)
            finally:
                hk.remove()
            top20_last[(li, hi)] += float(((d.numpy() - b_corr) / b_gaps).sum())

        # Sufficiency Top-K
        for k in suff_ks:
            by_l: dict[int, list[int]] = defaultdict(list)
            for li, hi in top20[:k]:
                by_l[li].append(hi)
            hk_list = []
            for li, hlist in by_l.items():
                ref = c_op[li]

                def _mk_hk(_hs: list[int], _ref: torch.Tensor):
                    def _h(_m, inp):
                        x = inp[0].clone()
                        for hi in _hs:
                            s0, s1 = hi * head_dim, (hi + 1) * head_dim
                            x[:, :, s0:s1] = _ref[:, :, s0:s1]
                        return (x,) + inp[1:]

                    return _h

                hk_list.append(
                    adapter.layers[li].self_attn.o_proj.register_forward_pre_hook(
                        _mk_hk(hlist, ref)
                    )
                )
            try:
                d = _eval_batch_diffs(adapter, k_ids, k_mask, lp, ct, kt)
            finally:
                for hk in hk_list:
                    hk.remove()
            suff_scores[k] += float(((d.numpy() - b_corr) / b_gaps).sum())
            suff_flips[k] += int((d.numpy() > 0.0).sum())

    # Реальные веса внимания для Top-20 (eager)
    prev_impl = adapter.set_attn_impl("eager")
    att_stats = measure_attention_for_heads(
        adapter, valid_items, top20, batch_size=min(32, batch_size)
    )
    if prev_impl and prev_impl != "eager":
        adapter.set_attn_impl(prev_impl)

    top_heads_records: list[dict[str, Any]] = []
    print(f"\n[TOP-12 HEADS: {bname}]")
    print(
        f"{'HEAD':<8} | {'SCORE_ALL':>9} | {'SCORE_LST':>9} | {'ATT_LST':>7} | {'ATT_WRD':>7} | {'ATT_MAX':>7}"
    )
    print("-" * 62)
    for idx, (li, hi) in enumerate(top20):
        lbl = f"L{li:02d}H{hi:02d}"
        rec = {
            "label": lbl,
            "layer": li,
            "head": hi,
            "score_all": float(head_scores_all[li, hi]),
            "score_last": float(top20_last[(li, hi)] / n),
            **att_stats[lbl],
        }
        top_heads_records.append(rec)
        if idx < 12:
            print(
                f"{lbl:<8} | {rec['score_all']:+9.4f} | {rec['score_last']:+9.4f} | "
                f"{rec['last_to_lang']:7.3f} | {rec['word_to_lang']:7.3f} | {rec['max_to_lang']:7.3f}"
            )

    sufficiency = {
        str(k): {
            "score": float(suff_scores[k] / n),
            "flip_rate": float(suff_flips[k] / n),
        }
        for k in suff_ks
    }
    print(
        f"[SUFFICIENCY:{bname}] "
        + " | ".join(
            f"Top-{k}: {100 * v['score']:.1f}% ({100 * v['flip_rate']:.1f}% flip)"
            for k, v in sufficiency.items()
        )
    )

    return {
        "n": n,
        "mean_gap": float(gaps.mean()),
        "zones": list(ZONE_NAMES),
        "resid_stream": resid_scores.tolist(),
        "attn_all": attn_all_scores.tolist(),
        "attn_last": attn_last_scores.tolist(),
        "mlp_all": mlp_all_scores.tolist(),
        "mlp_last": mlp_last_scores.tolist(),
        "head_scores_all": head_scores_all.tolist(),
        "top_heads": top_heads_records,
        "sufficiency": sufficiency,
    }


@torch.inference_mode()
def measure_attention_for_heads(
    adapter: ModelAdapter,
    items: list[dict[str, Any]],
    heads: list[tuple[int, int]],
    batch_size: int = 32,
) -> dict[str, dict[str, float]]:
    pad_id = adapter.tokenizer.pad_token_id
    device = adapter.device
    n = len(items)
    needed_layers = sorted({l for l, _ in heads})
    sums = {f"L{l:02d}H{h:02d}": [0.0, 0.0, 0.0] for l, h in heads}
    layer_sums = {l: [0.0, 0.0] for l in needed_layers}

    for i in range(0, n, batch_size):
        chunk = items[i : i + batch_size]
        ids, mask, lp = _make_batch_tensors(chunk, "clean_prompt_ids", pad_id, device)
        out = adapter.forward_pass(ids, mask, output_attentions=True)
        for li in needed_layers:
            att_l = out.attentions[li].float()  # [B, H, T, T]
            for b, it in enumerate(chunk):
                lpos = it["lang_diff_positions"][0]
                last_p = lp[b]
                z = _compute_zones(it, last_p, adapter.turn_marker_id)
                wpos = z["word_and_user"]
                layer_sums[li][0] += att_l[b, :, last_p, lpos].mean().item()
                if wpos:
                    layer_sums[li][1] += att_l[b, :, wpos, lpos].mean().item()
            for lc, hc in heads:
                if lc != li:
                    continue
                lbl = f"L{lc:02d}H{hc:02d}"
                ah = att_l[:, hc, :, :]
                for b, it in enumerate(chunk):
                    lpos = it["lang_diff_positions"][0]
                    last_p = lp[b]
                    z = _compute_zones(it, last_p, adapter.turn_marker_id)
                    wpos = z["word_and_user"]
                    sums[lbl][0] += ah[b, last_p, lpos].item()
                    if wpos:
                        sums[lbl][1] += ah[b, wpos, lpos].mean().item()
                    if last_p >= lpos + 1:
                        sums[lbl][2] += ah[b, lpos + 1 : last_p + 1, lpos].max().item()
        del out

    res: dict[str, dict[str, float]] = {}
    for lc, hc in heads:
        lbl = f"L{lc:02d}H{hc:02d}"
        res[lbl] = {
            "last_to_lang": sums[lbl][0] / n,
            "word_to_lang": sums[lbl][1] / n,
            "max_to_lang": sums[lbl][2] / n,
            "layer_mean_last": layer_sums[lc][0] / n,
            "layer_mean_word": layer_sums[lc][1] / n,
        }
    return res


def plot_patching(
    patching_data: dict[str, Any], plot_dir: Path, model_tag: str
) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    bnames = [
        b
        for b in ("tag_switch", "boundary_same")
        if patching_data.get(b, {}).get("n", 0) > 0
    ]
    if not bnames:
        return

    # 1. Residual stream heatmaps
    fig, axes = plt.subplots(
        1, len(bnames), figsize=(7.2 * len(bnames), 6.2), squeeze=False
    )
    for idx, bname in enumerate(bnames):
        ax = axes[0, idx]
        mat = np.array(patching_data[bname]["resid_stream"])
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-0.1, vmax=1.0)
        ax.set_xticks(range(len(ZONE_NAMES)))
        ax.set_xticklabels(ZONE_NAMES, rotation=30, ha="right", fontsize=8.5)
        ax.set_ylabel("Layer")
        ax.set_title(
            f"{model_tag} — Residual Stream ({bname}, n={patching_data[bname]['n']})"
        )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(plot_dir / "01_resid_stream_heatmaps.png", dpi=200)
    plt.close(fig)

    # 2. Attn vs MLP curves
    fig, axes = plt.subplots(
        1, len(bnames), figsize=(7.4 * len(bnames), 4.6), squeeze=False
    )
    for idx, bname in enumerate(bnames):
        ax = axes[0, idx]
        d = patching_data[bname]
        xs = np.arange(len(d["attn_all"]))
        ax.plot(xs, d["attn_all"], label="self_attn (all_pos)", color="#2563EB", lw=2.0)
        ax.plot(
            xs,
            d["attn_last"],
            label="self_attn (last_tok)",
            color="#2563EB",
            ls="--",
            lw=1.7,
        )
        ax.plot(xs, d["mlp_all"], label="mlp (all_pos)", color="#E11D48", lw=2.0)
        ax.plot(
            xs, d["mlp_last"], label="mlp (last_tok)", color="#E11D48", ls="--", lw=1.7
        )
        ax.set_xlabel("Layer")
        ax.set_ylabel("Normalized Patching Score")
        ax.set_ylim(-0.1, 1.05)
        ax.set_title(f"{model_tag} — Attn vs MLP ({bname})")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plot_dir / "02_attn_vs_mlp.png", dpi=200)
    plt.close(fig)

    # 3. Attention heads heatmaps
    fig, axes = plt.subplots(
        1, len(bnames), figsize=(7.4 * len(bnames), 6.2), squeeze=False
    )
    for idx, bname in enumerate(bnames):
        ax = axes[0, idx]
        mat = np.array(patching_data[bname]["head_scores_all"])
        vmax = max(0.15, float(mat.max()))
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=vmax)
        ax.set_xlabel("Head")
        ax.set_ylabel("Layer")
        ax.set_title(f"{model_tag} — Attention Heads ({bname}, max={mat.max():.3f})")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(plot_dir / "03_heads_heatmaps.png", dpi=200)
    plt.close(fig)


def stage_patch(
    adapter: ModelAdapter,
    all_pairs: list[dict[str, Any]],
    out_dir: Path,
    max_patch_examples: int,
    batch_size: int,
    model_tag: str,
) -> dict[str, Any]:
    print("\n" + "=" * 90)
    print("STAGE 2 / 4: ACTIVATION PATCHING (RESID STREAM, ATTN vs MLP, ALL HEADS)")
    print("=" * 90)

    results: dict[str, Any] = {
        "model_type": adapter.model_type,
        "n_layers": adapter.n_layers,
        "n_heads": adapter.n_heads,
        "n_kv_heads": adapter.n_kv_heads,
        "head_dim": adapter.head_dim,
    }
    for bname in ("tag_switch", "boundary_same"):
        sub = select_balanced_pairs(all_pairs, bname, max_patch_examples)
        results[bname] = run_patching_benchmark(
            adapter, sub, bname, batch_size=min(32, batch_size)
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "patching_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_patching(results, out_dir / "plots", model_tag)
    print(f"\n[STAGE 2 DONE] Saved -> {out_dir / 'patching_results.json'}")
    return results


# ============================================================================
# STAGE 3: ABLATE (Автоотбор ядра + Mean/Zero абляция: CF + Orthographic Prior)
# ============================================================================
@torch.inference_mode()
def compute_head_means(
    adapter: ModelAdapter, calib_texts: list[str], batch_size: int
) -> torch.Tensor:
    adapter.tokenizer.padding_side = "right"
    n_l, n_h, h_d = adapter.n_layers, adapter.n_heads, adapter.head_dim
    sums = torch.zeros((n_l, n_h, h_d), dtype=torch.float64, device=adapter.device)
    counts = torch.zeros(n_l, dtype=torch.float64, device=adapter.device)
    cur_mask: list[torch.Tensor | None] = [None]

    handles = []
    for li in range(n_l):

        def _mk(idx: int):
            def _h(_m, inp):
                x = inp[0][cur_mask[0]].float().view(-1, n_h, h_d)
                sums[idx] += x.sum(dim=0).to(torch.float64)
                counts[idx] += x.shape[0]

            return _h

        handles.append(
            adapter.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li))
        )

    try:
        for i in range(0, len(calib_texts), batch_size):
            enc = adapter.tokenizer(
                calib_texts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            ids = enc["input_ids"].to(adapter.device)
            mask = enc["attention_mask"].to(adapter.device)
            cur_mask[0] = mask.bool()
            _ = adapter.forward_pass(ids, mask)
    finally:
        for h in handles:
            h.remove()

    return (sums / counts.clamp_min(1.0).view(n_l, 1, 1)).to(dtype=adapter.dtype)


def register_ablation_hooks(
    adapter: ModelAdapter,
    heads: list[tuple[int, int]],
    head_means: torch.Tensor,
    mode: str,
) -> list[Any]:
    if not heads:
        return []
    h_d = adapter.head_dim
    by_layer: dict[int, list[int]] = defaultdict(list)
    for li, hi in heads:
        by_layer[li].append(hi)

    handles = []
    for li, hlist in by_layer.items():
        lm = head_means[li]

        def _mk(_hs: list[int], _lm: torch.Tensor):
            def _h(_m, inp):
                x = inp[0].clone()
                for hi in _hs:
                    s0, s1 = hi * h_d, (hi + 1) * h_d
                    if mode == "zero":
                        x[:, :, s0:s1] = 0.0
                    else:
                        x[:, :, s0:s1] = _lm[hi].view(1, 1, -1)
                return (x,) + inp[1:]

            return _h

        handles.append(
            adapter.layers[li].self_attn.o_proj.register_forward_pre_hook(
                _mk(hlist, lm)
            )
        )
    return handles


def _eval_cf_suite(
    pairs: list[dict[str, Any]], p_src: list[str], p_dst: list[str]
) -> dict[str, float]:
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "diff_rate": 0.0,
            "root_stem_sw": 0.0,
            "bnd_chg_rate": 0.0,
            "recon_rate": 0.0,
        }
    diff = rs_sw = bnd = rec = 0
    for it, ps, pd in zip(pairs, p_src, p_dst):
        w = nfc(it["word"])
        rs, rd = reconstructs(ps, w), reconstructs(pd, w)
        rec += int(rs) + int(rd)
        if ps != pd:
            diff += 1
        cs, cd = core_tag_of(ps), core_tag_of(pd)
        if cs in ("ROOT", "STEM") and cd in ("ROOT", "STEM") and cs != cd:
            rs_sw += 1
        if rs and rd and morph_strings(ps) != morph_strings(pd):
            bnd += 1
    return {
        "n": n,
        "diff_rate": diff / n,
        "root_stem_sw": rs_sw / n,
        "bnd_chg_rate": bnd / n,
        "recon_rate": rec / (2 * n),
    }


def _eval_native_suite(
    items: list[dict[str, Any]], preds: list[str]
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for it, pr in zip(items, preds):
        grouped[it["lang"]].append((it, pr))
    out: dict[str, dict[str, float]] = {}
    for lang in NATIVE_EVAL_LANGS:
        rows = grouped[lang]
        n = len(rows)
        wa = uwa = rec = w_rs = rs_tot = 0
        for it, pr in rows:
            t, w = nfc(it["target"]), nfc(it["word"])
            r_ok = reconstructs(pr, w)
            rec += int(r_ok)
            wa += int(pr == t)
            uwa += int(r_ok and morph_strings(pr) == morph_strings(t))
            gc_tag = core_tag_of(t)
            if gc_tag in ("ROOT", "STEM"):
                rs_tot += 1
                pc_tag = core_tag_of(pr)
                if pc_tag in ("ROOT", "STEM") and pc_tag != gc_tag:
                    w_rs += 1
        out[lang] = {
            "n": n,
            "wa": wa / n,
            "uwa": uwa / n,
            "tag_gap": (uwa - wa) / n,
            "recon": rec / n,
            "wrong_rs": w_rs / max(1, rs_tot),
        }
    return out


def plot_ablation(
    ablation_data: dict[str, Any], plot_dir: Path, model_tag: str
) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    conds = [
        "baseline",
        "tag_core",
        "bnd_core",
        "full_circuit",
        "full_circuit_zero",
        "rand_matched_avg",
    ]
    conds = [c for c in conds if c in ablation_data["results"]]

    # 1. Double Dissociation (CF Tag Switch vs CF Boundary Change)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    x = np.arange(len(conds))
    w = 0.36
    cf_tag = [
        100
        * ablation_data["results"][c]["counterfactual"]["tag_switch"]["root_stem_sw"]
        for c in conds
    ]
    cf_bnd = [
        100
        * ablation_data["results"][c]["counterfactual"]["boundary_same"]["bnd_chg_rate"]
        for c in conds
    ]

    axes[0].bar(
        x - w / 2, cf_tag, width=w, color="#2563EB", label="CF Tag Switch (R/S sw%)"
    )
    axes[0].bar(
        x + w / 2, cf_bnd, width=w, color="#0D9488", label="CF Boundary Diff (%)"
    )
    for xi, (vt, vb) in enumerate(zip(cf_tag, cf_bnd)):
        axes[0].text(
            xi - w / 2,
            vt + 1.5,
            f"{vt:.0f}%",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
        axes[0].text(
            xi + w / 2,
            vb + 1.5,
            f"{vb:.0f}%",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conds, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("%")
    axes[0].set_title(f"{model_tag} — Double Dissociation (Counterfactuals)")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # 2. Orthographic Prior (Wrong R/S % on Latin-STEM | Cyrillic-STEM | ROOT)
    xl = np.arange(len(NATIVE_EVAL_LANGS))
    full_wrs = [
        100 * ablation_data["results"]["full_circuit"]["native_by_lang"][l]["wrong_rs"]
        for l in NATIVE_EVAL_LANGS
    ]
    rand_wrs = [
        100
        * ablation_data["results"]["rand_matched_avg"]["native_by_lang"][l]["wrong_rs"]
        for l in NATIVE_EVAL_LANGS
    ]
    axes[1].bar(
        xl - w / 2,
        full_wrs,
        width=w,
        color="#E11D48",
        label="full_circuit: Wrong R/S %",
    )
    axes[1].bar(
        xl + w / 2,
        rand_wrs,
        width=w,
        color="#94A3B8",
        label="rand_matched: Wrong R/S %",
    )
    for xi, v in enumerate(full_wrs):
        axes[1].text(
            xi - w / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8, fontweight="bold"
        )
    axes[1].axvline(len(LATIN_STEM_LANGS) - 0.5, color="#475569", ls=":", lw=1.2)
    axes[1].axvline(
        len(LATIN_STEM_LANGS) + len(CYR_STEM_LANGS) - 0.5,
        color="#475569",
        ls=":",
        lw=1.2,
    )
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels([l.upper() for l in NATIVE_EVAL_LANGS])
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Wrong ROOT/STEM Tag (%)")
    axes[1].set_title(
        f"{model_tag} — Orthographic Prior (Latin-STEM | Cyr-STEM | ROOT)"
    )
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(plot_dir / "04_ablation_necessity_and_prior.png", dpi=200)
    plt.close(fig)


def stage_ablate(
    adapter: ModelAdapter,
    meta: dict[str, Any],
    all_pairs: list[dict[str, Any]],
    patching_data: dict[str, Any],
    out_dir: Path,
    n_cf_pairs: int,
    n_native_per_lang: int,
    n_rand_seeds: int,
    batch_size: int,
    model_tag: str,
    override_tag: list[tuple[int, int]] | None = None,
    override_bnd: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    print("\n" + "=" * 90)
    print(
        "STAGE 3 / 4: MEAN/ZERO ABLATION (NECESSITY, DOUBLE DISSOCIATION & ORTHOGRAPHIC PRIOR)"
    )
    print("=" * 90)

    selected = select_auto_heads(patching_data)
    tag_core = override_tag if override_tag is not None else selected["tag_core"]
    bnd_core = override_bnd if override_bnd is not None else selected["bnd_core"]
    full_circuit = list(dict.fromkeys(tag_core + bnd_core))

    fmt_h = lambda hs: [f"L{l:02d}H{h:02d}" for l, h in hs]
    print(f"[HEADS] tag_core ({len(tag_core)}):     {fmt_h(tag_core)}")
    print(f"[HEADS] bnd_core ({len(bnd_core)}):     {fmt_h(bnd_core)}")
    print(f"[HEADS] full_circuit ({len(full_circuit)}): {fmt_h(full_circuit)}")

    prompt_cfg = meta["prompt_cfg"]
    raw_map = meta["raw_lang_map"]
    test_dir = meta["test_dir"]

    # Калибровка head_means по всем 18 языкам
    calib_texts: list[str] = []
    for lang in ALL_18_LANGS:
        exs = json.loads(find_test_json(test_dir, lang).read_text(encoding="utf-8"))[
            "examples"
        ]
        step = max(1, len(exs) // 8)
        raw_l = raw_map.get(lang, lang)
        for r in exs[::step][:8]:
            calib_texts.append(
                build_prompt_text(prompt_cfg, adapter.tokenizer, r["word"], raw_l)
                + nfc(r["target"])
            )
    head_means = compute_head_means(adapter, calib_texts, batch_size=batch_size)
    print(f"[CALIB] head_means on {len(calib_texts)} seqs -> {tuple(head_means.shape)}")

    # Подготовка контрафактных промптов и нативного теста (7 STEM + 3 ROOT)
    tag_pairs = select_balanced_pairs(all_pairs, "tag_switch", n_cf_pairs)
    bnd_pairs = select_balanced_pairs(all_pairs, "boundary_same", n_cf_pairs)
    tag_src_p = [
        build_prompt_text(
            prompt_cfg,
            adapter.tokenizer,
            p["word"],
            raw_map.get(p["src_lang"], p["src_lang"]),
        )
        for p in tag_pairs
    ]
    tag_dst_p = [
        build_prompt_text(
            prompt_cfg,
            adapter.tokenizer,
            p["word"],
            raw_map.get(p["dst_lang"], p["dst_lang"]),
        )
        for p in tag_pairs
    ]
    bnd_src_p = [
        build_prompt_text(
            prompt_cfg,
            adapter.tokenizer,
            p["word"],
            raw_map.get(p["src_lang"], p["src_lang"]),
        )
        for p in bnd_pairs
    ]
    bnd_dst_p = [
        build_prompt_text(
            prompt_cfg,
            adapter.tokenizer,
            p["word"],
            raw_map.get(p["dst_lang"], p["dst_lang"]),
        )
        for p in bnd_pairs
    ]

    native_items: list[dict[str, Any]] = []
    for lang in NATIVE_EVAL_LANGS:
        exs = json.loads(find_test_json(test_dir, lang).read_text(encoding="utf-8"))[
            "examples"
        ]
        step = max(1, len(exs) // n_native_per_lang)
        raw_l = raw_map.get(lang, lang)
        for r in exs[::step][:n_native_per_lang]:
            native_items.append(
                {
                    "lang": lang,
                    "word": r["word"],
                    "target": r["target"],
                    "prompt": build_prompt_text(
                        prompt_cfg, adapter.tokenizer, r["word"], raw_l
                    ),
                }
            )
    native_prompts = [it["prompt"] for it in native_items]

    # Слой-сбалансированный случайный контроль (с безопасным fallback для моделей с малым числом голов вроде Gemma-3)
    excluded_top20: set[tuple[int, int]] = set(full_circuit)
    for bname in ("tag_switch", "boundary_same"):
        for r in patching_data.get(bname, {}).get("top_heads", []):
            excluded_top20.add((int(r["layer"]), int(r["head"])))
    layer_counts = Counter(l for l, _ in full_circuit)

    conditions: list[tuple[str, list[tuple[int, int]], str]] = [
        ("baseline", [], "mean"),
        ("tag_core", tag_core, "mean"),
        ("bnd_core", bnd_core, "mean"),
        ("full_circuit", full_circuit, "mean"),
        ("full_circuit_zero", full_circuit, "zero"),
    ]
    for seed in range(n_rand_seeds):
        rng = random.Random(2026 + seed)
        r_heads: list[tuple[int, int]] = []
        for li, cnt in sorted(layer_counts.items()):
            pool = [
                (li, hi)
                for hi in range(adapter.n_heads)
                if (li, hi) not in excluded_top20
            ]
            if len(pool) < cnt:
                pool = [
                    (li, hi)
                    for hi in range(adapter.n_heads)
                    if (li, hi) not in set(full_circuit)
                ]
            r_heads.extend(rng.sample(pool, min(cnt, len(pool))))
        conditions.append((f"rand_matched_s{seed}", sorted(r_heads), "mean"))

    results: dict[str, Any] = {}
    for cname, heads, mode in conditions:
        print(f"  Running {cname:<18} (k={len(heads)}, mode={mode})...")
        handles = register_ablation_hooks(adapter, heads, head_means, mode)
        try:
            p_ts = adapter.greedy_generate(tag_src_p, batch_size=batch_size)
            p_td = adapter.greedy_generate(tag_dst_p, batch_size=batch_size)
            p_bs = adapter.greedy_generate(bnd_src_p, batch_size=batch_size)
            p_bd = adapter.greedy_generate(bnd_dst_p, batch_size=batch_size)
            p_nat = adapter.greedy_generate(native_prompts, batch_size=batch_size)
        finally:
            for h in handles:
                h.remove()

        native_by_lang = _eval_native_suite(native_items, p_nat)
        results[cname] = {
            "heads": fmt_h(heads),
            "ablation_mode": mode,
            "counterfactual": {
                "tag_switch": _eval_cf_suite(tag_pairs, p_ts, p_td),
                "boundary_same": _eval_cf_suite(bnd_pairs, p_bs, p_bd),
            },
            "native_by_lang": native_by_lang,
            "native_macro": {
                k: sum(native_by_lang[l][k] for l in NATIVE_EVAL_LANGS)
                / len(NATIVE_EVAL_LANGS)
                for k in ("wa", "uwa", "tag_gap", "recon", "wrong_rs")
            },
        }

    # Усредняем случайные сиды
    seed_keys = [f"rand_matched_s{s}" for s in range(n_rand_seeds)]
    rand_avg: dict[str, Any] = {
        "heads": ["avg_of_seeds"],
        "ablation_mode": "mean",
        "counterfactual": {},
        "native_by_lang": {},
        "native_macro": {},
    }
    for bname in ("tag_switch", "boundary_same"):
        rand_avg["counterfactual"][bname] = {
            k: sum(results[sk]["counterfactual"][bname][k] for sk in seed_keys)
            / n_rand_seeds
            for k in results[seed_keys[0]]["counterfactual"][bname]
        }
    for lang in NATIVE_EVAL_LANGS:
        rand_avg["native_by_lang"][lang] = {
            k: sum(results[sk]["native_by_lang"][lang][k] for sk in seed_keys)
            / n_rand_seeds
            for k in ("n", "wa", "uwa", "tag_gap", "recon", "wrong_rs")
        }
    rand_avg["native_macro"] = {
        k: sum(results[sk]["native_macro"][k] for sk in seed_keys) / n_rand_seeds
        for k in ("wa", "uwa", "tag_gap", "recon", "wrong_rs")
    }
    results["rand_matched_avg"] = rand_avg

    # Печать сводной таблицы
    print(
        f"\n{'CONDITION':<18} | {'K':>2} | {'CF_TAG%':>7} | {'CF_BND%':>7} | {'NAT_WA%':>7} | {'NAT_UWA%':>8} | {'W_RS%':>6} | {'RECON%':>6}"
    )
    print("-" * 82)
    for cname in (
        "baseline",
        "tag_core",
        "bnd_core",
        "full_circuit",
        "full_circuit_zero",
        "rand_matched_avg",
    ):
        r = results[cname]
        k_val = len(full_circuit) if cname == "rand_matched_avg" else len(r["heads"])
        print(
            f"{cname:<18} | {k_val:2d} | {100 * r['counterfactual']['tag_switch']['root_stem_sw']:6.1f}% | "
            f"{100 * r['counterfactual']['boundary_same']['bnd_chg_rate']:6.1f}% | "
            f"{100 * r['native_macro']['wa']:6.1f}% | {100 * r['native_macro']['uwa']:7.1f}% | "
            f"{100 * r['native_macro']['wrong_rs']:5.1f}% | {100 * r['native_macro']['recon']:5.1f}%"
        )

    payload = {
        "selected_heads": {
            "tag_core": fmt_h(tag_core),
            "bnd_core": fmt_h(bnd_core),
            "full_circuit": fmt_h(full_circuit),
        },
        "results": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_ablation(payload, out_dir / "plots", model_tag)
    print(f"\n[STAGE 3 DONE] Saved -> {out_dir / 'ablation_results.json'}")
    return payload


# ============================================================================
# STAGE 4: BASE vs LoRA (нормы дельт LoRA + внимание Base vs SFT)
# ============================================================================
def _extract_lora_delta(mod: torch.nn.Module) -> torch.Tensor | None:
    if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
        return None
    active = (
        mod.active_adapters[0]
        if getattr(mod, "active_adapters", None)
        else next(iter(mod.lora_A.keys()), None)
    )
    if active is None or active not in mod.lora_A:
        return None
    A = mod.lora_A[active].weight.detach().float()
    B = mod.lora_B[active].weight.detach().float()
    return (B @ A) * float(mod.scaling[active])


def analyze_lora_deltas(
    peft_adapter: ModelAdapter, core_heads: list[tuple[int, int]]
) -> list[dict[str, Any]]:
    n_h, n_kv, h_d = (
        peft_adapter.n_heads,
        peft_adapter.n_kv_heads,
        peft_adapter.head_dim,
    )
    gqa = n_h // n_kv
    layer_norms: dict[int, dict[str, torch.Tensor]] = {}

    for li in sorted({l for l, _ in core_heads}):
        attn = peft_adapter.layers[li].self_attn
        entry: dict[str, torch.Tensor] = {}
        for name, proj, cnt, is_out in (
            ("q", attn.q_proj, n_h, False),
            ("o", attn.o_proj, n_h, True),
            ("k", attn.k_proj, n_kv, False),
            ("v", attn.v_proj, n_kv, False),
        ):
            d = _extract_lora_delta(proj)
            if d is not None:
                entry[name] = (
                    d.view(-1, cnt, h_d).norm(dim=(0, 2))
                    if is_out
                    else d.view(cnt, h_d, -1).norm(dim=(1, 2))
                ).cpu()
        layer_norms[li] = entry

    records: list[dict[str, Any]] = []
    for li, hi in core_heads:
        kv_i = hi // gqa
        rec: dict[str, Any] = {
            "label": f"L{li:02d}H{hi:02d}",
            "layer": li,
            "head": hi,
            "kv_group": kv_i,
        }
        ln = layer_norms[li]
        for proj, idx, total in (
            ("q", hi, n_h),
            ("o", hi, n_h),
            ("k", kv_i, n_kv),
            ("v", kv_i, n_kv),
        ):
            if proj in ln:
                vec = ln[proj]
                val = float(vec[idx].item())
                med = float(vec.median().item())
                rk = int((vec > val).sum().item()) + 1
                rec[f"{proj}_norm"] = val
                rec[f"{proj}_rank"] = f"{rk}/{total}"
                rec[f"{proj}_vs_med"] = val / max(med, 1e-12)
        records.append(rec)
    return records


def plot_base_vs_lora(bvl_data: dict[str, Any], plot_dir: Path, model_tag: str) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    heads = [r["label"] for r in bvl_data["lora_deltas"]]
    if not heads:
        return
    x = np.arange(len(heads))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for ax, bname, metric, title in (
        (
            axes[0],
            "tag_switch",
            "last_to_lang",
            f"{model_tag} — Attn last->code (tag_switch)",
        ),
        (
            axes[1],
            "boundary_same",
            "word_to_lang",
            f"{model_tag} — Attn word->code (boundary_same)",
        ),
    ):
        if bname not in bvl_data["attention"]:
            ax.axis("off")
            continue
        bv = [bvl_data["attention"][bname]["base"][h][metric] for h in heads]
        sv = [bvl_data["attention"][bname]["sft"][h][metric] for h in heads]
        ax.bar(x - w / 2, bv, width=w, color="#94A3B8", label="Base")
        ax.bar(x + w / 2, sv, width=w, color="#2563EB", label="SFT (LoRA)")
        for xi, (vb, vs) in enumerate(zip(bv, sv)):
            ax.text(xi - w / 2, vb + 0.012, f"{vb:.2f}", ha="center", fontsize=8)
            ax.text(
                xi + w / 2,
                vs + 0.012,
                f"{vs:.2f}",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(heads, rotation=20, ha="right")
        ax.set_ylim(0, max(0.75, max(bv + sv) + 0.12))
        ax.set_ylabel("Mean Attention Weight")
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(plot_dir / "05_base_vs_lora_heads.png", dpi=200)
    plt.close(fig)


def stage_base_vs_lora(
    meta: dict[str, Any],
    all_pairs: list[dict[str, Any]],
    core_heads: list[tuple[int, int]],
    out_dir: Path,
    n_attn_pairs: int,
    model_tag: str,
) -> dict[str, Any]:
    print("\n" + "=" * 90)
    print("STAGE 4 / 4: BASE vs LoRA ANALYSIS (DELTA NORMS & ATTENTION TO LANG CODE)")
    print("=" * 90)

    peft_adapter = load_peft_adapter(meta, merge=False)
    lora_deltas = analyze_lora_deltas(peft_adapter, core_heads)

    print(
        f"\n{'HEAD':<8} | {'q_norm (rank, xMed)':<22} | {'o_norm (rank, xMed)':<22} | {'k_norm (rank, xMed)':<22}"
    )
    print("-" * 82)
    for r in lora_deltas:

        def _f(p: str) -> str:
            return (
                f"{r[f'{p}_norm']:.3f} ({r[f'{p}_rank']}, {r[f'{p}_vs_med']:.2f}x)"
                if f"{p}_norm" in r
                else "n/a"
            )

        print(f"{r['label']:<8} | {_f('q'):<22} | {_f('o'):<22} | {_f('k'):<22}")

    bench_pairs = {
        b: select_balanced_pairs(all_pairs, b, n_attn_pairs)
        for b in ("tag_switch", "boundary_same")
    }
    peft_adapter.set_attn_impl("eager")

    attn_cmp: dict[str, dict[str, Any]] = {}
    with peft_adapter.model.disable_adapter():
        for bname, items in bench_pairs.items():
            if items:
                attn_cmp.setdefault(bname, {})["base"] = measure_attention_for_heads(
                    peft_adapter, items, core_heads, batch_size=32
                )

    # Вмерживаем и мерим SFT
    merged_model = peft_adapter.model.merge_and_unload().to("cuda").eval()
    sft_adapter = ModelAdapter.from_model(merged_model, peft_adapter.tokenizer)
    sft_adapter.set_attn_impl("eager")
    for bname, items in bench_pairs.items():
        if items:
            attn_cmp[bname]["sft"] = measure_attention_for_heads(
                sft_adapter, items, core_heads, batch_size=32
            )

    for bname, d in attn_cmp.items():
        print(f"\n[ATTN BASE vs SFT: {bname}]")
        print(
            f"{'HEAD':<8} | {'BASE lst':>8} | {'SFT lst':>8} || {'BASE wrd':>8} | {'SFT wrd':>8} || {'BASE max':>8} | {'SFT max':>8}"
        )
        print("-" * 74)
        for l, h in core_heads:
            lbl = f"L{l:02d}H{h:02d}"
            b, s = d["base"][lbl], d["sft"][lbl]
            print(
                f"{lbl:<8} | {b['last_to_lang']:8.4f} | {s['last_to_lang']:8.4f} || "
                f"{b['word_to_lang']:8.4f} | {s['word_to_lang']:8.4f} || {b['max_to_lang']:8.4f} | {s['max_to_lang']:8.4f}"
            )

    payload = {"lora_deltas": lora_deltas, "attention": attn_cmp}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "base_vs_lora.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_base_vs_lora(payload, out_dir / "plots", model_tag)
    print(f"\n[STAGE 4 DONE] Saved -> {out_dir / 'base_vs_lora.json'}")
    return payload


# ============================================================================
# MAIN CLI
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Универсальный пайплайн механистической интерпретации (Qwen3 / Gemma3)"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Папка завершённого эксперимента (где лежит run_info.json)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Куда сохранять артефакты (по умолчанию <run-dir>/interp)",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("collect", "patch", "ablate", "base_vs_lora"),
        default=["collect", "patch", "ablate", "base_vs_lora"],
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Пропускать этап, если его итоговый JSON уже есть",
    )
    parser.add_argument(
        "--n-words-per-lang",
        type=int,
        default=200,
        help="Слов на исходный язык в Stage 1 (collect)",
    )
    parser.add_argument(
        "--max-patch-examples",
        type=int,
        default=64,
        help="Пар на бенчмарк в Stage 2 (patch)",
    )
    parser.add_argument(
        "--n-cf-pairs", type=int, default=100, help="Пар на бенчмарк в Stage 3 (ablate)"
    )
    parser.add_argument(
        "--n-native-per-lang",
        type=int,
        default=100,
        help="Слов на язык в нативном тесте Stage 3",
    )
    parser.add_argument("--n-rand-seeds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--override-tag-heads",
        nargs="*",
        default=None,
        help="Ручной список голов тегсета (например: L24H25 L24H26)",
    )
    parser.add_argument(
        "--override-bnd-heads",
        nargs="*",
        default=None,
        help="Ручной список голов границ (например: L24H27 L04H01)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or (args.run_dir / "interp")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_run_metadata(args.run_dir)
    model_tag = Path(meta["model_name"]).name
    stages = set(args.stages)

    need_merged = bool(stages & {"collect", "patch", "ablate"})
    pairs_path = out_dir / "counterfactual_pairs.json"
    patch_path = out_dir / "patching_results.json"
    ablate_path = out_dir / "ablation_results.json"
    bvl_path = out_dir / "base_vs_lora.json"

    # Проверяем, реально ли нужны этапы 1–3 с учётом --skip-existing
    run_collect = "collect" in stages and not (
        args.skip_existing and pairs_path.exists()
    )
    run_patch = "patch" in stages and not (args.skip_existing and patch_path.exists())
    run_ablate = "ablate" in stages and not (
        args.skip_existing and ablate_path.exists()
    )
    run_bvl = "base_vs_lora" in stages and not (
        args.skip_existing and bvl_path.exists()
    )

    adapter: ModelAdapter | None = None
    if run_collect or run_patch or run_ablate:
        adapter = load_peft_adapter(meta, merge=True)

    # --- Stage 1 ---
    if run_collect:
        assert adapter is not None
        all_pairs = stage_collect(
            adapter, meta, out_dir, args.n_words_per_lang, args.batch_size
        )
    elif pairs_path.exists():
        all_pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
        print(f"[SKIP] Loaded {len(all_pairs)} existing pairs from {pairs_path}")
    else:
        raise FileNotFoundError(f"Нет {pairs_path} — сначала запустите этап collect.")

    # --- Stage 2 ---
    if run_patch:
        assert adapter is not None
        patching_data = stage_patch(
            adapter,
            all_pairs,
            out_dir,
            args.max_patch_examples,
            args.batch_size,
            model_tag,
        )
    elif patch_path.exists():
        patching_data = json.loads(patch_path.read_text(encoding="utf-8"))
        print(f"[SKIP] Loaded existing patching results from {patch_path}")
    elif run_ablate or run_bvl:
        raise FileNotFoundError(f"Нет {patch_path} — сначала запустите этап patch.")
    else:
        patching_data = {}

    # --- Stage 3 ---
    override_tag = parse_head_list(args.override_tag_heads)
    override_bnd = parse_head_list(args.override_bnd_heads)
    if run_ablate:
        assert adapter is not None
        ablation_data = stage_ablate(
            adapter,
            meta,
            all_pairs,
            patching_data,
            out_dir,
            n_cf_pairs=args.n_cf_pairs,
            n_native_per_lang=args.n_native_per_lang,
            n_rand_seeds=args.n_rand_seeds,
            batch_size=args.batch_size,
            model_tag=model_tag,
            override_tag=override_tag,
            override_bnd=override_bnd,
        )
    elif ablate_path.exists():
        ablation_data = json.loads(ablate_path.read_text(encoding="utf-8"))
        print(f"[SKIP] Loaded existing ablation results from {ablate_path}")
    else:
        ablation_data = {}

    # Освобождаем VRAM перед загрузкой unmerged LoRA для Stage 4
    if adapter is not None:
        del adapter
        gc.collect()
        torch.cuda.empty_cache()

    # --- Stage 4 ---
    if run_bvl:
        if ablation_data and "selected_heads" in ablation_data:
            core_heads = (
                parse_head_list(ablation_data["selected_heads"]["full_circuit"]) or []
            )
        else:
            sel = select_auto_heads(patching_data)
            t_h = override_tag if override_tag is not None else sel["tag_core"]
            b_h = override_bnd if override_bnd is not None else sel["bnd_core"]
            core_heads = list(dict.fromkeys(t_h + b_h))
        stage_base_vs_lora(
            meta,
            all_pairs,
            core_heads,
            out_dir,
            n_attn_pairs=args.max_patch_examples,
            model_tag=model_tag,
        )

    print(f"\n[ALL DONE] Outputs & plots saved to -> {out_dir}")


if __name__ == "__main__":
    main()
