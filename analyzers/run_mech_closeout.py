#!/usr/bin/env python3
"""Финальная допроверка механистики Qwen3-4B:
(A) Base vs LoRA (attention на код языка + норма дельты LoRA по головам)
(B) Орфографический приор на всех 7 STEM-языках (Latin-STEM vs Cyrillic-STEM) + 3 ROOT контроля.
"""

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


ALL_18_LANGS = (
    "bel",
    "ces",
    "dan",
    "eng",
    "evn",
    "fra",
    "hin",
    "hrv",
    "ita",
    "kan",
    "mal",
    "mar",
    "pol",
    "rus",
    "sah",
    "slv",
    "swe",
    "xal",
)
LATIN_STEM = ["pol", "ces", "hrv", "slv"]
CYR_STEM = ["sah", "xal", "evn"]
ROOT_CTRL = ["rus", "eng", "fra"]
EVAL_LANGS = LATIN_STEM + CYR_STEM + ROOT_CTRL

SAME_TAGSET_PAIRS = {"rus->bel", "bel->rus", "ces->pol", "pol->ces", "eng->fra"}
CORE_HEADS: list[tuple[int, int]] = [
    (24, 25),
    (24, 26),
    (24, 27),
    (23, 8),
    (4, 1),
    (1, 3),
]

CIRCUIT_GROUPS: dict[str, list[tuple[int, int]]] = {
    "baseline": [],
    "tag_core_2": [(24, 25), (24, 26)],
    "bnd_core_4": [(24, 27), (4, 1), (23, 8), (1, 3)],
    "full_circuit_6": [(24, 25), (24, 26), (24, 27), (23, 8), (4, 1), (1, 3)],
}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def parse_morphs(s: str) -> tuple[list[tuple[str, str]], bool]:
    s = nfc(s)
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
    return nfc("".join(m for m, _ in parts)) == nfc(word)


def morph_strings(s: str) -> list[str]:
    parts, _ = parse_morphs(s)
    return [m for m, _ in parts]


def core_tag_of(s: str) -> str | None:
    parts, _ = parse_morphs(s)
    tags = {t for _, t in parts}
    has_r, has_s = "ROOT" in tags, "STEM" in tags
    if has_r and not has_s:
        return "ROOT"
    if has_s and not has_r:
        return "STEM"
    if has_r and has_s:
        return "BOTH"
    return None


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
    prompt_cfg: Any, tokenizer: AutoTokenizer, word: str, raw_lang: str
) -> str:
    cfg_dict = OmegaConf.to_container(prompt_cfg, resolve=True)
    assert isinstance(cfg_dict, dict)
    word = nfc(word)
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


def select_balanced_pairs(
    all_pairs: list[dict[str, Any]], mode: str, max_examples: int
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
    else:
        raise ValueError(mode)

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


def get_word_span(item: dict[str, Any], im_start_id: int | None) -> tuple[int, int]:
    prompt_ids = item["clean_prompt_ids"]
    prompt_len = len(prompt_ids)
    lang_end = max(item["lang_diff_positions"]) + 1
    assist_start = prompt_len
    if im_start_id is not None:
        starts = [i for i, tid in enumerate(prompt_ids) if tid == im_start_id]
        if starts and starts[-1] >= lang_end:
            assist_start = starts[-1]
    return lang_end, assist_start


# ---------------------------------------------------------------------------
# ЧАСТЬ A: Base vs LoRA (веса LoRA по головам + Attention на код языка)
# ---------------------------------------------------------------------------
def extract_lora_delta(mod: torch.nn.Module) -> torch.Tensor | None:
    if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
        return None
    if hasattr(mod, "active_adapters") and mod.active_adapters:
        active = mod.active_adapters[0]
    else:
        keys = list(mod.lora_A.keys())
        if not keys:
            return None
        active = keys[0]
    if active not in mod.lora_A or active not in mod.lora_B:
        return None
    A = mod.lora_A[active].weight.detach().float()
    B = mod.lora_B[active].weight.detach().float()
    scaling = float(mod.scaling[active])
    return (B @ A) * scaling


def analyze_lora_head_deltas(peft_model: torch.nn.Module) -> dict[str, Any]:
    base = (
        peft_model.get_base_model()
        if hasattr(peft_model, "get_base_model")
        else peft_model
    )
    layers = base.model.layers
    n_heads = base.config.num_attention_heads
    n_kv = base.config.num_key_value_heads
    head_dim = layers[0].self_attn.o_proj.in_features // n_heads
    gqa_group = n_heads // n_kv

    per_head_records: list[dict[str, Any]] = []
    layer_cache: dict[int, dict[str, torch.Tensor]] = {}

    for li in sorted({l for l, _ in CORE_HEADS}):
        attn = layers[li].self_attn
        entry: dict[str, torch.Tensor] = {}
        dq = extract_lora_delta(attn.q_proj)
        if dq is not None:
            entry["q"] = dq.view(n_heads, head_dim, -1).norm(dim=(1, 2)).cpu()
        do = extract_lora_delta(attn.o_proj)
        if do is not None:
            entry["o"] = do.view(-1, n_heads, head_dim).norm(dim=(0, 2)).cpu()
        dk = extract_lora_delta(attn.k_proj)
        if dk is not None:
            entry["k"] = dk.view(n_kv, head_dim, -1).norm(dim=(1, 2)).cpu()
        dv = extract_lora_delta(attn.v_proj)
        if dv is not None:
            entry["v"] = dv.view(n_kv, head_dim, -1).norm(dim=(1, 2)).cpu()
        layer_cache[li] = entry

    def _rank_and_ratio(vec: torch.Tensor, idx: int) -> tuple[float, int, float]:
        val = float(vec[idx].item())
        med = float(vec.median().item())
        rank = int((vec > val).sum().item()) + 1
        return val, rank, val / max(med, 1e-12)

    for li, hi in CORE_HEADS:
        kv_i = hi // gqa_group
        rec: dict[str, Any] = {
            "label": f"L{li:02d}H{hi:02d}",
            "layer": li,
            "head": hi,
            "kv_group": kv_i,
        }
        lc = layer_cache[li]
        for proj, idx, total in (
            ("q", hi, n_heads),
            ("o", hi, n_heads),
            ("k", kv_i, n_kv),
            ("v", kv_i, n_kv),
        ):
            if proj in lc:
                v, rk, rat = _rank_and_ratio(lc[proj], idx)
                rec[f"{proj}_norm"] = v
                rec[f"{proj}_rank"] = f"{rk}/{total}"
                rec[f"{proj}_vs_med"] = rat
        per_head_records.append(rec)

    return {"core_heads_lora": per_head_records}


@torch.inference_mode()
def measure_attention_to_lang(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    items: list[dict[str, Any]],
    batch_size: int = 32,
) -> dict[str, dict[str, float]]:
    """Считает веса внимания (last->code, word->code, max->code) для CORE_HEADS и среднее по слою."""
    device = next(model.parameters()).device
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    if im_start_id == tokenizer.unk_token_id:
        im_start_id = None

    sums = {f"L{l:02d}H{h:02d}": [0.0, 0.0, 0.0] for l, h in CORE_HEADS}
    layer_sums = {l: [0.0, 0.0] for l in sorted({l for l, _ in CORE_HEADS})}
    n = len(items)

    for i in range(0, n, batch_size):
        chunk = items[i : i + batch_size]
        seqs = [it["clean_prompt_ids"] + it["prefix_ids"] for it in chunk]
        max_len = max(len(s) for s in seqs)
        bsz = len(chunk)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for b, s in enumerate(seqs):
            input_ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[b, : len(s)] = 1

        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=False,
            output_attentions=True,
        )
        for li in layer_sums:
            att_layer = out.attentions[li].float()  # [B, H, T, T]
            for b, it in enumerate(chunk):
                lp = it["lang_diff_positions"][0]
                last_p = len(seqs[b]) - 1
                ws, we = get_word_span(it, im_start_id)
                layer_sums[li][0] += att_layer[b, :, last_p, lp].mean().item()
                if we > ws:
                    layer_sums[li][1] += att_layer[b, :, ws:we, lp].mean().item()

            for l_c, h_c in CORE_HEADS:
                if l_c != li:
                    continue
                lbl = f"L{l_c:02d}H{h_c:02d}"
                att_h = att_layer[:, h_c, :, :]
                for b, it in enumerate(chunk):
                    lp = it["lang_diff_positions"][0]
                    last_p = len(seqs[b]) - 1
                    ws, we = get_word_span(it, im_start_id)
                    sums[lbl][0] += att_h[b, last_p, lp].item()
                    if we > ws:
                        sums[lbl][1] += att_h[b, ws:we, lp].mean().item()
                    if last_p >= lp + 1:
                        sums[lbl][2] += att_h[b, lp + 1 : last_p + 1, lp].max().item()
        del out

    res: dict[str, dict[str, float]] = {}
    for l_c, h_c in CORE_HEADS:
        lbl = f"L{l_c:02d}H{h_c:02d}"
        res[lbl] = {
            "last_to_lang": sums[lbl][0] / n,
            "word_to_lang": sums[lbl][1] / n,
            "max_to_lang": sums[lbl][2] / n,
            "layer_mean_last": layer_sums[l_c][0] / n,
            "layer_mean_word": layer_sums[l_c][1] / n,
        }
    return res


def set_attn_impl(model: torch.nn.Module, impl: str) -> str | None:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    prev = getattr(base.config, "_attn_implementation", None)
    if hasattr(base, "set_attn_implementation"):
        base.set_attn_implementation(impl)
    else:
        base.config._attn_implementation = impl
    return prev


# ---------------------------------------------------------------------------
# ЧАСТЬ B: Абляция на всех 7 STEM-языках + 3 ROOT-контролях
# ---------------------------------------------------------------------------
@torch.inference_mode()
def compute_head_means(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    calib_texts: list[str],
    batch_size: int,
) -> torch.Tensor:
    layers = model.model.layers
    n_layers = len(layers)
    n_heads = model.config.num_attention_heads
    head_dim = layers[0].self_attn.o_proj.in_features // n_heads
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    sums = torch.zeros(
        (n_layers, n_heads, head_dim), dtype=torch.float64, device=device
    )
    counts = torch.zeros(n_layers, dtype=torch.float64, device=device)
    current_mask: list[torch.Tensor | None] = [None]

    handles = []
    for li, layer in enumerate(layers):

        def _make_hook(l_idx: int):
            def _hook(_mod, inp):
                mask = current_mask[0]
                x = inp[0][mask].float().view(-1, n_heads, head_dim)
                sums[l_idx] += x.sum(dim=0).to(torch.float64)
                counts[l_idx] += x.shape[0]

            return _hook

        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(_make_hook(li)))

    try:
        for i in range(0, len(calib_texts), batch_size):
            chunk = calib_texts[i : i + batch_size]
            enc = tokenizer(
                chunk, return_tensors="pt", padding=True, add_special_tokens=False
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            current_mask[0] = enc["attention_mask"].bool()
            _ = model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return (sums / counts.clamp_min(1.0).view(n_layers, 1, 1)).to(dtype=dtype)


def register_mean_ablation(
    model: torch.nn.Module,
    heads: list[tuple[int, int]],
    head_means: torch.Tensor,
) -> list[Any]:
    if not heads:
        return []
    layers = model.model.layers
    n_heads = model.config.num_attention_heads
    head_dim = layers[0].self_attn.o_proj.in_features // n_heads

    by_layer: dict[int, list[int]] = defaultdict(list)
    for li, hi in heads:
        by_layer[li].append(hi)

    handles = []
    for li, hlist in by_layer.items():
        layer_means = head_means[li]

        def _make_hook(_hs: list[int], _lm: torch.Tensor):
            def _hook(_mod, inp):
                x = inp[0].clone()
                for hi in _hs:
                    s0, s1 = hi * head_dim, (hi + 1) * head_dim
                    x[:, :, s0:s1] = _lm[hi].view(1, 1, -1)
                return (x,) + inp[1:]

            return _hook

        handles.append(
            layers[li].self_attn.o_proj.register_forward_pre_hook(
                _make_hook(hlist, layer_means)
            )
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
    eos_ids = (
        getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    )

    preds: list[str] = []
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
        decoded = tokenizer.batch_decode(
            out[:, in_len:].cpu(), skip_special_tokens=True
        )
        for text in decoded:
            preds.append(nfc(text.split("\n")[0].strip()))
    return preds


def eval_languages(
    items: list[dict[str, Any]], preds: list[str]
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    for it, pr in zip(items, preds):
        grouped[it["lang"]].append((it, pr))

    out: dict[str, dict[str, float]] = {}
    for lang in EVAL_LANGS:
        rows = grouped[lang]
        n = len(rows)
        wa = uwa = rec = wrong_rs = rs_tot = 0
        for it, pr in rows:
            t, w = nfc(it["target"]), nfc(it["word"])
            r_ok = reconstructs(pr, w)
            rec += int(r_ok)
            wa += int(pr == t)
            uwa += int(r_ok and morph_strings(pr) == morph_strings(t))
            g_core = core_tag_of(t)
            if g_core in ("ROOT", "STEM"):
                rs_tot += 1
                p_core = core_tag_of(pr)
                if p_core in ("ROOT", "STEM") and p_core != g_core:
                    wrong_rs += 1
        out[lang] = {
            "n": n,
            "wa": wa / n,
            "uwa": uwa / n,
            "tag_gap": (uwa - wa) / n,
            "recon": rec / n,
            "wrong_rs": wrong_rs / max(1, rs_tot),
        }
    return out


def save_plots(
    base_vs_lora: dict[str, Any], stem_res: dict[str, Any], plot_dir: Path
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    plot_dir.mkdir(parents=True, exist_ok=True)
    heads = [f"L{l:02d}H{h:02d}" for l, h in CORE_HEADS]
    x = np.arange(len(heads))

    # 1. Base vs LoRA attention weights
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    w = 0.36
    for ax, bname, metric, title in (
        (
            axes[0],
            "tag_switch",
            "last_to_lang",
            "Attention: last_tok -> lang_code (tag_switch)",
        ),
        (
            axes[1],
            "boundary_same",
            "word_to_lang",
            "Attention: word_tokens -> lang_code (boundary_same)",
        ),
    ):
        base_v = [base_vs_lora["attention"][bname]["base"][h][metric] for h in heads]
        sft_v = [base_vs_lora["attention"][bname]["sft"][h][metric] for h in heads]
        b1 = ax.bar(x - w / 2, base_v, width=w, color="#94A3B8", label="Base Qwen3-4B")
        b2 = ax.bar(x + w / 2, sft_v, width=w, color="#2563EB", label="SFT (LoRA)")
        for bar, v in zip(b1, base_v):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                fontsize=8,
            )
        for bar, v in zip(b2, sft_v):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(heads)
        ax.set_ylim(0, max(0.75, max(base_v + sft_v) + 0.12))
        ax.set_ylabel("Mean Attention Weight")
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(plot_dir / "base_vs_lora_heads.png", dpi=200)
    plt.close(fig)

    # 2. Orthographic Prior across all 7 STEM + 3 ROOT controls
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    xl = np.arange(len(EVAL_LANGS))
    base_wa = [100 * stem_res["baseline"][l]["wa"] for l in EVAL_LANGS]
    full_wa = [100 * stem_res["full_circuit_6"][l]["wa"] for l in EVAL_LANGS]
    full_uwa = [100 * stem_res["full_circuit_6"][l]["uwa"] for l in EVAL_LANGS]
    full_wrs = [100 * stem_res["full_circuit_6"][l]["wrong_rs"] for l in EVAL_LANGS]
    rand_wrs = [100 * stem_res["rand_matched_6_avg"][l]["wrong_rs"] for l in EVAL_LANGS]

    w3 = 0.27
    axes[0].bar(xl - w3, base_wa, width=w3, color="#2563EB", label="Baseline WA")
    axes[0].bar(xl, full_wa, width=w3, color="#E11D48", label="Full-6 Ablated WA")
    axes[0].bar(
        xl + w3,
        full_uwa,
        width=w3,
        color="#0D9488",
        label="Full-6 Ablated Unlabeled WA",
    )
    axes[0].axvline(3.5, color="#475569", linestyle=":", linewidth=1.2)
    axes[0].axvline(6.5, color="#475569", linestyle=":", linewidth=1.2)
    axes[0].set_xticks(xl)
    axes[0].set_xticklabels([l.upper() for l in EVAL_LANGS])
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("%")
    axes[0].set_title("WA vs Unlabeled WA: Latin-STEM | Cyrillic-STEM | ROOT")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    w2 = 0.36
    axes[1].bar(
        xl - w2 / 2,
        full_wrs,
        width=w2,
        color="#E11D48",
        label="Full-6 Ablated: Wrong R/S %",
    )
    axes[1].bar(
        xl + w2 / 2,
        rand_wrs,
        width=w2,
        color="#94A3B8",
        label="Rand-6 Matched: Wrong R/S %",
    )
    for xi, v in zip(xl, full_wrs):
        axes[1].text(
            xi - w2 / 2,
            v + 1.5,
            f"{v:.0f}%",
            ha="center",
            fontsize=8,
            fontweight="bold",
        )
    axes[1].axvline(3.5, color="#475569", linestyle=":", linewidth=1.2)
    axes[1].axvline(6.5, color="#475569", linestyle=":", linewidth=1.2)
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels([l.upper() for l in EVAL_LANGS])
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Wrong ROOT/STEM Tag (%)")
    axes[1].set_title("Orthographic Prior: Collapse into Default ROOT Tag")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(plot_dir / "stem_orthographic_prior.png", dpi=200)
    plt.close(fig)
    print(f"[PLOTS] Saved 2 figures -> {plot_dir}")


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
            "outputs/2026-12-16/19-28-38_multilang-18-root/interp/closeout_4b"
        ),
    )
    parser.add_argument("--n-per-lang", type=int, default=100)
    parser.add_argument("--n-attn-pairs", type=int, default=64)
    parser.add_argument("--n-rand-seeds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    run_info = json.loads((args.run_dir / "run_info.json").read_text(encoding="utf-8"))
    ckpt_path = run_info["stages"]["target"]["best_ckpt"]
    train_cfg = OmegaConf.load(args.run_dir / "train/.hydra/config.yaml")
    model_name = train_cfg.model.model_cfg.model_name

    print(f"[INFO] Model: {model_name}\n[INFO] Ckpt:  {ckpt_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    module = hydra.utils.instantiate(
        train_cfg.model,
        tokenizer=tokenizer,
        ckpt_path=ckpt_path,
        save_path=str(args.run_dir / "test"),
        _recursive_=False,
    )
    peft_model = module.model.to("cuda").eval()

    # =========================================================================
    # ЧАСТЬ A: Base vs LoRA
    # =========================================================================
    print("\n" + "=" * 88)
    print(
        "PART A: BASE vs LoRA ANALYSIS (LoRA per-head delta norms + Attention to lang_code pos 44)"
    )
    print("=" * 88)

    lora_stats = analyze_lora_head_deltas(peft_model)
    print(
        "\n[A1] LoRA Delta Frobenius Norms (||alpha * B @ A||_F) for Core Router Heads:"
    )
    print(
        f"{'HEAD':<8} | {'q_norm (rank, xMed)':<22} | {'o_norm (rank, xMed)':<22} | {'k_norm (rank, xMed)':<22} | {'v_norm (rank, xMed)':<22}"
    )
    print("-" * 106)
    for r in lora_stats["core_heads_lora"]:

        def _fmt(p: str) -> str:
            if f"{p}_norm" not in r:
                return "n/a"
            return f"{r[f'{p}_norm']:.3f} ({r[f'{p}_rank']}, {r[f'{p}_vs_med']:.2f}x)"

        print(
            f"{r['label']:<8} | {_fmt('q'):<22} | {_fmt('o'):<22} | {_fmt('k'):<22} | {_fmt('v'):<22}"
        )

    all_pairs = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    bench_pairs = {
        "tag_switch": select_balanced_pairs(all_pairs, "tag_switch", args.n_attn_pairs),
        "boundary_same": select_balanced_pairs(
            all_pairs, "boundary_same", args.n_attn_pairs
        ),
    }

    prev_impl = set_attn_impl(peft_model, "eager")
    attn_comparison: dict[str, dict[str, Any]] = {}
    with peft_model.disable_adapter():
        for bname, items in bench_pairs.items():
            attn_comparison.setdefault(bname, {})["base"] = measure_attention_to_lang(
                peft_model, tokenizer, items, batch_size=32
            )

    # Вмерживаем LoRA и мерим SFT
    model = peft_model.merge_and_unload().to("cuda").eval()
    set_attn_impl(model, "eager")
    for bname, items in bench_pairs.items():
        attn_comparison[bname]["sft"] = measure_attention_to_lang(
            model, tokenizer, items, batch_size=32
        )
    if prev_impl:
        set_attn_impl(model, prev_impl)

    for bname in ("tag_switch", "boundary_same"):
        print(
            f"\n[A2] Attention to lang_code (pos 44) — {bname} (n={len(bench_pairs[bname])}):"
        )
        print(
            f"{'HEAD':<8} | {'BASE lst->cd':>12} | {'SFT lst->cd':>11} | {'d_lst':>7} || "
            f"{'BASE wrd->cd':>12} | {'SFT wrd->cd':>11} | {'d_wrd':>7} || {'BASE max':>8} | {'SFT max':>7}"
        )
        print("-" * 102)
        for l, h in CORE_HEADS:
            lbl = f"L{l:02d}H{h:02d}"
            b = attn_comparison[bname]["base"][lbl]
            s = attn_comparison[bname]["sft"][lbl]
            print(
                f"{lbl:<8} | {b['last_to_lang']:12.4f} | {s['last_to_lang']:11.4f} | {s['last_to_lang'] - b['last_to_lang']:+7.4f} || "
                f"{b['word_to_lang']:12.4f} | {s['word_to_lang']:11.4f} | {s['word_to_lang'] - b['word_to_lang']:+7.4f} || "
                f"{b['max_to_lang']:8.4f} | {s['max_to_lang']:7.4f}"
            )

    base_vs_lora = {"lora_deltas": lora_stats, "attention": attn_comparison}

    # =========================================================================
    # ЧАСТЬ B: Орфографический приор на всех 7 STEM-языках + 3 ROOT контроля
    # =========================================================================
    print("\n" + "=" * 88)
    print(
        "PART B: ORTHOGRAPHIC PRIOR ABLATION (Latin-STEM vs Cyrillic-STEM vs ROOT controls)"
    )
    print("=" * 88)

    test_txt = Path(train_cfg.datamodule.data_paths.test.path)
    raw_lang_map = detect_raw_lang_tokens(test_txt)
    prompt_cfg = train_cfg.datamodule.prompt
    test_dir = args.run_dir / "test"

    # Калибровка head_means по всем 18 языкам
    calib_texts: list[str] = []
    for lang in ALL_18_LANGS:
        exs = json.loads(
            (test_dir / f"test_{lang}_ep000_full.json").read_text(encoding="utf-8")
        )["examples"]
        step = max(1, len(exs) // 8)
        raw_l = raw_lang_map.get(lang, lang)
        for r in exs[::step][:8]:
            calib_texts.append(
                build_prompt_text(prompt_cfg, tokenizer, r["word"], raw_l)
                + nfc(r["target"])
            )
    head_means = compute_head_means(
        model, tokenizer, calib_texts, batch_size=args.batch_size
    )
    print(
        f"[CALIB] head_means computed on {len(calib_texts)} sequences -> {tuple(head_means.shape)}"
    )

    # Выборка оценки: 10 языков x 100 слов
    eval_items: list[dict[str, Any]] = []
    for lang in EVAL_LANGS:
        exs = json.loads(
            (test_dir / f"test_{lang}_ep000_full.json").read_text(encoding="utf-8")
        )["examples"]
        step = max(1, len(exs) // args.n_per_lang)
        raw_l = raw_lang_map.get(lang, lang)
        for r in exs[::step][: args.n_per_lang]:
            eval_items.append(
                {
                    "lang": lang,
                    "word": r["word"],
                    "target": r["target"],
                    "prompt": build_prompt_text(
                        prompt_cfg, tokenizer, r["word"], raw_l
                    ),
                }
            )
    eval_prompts = [it["prompt"] for it in eval_items]

    # Исключаем top-20 головы из обоих бенчмарков для слой-сбалансированного случайного контроля
    excluded: set[tuple[int, int]] = set(CORE_HEADS)
    if args.patching_json.exists():
        pdata = json.loads(args.patching_json.read_text(encoding="utf-8"))
        for bname in ("tag_switch", "boundary_same"):
            for hrec in pdata.get(bname, {}).get("top_heads", []):
                excluded.add((int(hrec["layer"]), int(hrec["head"])))

    n_heads = model.config.num_attention_heads
    target_layer_counts = {1: 1, 4: 1, 23: 1, 24: 3}
    conditions: list[tuple[str, list[tuple[int, int]]]] = list(CIRCUIT_GROUPS.items())
    for seed in range(args.n_rand_seeds):
        rng = random.Random(2026 + seed)
        r_heads: list[tuple[int, int]] = []
        for li, cnt in target_layer_counts.items():
            pool = [(li, hi) for hi in range(n_heads) if (li, hi) not in excluded]
            r_heads.extend(rng.sample(pool, cnt))
        conditions.append((f"rand_matched_6_s{seed}", sorted(r_heads)))

    stem_results: dict[str, dict[str, dict[str, float]]] = {}
    for cname, heads in conditions:
        print(f"  Evaluating {cname:<18} (k={len(heads)})...")
        handles = register_mean_ablation(model, heads, head_means)
        try:
            preds = greedy_generate(
                model, tokenizer, eval_prompts, batch_size=args.batch_size
            )
        finally:
            for h in handles:
                h.remove()
        stem_results[cname] = eval_languages(eval_items, preds)

    # Усредняем 3 случайных сида
    rand_avg: dict[str, dict[str, float]] = {}
    for lang in EVAL_LANGS:
        rand_avg[lang] = {}
        for k in ("n", "wa", "uwa", "tag_gap", "recon", "wrong_rs"):
            rand_avg[lang][k] = (
                sum(
                    stem_results[f"rand_matched_6_s{s}"][lang][k]
                    for s in range(args.n_rand_seeds)
                )
                / args.n_rand_seeds
            )
    stem_results["rand_matched_6_avg"] = rand_avg

    print("\n[B1] PER-LANGUAGE ABLATION TABLE (WA% / UWA% | Wrong R/S%):")
    print(
        f"{'GROUP':<10} | {'LANG':<4} | {'BASE WA':>7} | {'tag_core_2 (WA/UWA | W_RS)':<26} | "
        f"{'bnd_core_4 (WA/UWA | W_RS)':<26} | {'full_6 (WA/UWA | W_RS)':<26} | {'rand_6 (WA | W_RS)':<18}"
    )
    print("-" * 131)
    for grp_name, grp_langs in (
        ("LAT-STEM", LATIN_STEM),
        ("CYR-STEM", CYR_STEM),
        ("ROOT-CTRL", ROOT_CTRL),
    ):
        for lang in grp_langs:
            b = stem_results["baseline"][lang]

            def _cell(cn: str) -> str:
                d = stem_results[cn][lang]
                return f"{100 * d['wa']:5.1f}/{100 * d['uwa']:5.1f} | {100 * d['wrong_rs']:5.1f}%"

            ra = stem_results["rand_matched_6_avg"][lang]
            print(
                f"{grp_name:<10} | {lang:<4} | {100 * b['wa']:6.1f}% | {_cell('tag_core_2'):<26} | "
                f"{_cell('bnd_core_4'):<26} | {_cell('full_circuit_6'):<26} | {100 * ra['wa']:5.1f}% | {100 * ra['wrong_rs']:5.1f}%"
            )
        print("-" * 131)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "mech_closeout_4b.json"
    out_json.write_text(
        json.dumps(
            {"base_vs_lora": base_vs_lora, "stem_ablation": stem_results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SAVED] -> {out_json}")
    save_plots(base_vs_lora, stem_results, args.out_dir / "plots")


if __name__ == "__main__":
    main()
