#!/usr/bin/env python3
"""Общая инфраструктура для механистического анализа (Qwen3 и Gemma3)."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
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
LATIN_STEM_LANGS = ("pol", "ces", "hrv", "slv")
CYR_STEM_LANGS = ("sah", "xal", "evn")
ROOT_CTRL_LANGS = ("rus", "eng", "fra")
NATIVE_EVAL_LANGS = LATIN_STEM_LANGS + CYR_STEM_LANGS + ROOT_CTRL_LANGS

# Направленные пары для поведенческого аудита (кросс-тегсет + смена границ внутри одного тегсета)
DIRECTED_PAIRS: tuple[tuple[str, str], ...] = (
    # Cross-tagset (ROOT <-> STEM)
    ("rus", "pol"),
    ("pol", "rus"),
    ("bel", "pol"),
    ("pol", "bel"),
    ("rus", "ces"),
    ("ces", "rus"),
    ("eng", "pol"),
    ("pol", "eng"),
    ("eng", "ces"),
    ("ces", "eng"),
    ("fra", "pol"),
    ("rus", "sah"),
    ("sah", "rus"),
    # Same-tagset & same-script (сдвиг границ морфем)
    ("rus", "bel"),
    ("bel", "rus"),
    ("ces", "pol"),
    ("pol", "ces"),
    ("eng", "fra"),
    ("fra", "eng"),
    ("hrv", "slv"),
    ("slv", "hrv"),
    ("sah", "xal"),
    ("xal", "sah"),
)

SAME_TAGSET_PAIR_NAMES = {
    "rus->bel",
    "bel->rus",
    "ces->pol",
    "pol->ces",
    "eng->fra",
    "fra->eng",
    "hrv->slv",
    "slv->hrv",
    "sah->xal",
    "xal->sah",
}


# ============================================================================
# Морфемы и нормализация
# ============================================================================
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


def parse_head_list(head_strs: list[str] | None) -> list[tuple[int, int]] | None:
    if not head_strs:
        return None
    out: list[tuple[int, int]] = []
    for s in head_strs:
        m = re.fullmatch(r"L(\d+)H(\d+)", s.strip(), flags=re.IGNORECASE)
        if not m:
            raise ValueError(f"Неверный формат головы '{s}'. Ожидается вид L24H25.")
        out.append((int(m.group(1)), int(m.group(2))))
    return out


# ============================================================================
# Чтение артефактов эксперимента и промпты
# ============================================================================
def load_run_metadata(run_dir: Path) -> dict[str, Any]:
    run_info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    ckpt_path = run_info["stages"]["target"]["best_ckpt"]
    train_cfg = OmegaConf.load(run_dir / "train/.hydra/config.yaml")
    model_name = str(train_cfg.model.model_cfg.model_name)
    test_txt = Path(str(train_cfg.datamodule.data_paths.test))
    raw_lang_map = detect_raw_lang_tokens(test_txt)
    return {
        "run_info": run_info,
        "ckpt_path": ckpt_path,
        "train_cfg": train_cfg,
        "model_name": model_name,
        "prompt_cfg": train_cfg.datamodule.prompt,
        "raw_lang_map": raw_lang_map,
        "test_dir": run_dir / "test",
    }


def find_test_json(test_dir: Path, lang: str) -> Path:
    matches = sorted(test_dir.glob(f"test_{lang}_ep*_full.json"))
    if not matches:
        raise FileNotFoundError(f"Не найден test_{lang}_ep*_full.json в {test_dir}")
    return matches[-1]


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


def build_messages(
    prompt_cfg: Any,
    word: str,
    raw_lang: str,
    assistant_content: str | None = None,
) -> list[dict[str, str]]:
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
    if usr_key is None:
        raise KeyError(f"Не найден user-промпт в prompt_cfg: {list(cfg_dict.keys())}")

    messages: list[dict[str, str]] = []
    if sys_key is not None:
        messages.append(
            {"role": "system", "content": str(cfg_dict[sys_key]).format(**fmt_vars)}
        )
    messages.append(
        {"role": "user", "content": str(cfg_dict[usr_key]).format(**fmt_vars)}
    )
    if assistant_content is not None:
        messages.append({"role": "assistant", "content": nfc(assistant_content)})
    return messages


def _to_id_list(encoded: Any) -> list[int]:
    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    elif isinstance(encoded, dict):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(x) for x in encoded]


def apply_template_safe(
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    *,
    tokenize: bool,
    add_generation_prompt: bool,
) -> Any:
    kwargs: dict[str, Any] = {
        "tokenize": tokenize,
        "add_generation_prompt": add_generation_prompt,
    }
    if tokenize:
        kwargs["return_dict"] = False
    try:
        out = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        out = tokenizer.apply_chat_template(messages, **kwargs)
    return _to_id_list(out) if tokenize else out


def build_prompt_text(
    prompt_cfg: Any, tokenizer: AutoTokenizer, word: str, raw_lang: str
) -> str:
    msgs = build_messages(prompt_cfg, word, raw_lang, assistant_content=None)
    return str(
        apply_template_safe(tokenizer, msgs, tokenize=False, add_generation_prompt=True)
    )


def encode_prompt_ids(
    prompt_cfg: Any, tokenizer: AutoTokenizer, word: str, raw_lang: str
) -> list[int]:
    msgs = build_messages(prompt_cfg, word, raw_lang, assistant_content=None)
    return list(
        apply_template_safe(tokenizer, msgs, tokenize=True, add_generation_prompt=True)
    )


def encode_full_ids(
    prompt_cfg: Any, tokenizer: AutoTokenizer, word: str, raw_lang: str, answer: str
) -> list[int]:
    msgs = build_messages(prompt_cfg, word, raw_lang, assistant_content=answer)
    return list(
        apply_template_safe(tokenizer, msgs, tokenize=True, add_generation_prompt=False)
    )


# ============================================================================
# Универсальный адаптер моделей (Qwen3 / Gemma3)
# ============================================================================
def unwrap_base(model: torch.nn.Module) -> torch.nn.Module:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def extract_tensor(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def replace_tensor(output: Any, new_tensor: torch.Tensor) -> Any:
    return (new_tensor,) + output[1:] if isinstance(output, tuple) else new_tensor


@dataclass
class ModelAdapter:
    model: torch.nn.Module
    tokenizer: AutoTokenizer
    model_type: str
    layers: Any
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    needs_token_type_ids: bool
    turn_marker_id: int | None

    @classmethod
    def from_model(
        cls, model: torch.nn.Module, tokenizer: AutoTokenizer
    ) -> ModelAdapter:
        base = unwrap_base(model)
        root_cfg = base.config
        text_cfg = (
            root_cfg.text_config if hasattr(root_cfg, "text_config") else root_cfg
        )
        model_type = str(getattr(root_cfg, "model_type", "unknown"))

        if (
            hasattr(base, "model")
            and hasattr(base.model, "language_model")
            and hasattr(base.model.language_model, "layers")
        ):
            layers = base.model.language_model.layers
        elif (
            hasattr(base, "language_model")
            and hasattr(base.language_model, "model")
            and hasattr(base.language_model.model, "layers")
        ):
            layers = base.language_model.model.layers
        elif hasattr(base, "model") and hasattr(base.model, "layers"):
            layers = base.model.layers
        else:
            raise AttributeError(
                f"Не удалось найти layers в модели {type(base).__name__}"
            )

        n_layers = len(layers)
        n_heads = int(text_cfg.num_attention_heads)
        n_kv_heads = int(getattr(text_cfg, "num_key_value_heads", n_heads))
        # Всегда берём из o_proj.in_features: у Qwen3 (4096/32=128) и Gemma3 (2048/8=256) это точно head_dim
        head_dim = int(layers[0].self_attn.o_proj.in_features) // n_heads
        needs_tti = model_type in ("gemma3", "gemma3_text")

        turn_marker_id: int | None = None
        for tok_str in ("<|im_start|>", "<start_of_turn>"):
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
                turn_marker_id = tid
                break

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        return cls(
            model=model,
            tokenizer=tokenizer,
            model_type=model_type,
            layers=layers,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            needs_token_type_ids=needs_tti,
            turn_marker_id=turn_marker_id,
        )

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def set_attn_impl(self, impl: str) -> str | None:
        base = unwrap_base(self.model)
        prev = getattr(base.config, "_attn_implementation", None)
        if hasattr(base, "set_attn_implementation"):
            base.set_attn_implementation(impl)
        else:
            base.config._attn_implementation = impl
            if hasattr(base.config, "text_config"):
                base.config.text_config._attn_implementation = impl
        return prev

    def forward_pass(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: bool = False,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": False,
        }
        if output_attentions:
            kwargs["output_attentions"] = True
        if self.needs_token_type_ids:
            kwargs["token_type_ids"] = torch.zeros_like(input_ids)
        return self.model(**kwargs)

    @torch.inference_mode()
    def greedy_generate(
        self,
        prompts: list[str],
        batch_size: int = 64,
        max_new_tokens: int = 128,
    ) -> list[str]:
        self.tokenizer.padding_side = "left"
        eos_ids = getattr(self.model.generation_config, "eos_token_id", None)
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id

        preds: list[str] = []
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i : i + batch_size]
            # add_special_tokens=False критично для Gemma-3 (иначе дублируется <bos>)
            enc = self.tokenizer(
                chunk, return_tensors="pt", padding=True, add_special_tokens=False
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            in_len = enc["input_ids"].shape[1]

            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=eos_ids,
                temperature=None,
                top_p=None,
                top_k=None,
            )
            decoded = self.tokenizer.batch_decode(
                out[:, in_len:].cpu(), skip_special_tokens=True
            )
            for text in decoded:
                preds.append(nfc(text.split("\n")[0].strip()))
        return preds


def load_peft_adapter(meta: dict[str, Any], merge: bool) -> ModelAdapter:
    tokenizer = AutoTokenizer.from_pretrained(meta["model_name"], local_files_only=True)
    module = hydra.utils.instantiate(
        meta["train_cfg"].model,
        tokenizer=tokenizer,
        ckpt_path=meta["ckpt_path"],
        save_path=str(meta["test_dir"]),
        _recursive_=False,
    )
    model = module.model
    if merge:
        model = model.merge_and_unload()
    model = model.to("cuda").eval()
    adapter = ModelAdapter.from_model(model, tokenizer)
    print(
        f"[MODEL] {meta['model_name']} | type={adapter.model_type} | merged={merge} | "
        f"layers={adapter.n_layers}, heads={adapter.n_heads}, kv={adapter.n_kv_heads}, "
        f"head_dim={adapter.head_dim}, turn_marker={adapter.turn_marker_id}"
    )
    return adapter


# ============================================================================
# Сбалансированный отбор пар и автоотбор ядра голов
# ============================================================================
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
            and p["pair"] in SAME_TAGSET_PAIR_NAMES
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


def select_auto_heads(
    patching_data: dict[str, Any],
    rel_thresh: float = 0.30,
    abs_floor: float = 0.05,
    min_k: int = 2,
    max_k: int = 6,
) -> dict[str, list[tuple[int, int]]]:
    """Детерминированный отбор ядра контура из patching_results.json (без ручного подбора)."""
    tag_top = sorted(
        patching_data.get("tag_switch", {}).get("top_heads", []),
        key=lambda r: r["score_all"],
        reverse=True,
    )
    bnd_top = sorted(
        patching_data.get("boundary_same", {}).get("top_heads", []),
        key=lambda r: r["score_all"],
        reverse=True,
    )

    tag_core: list[tuple[int, int]] = []
    if tag_top:
        thr_t = max(abs_floor, rel_thresh * float(tag_top[0]["score_all"]))
        tag_core = [
            (int(r["layer"]), int(r["head"]))
            for r in tag_top
            if float(r["score_all"]) >= thr_t
        ][:max_k]
        if len(tag_core) < min_k:
            tag_core = [(int(r["layer"]), int(r["head"])) for r in tag_top[:min_k]]

    tag_set = set(tag_core)
    bnd_candidates = [
        r for r in bnd_top if (int(r["layer"]), int(r["head"])) not in tag_set
    ]
    bnd_core: list[tuple[int, int]] = []
    if bnd_candidates:
        thr_b = max(abs_floor, rel_thresh * float(bnd_candidates[0]["score_all"]))
        bnd_core = [
            (int(r["layer"]), int(r["head"]))
            for r in bnd_candidates
            if float(r["score_all"]) >= thr_b
        ][:max_k]
        if len(bnd_core) < min_k:
            bnd_core = [
                (int(r["layer"]), int(r["head"])) for r in bnd_candidates[:min_k]
            ]

    full_circuit = list(dict.fromkeys(tag_core + bnd_core))
    return {
        "tag_core": tag_core,
        "bnd_core": bnd_core,
        "full_circuit": full_circuit,
    }
