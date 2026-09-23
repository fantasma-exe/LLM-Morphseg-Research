import hashlib
import json
import os
import typing as tp
from pathlib import Path

import torch


def get_device(device_type: str) -> torch.device:
    if "cuda" == device_type and not torch.cuda.is_available():
        raise RuntimeError("Cuda is not available on your system.")

    return torch.device(device_type)


def get_datamodule_hash(
    data_files: dict[str, str],
    tokenizer_name: str,
    prompt_template: str,
    logic_version: str,
    system_prompt: str,
    reasoning_mode: str,
    data_sizes: dict,
) -> str:
    fingerprint = {
        "tokenizer": tokenizer_name,
        "template": prompt_template,
        "system_prompt": system_prompt,
        "reasoning_mode": reasoning_mode,
        "files": {},
        "logic_version": logic_version,
        "data_sizes": data_sizes,
    }

    for key, path in data_files.items():
        if path and os.path.exists(path):
            fingerprint["files"][key] = os.path.getmtime(path)

    fingerprint_str = json.dumps(fingerprint, sort_keys=True)
    return hashlib.sha256(fingerprint_str.encode()).hexdigest()[:16]


def save_run_info(run_info: dict[str, tp.Any], save_path: str) -> None:
    file_name = Path(save_path) / "run_info.json"
    with open(file_name, "w") as f:
        json.dump(run_info, f, indent=2)


def load_checkpoint_path(load_path: str, ckpt_key: str = "last_ckpt") -> str:
    file_name = Path(load_path) / "run_info.json"
    with open(file_name, "r") as f:
        info = json.load(f)

    ckpt_path = Path(info["train"][ckpt_key])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    return str(ckpt_path)


def load_json(json_path: str) -> dict:
    with open(json_path, "r") as f:
        return json.load(f)


def generate_pseudo_cot(parsed_word: str) -> str:
    parts = parsed_word.split("/")
    parsed_parts = []
    for p in parts:
        if ":" in p:
            morph, tag = p.split(":", 1)
            parsed_parts.append((morph, tag))

    roots = [m for m, t in parsed_parts if t == "ROOT"]
    prefs = [m for m, t in parsed_parts if t == "PREF"]
    suffs = [m for m, t in parsed_parts if t == "SUFF"]
    ends = [m for m, t in parsed_parts if t == "END"]
    links = [m for m, t in parsed_parts if t == "LINK"]
    posts = [m for m, t in parsed_parts if t == "POST"]
    hypns = [m for m, t in parsed_parts if t == "HYPN"]

    thinking_steps = ["Анализируем слово."]

    if ends:
        end_val = ends[0]
        end_str = f"'{end_val}'" if end_val != "[]" else "нулевое"
        step1 = f"1. Изменяем форму слова. Выделяем окончание: {end_str}."
    else:
        step1 = "1. Изменяем форму слова. Окончание отсутствует."

    if posts:
        step1 += f" Также в самом конце слова находится постфикс: '{', '.join(posts)}'."
    thinking_steps.append(step1)

    roots_str = ", ".join([f"'{r}'" for r in roots])
    if len(roots) > 1:
        step2 = f"2. Слово является сложным и содержит несколько корней: {roots_str}."
        if links:
            step2 += f" Между корнями находится соединительная гласная (:LINK): '{', '.join(links)}'."
        if hypns:
            step2 += " Части сложного слова разделены дефисом (:HYPN)."
    else:
        step2 = f"2. Подбираем однокоренные слова. Определяем корень: {roots_str if roots else 'отсутствует'}."
    thinking_steps.append(step2)

    if prefs:
        prefs_str = ", ".join([f"'{p}'" for p in prefs])
        thinking_steps.append(f"3. Выделяем приставки перед корнем: {prefs_str}.")
    else:
        thinking_steps.append("3. Приставки в слове отсутствуют.")

    if suffs:
        suffs_str = ", ".join([f"'{s}'" for s in suffs])
        thinking_steps.append(
            f"4. Выделяем суффиксы после корня (или между корнем и окончанием): {suffs_str}."
        )
    else:
        thinking_steps.append("4. Суффиксы в слове отсутствуют.")

    thinking_text = "\n".join(thinking_steps)

    target = f"<Thinking>\n{thinking_text}\n</Thinking>\n<Final Output>\n{parsed_word}\n</Final Output>"
    return target
