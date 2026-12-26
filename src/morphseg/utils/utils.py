import hashlib
import json
import os
import re
import typing as tp
from pathlib import Path

import torch


def get_device(device_type: str) -> torch.device:
    if "cuda" == device_type and not torch.cuda.is_available():
        raise RuntimeError("Cuda is not available on your system.")

    return torch.device(device_type)


def get_datamodule_hash(
    data_files: dict[str, tp.Any],
    **params: tp.Any,
) -> str:
    def _extract_file_info(spec: tp.Any) -> tp.Any:
        """Извлекает mtime и параметры для одного пути или словаря/списка."""
        if isinstance(spec, str):
            mtime = os.path.getmtime(spec) if os.path.exists(spec) else None
            return {"path": spec, "mtime": mtime}

        if isinstance(spec, dict):
            path = spec.get("path")
            mtime = os.path.getmtime(path) if (path and os.path.exists(path)) else None
            return {**spec, "mtime": mtime}

        if isinstance(spec, (list, tuple)):
            return [_extract_file_info(item) for item in spec]

        return str(spec)

    def _normalize(obj: tp.Any) -> tp.Any:
        """Приводит произвольные объекты (set, Path, DictConfig и т.д.) к JSON-типам."""
        if isinstance(obj, dict):
            return {str(k): _normalize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_normalize(v) for v in obj]
        if isinstance(obj, set):
            return sorted(_normalize(v) for v in obj)
        if isinstance(obj, (str, int, float, bool)) or obj is None:
            return obj
        return str(obj)

    fingerprint = {
        "files": {key: _extract_file_info(val) for key, val in data_files.items()},
        "params": _normalize(params),
    }

    encoded = json.dumps(fingerprint, sort_keys=True, ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.md5(encoded).hexdigest()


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


_LANG_CODE_RE = re.compile(r"^[a-z]{2,3}$")
_TAG_TOKEN_RE = re.compile(r":[A-Z]+(?:/|$)")


def _reconstruct_morph(morph: str) -> str:
    parts = []
    for seg in morph.split("/"):
        if ":" not in seg:
            return ""
        text, _ = seg.rsplit(":", 1)
        parts.append(text)
    return "".join(parts)


def parse_txt_line(line: str, default_lang: str = "") -> tuple[str, str, str]:
    """Парсит 2- или 3-колоночную строку с любыми разделителями и пробелами внутри слов."""
    if "\t" in line:
        tab_parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(tab_parts) == 3:
            return tab_parts[0], tab_parts[1], tab_parts[2]
        if len(tab_parts) == 2:
            left, right = tab_parts
            if not default_lang and " " in left:
                maybe_lang, rest = left.split(None, 1)
                if _LANG_CODE_RE.match(maybe_lang):
                    return maybe_lang, rest.strip(), right
            return default_lang, left, right

    parts = line.split()
    if len(parts) == 2:
        return default_lang, parts[0], parts[1]
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) < 2:
        raise ValueError(f"слишком мало колонок ({len(parts)}): {line!r}")

    row_lang = default_lang
    rest = parts
    if not default_lang and _LANG_CODE_RE.match(parts[0]):
        row_lang = parts[0]
        rest = parts[1:]

    for k in range(1, len(rest)):
        cand_word = " ".join(rest[:k])
        cand_morph = " ".join(rest[k:])
        rec = _reconstruct_morph(cand_morph)
        if rec and (
            rec == cand_word or rec.replace(" ", "") == cand_word.replace(" ", "")
        ):
            return row_lang, cand_word, cand_morph

    for k in range(1, len(rest)):
        if _TAG_TOKEN_RE.search(rest[k]):
            return row_lang, " ".join(rest[:k]), " ".join(rest[k:])

    raise ValueError(f"не удалось распарсить строку ({len(parts)} токенов): {line!r}")
