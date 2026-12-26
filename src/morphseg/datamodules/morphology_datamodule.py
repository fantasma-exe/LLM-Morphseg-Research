"""
LightningDataModule для SFT морфемной сегментации (Qwen3 / Gemma3).

Ожидаемые поля примера датасета:
    * ``input``     — слово для разбора;
    * ``output``    — эталонный морфемный разбор;
    * ``reasoning`` — (опционально) рассуждение для CoT-дистилляции.

Режимы reasoning:
    * ``reasoning_mode="none"``         — учим только финальному ответу;
    * ``reasoning_mode="from_dataset"`` — подмешиваем в assistant-сообщение
      поле ``reasoning`` через шаблон ``reasoning_format``.

Совместимость с transformers:
    В transformers 5.x ``apply_chat_template(tokenize=True)`` возвращает
    ``BatchEncoding`` вместо ``list[int]``. Все вызовы идут через обёртку
    ``_apply_chat_template_to_ids``, которая нормализует результат к
    плоскому ``list[int]``, чтобы код не зависел от версии библиотеки.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

import unicodedata
import hydra
import json
import pytorch_lightning as L
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizer

from morphseg.utils import dictconfig_to_dict, get_datamodule_hash, parse_txt_line

ReasoningMode = Literal["none", "from_dataset"]
PaddingSide = Literal["left", "right"]

logger = logging.getLogger(__name__)


class MorphologyDataModule(L.LightningDataModule):
    """DataModule для обучения морфемной сегментации."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        data_paths: DictConfig,
        cache_dir: str,
        prompt: DictConfig,
        train_dataloader_cfg: DictConfig,
        val_dataloader_cfg: DictConfig,
        train_collator_cfg: DictConfig,
        val_collator_cfg: DictConfig,
        data_sizes: DictConfig | None = None,
        train_sampler: DictConfig | None = None,
        reasoning_mode: ReasoningMode = "none",
        reasoning_field: str = "reasoning",
        reasoning_format: str = "{reasoning}\n</think>\n\n{answer}",
        logic_version: str = "v2",
        log_examples: bool = True,
        map_batch_size: int = 500,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(ignore=["tokenizer"])

        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.user_prompt: str = prompt.user
        self.system_prompt: str | None = prompt.system
        self.few_shot: list[dict[str, str]] = (
            [dict(item) for item in prompt.few_shot] if "few_shot" in prompt else []
        )
        self.logic_version: str = logic_version
        self.log_examples: bool = log_examples

        self.reasoning_mode: ReasoningMode = reasoning_mode
        self.reasoning_field: str = reasoning_field
        self.reasoning_format: str = reasoning_format

        self._logged_first_train: bool = False

        self.data_files: dict[str, Any] = dictconfig_to_dict(data_paths, resolve=True)
        self.train_cfg: dict[str, Any] = dictconfig_to_dict(train_dataloader_cfg)
        self.val_cfg: dict[str, Any] = dictconfig_to_dict(val_dataloader_cfg)

        # --------------------------------------------------------------
        # NEW: data_sizes — сколько примеров брать из каждого сплита.
        # None / отсутствие ключа = брать весь сплит.
        # --------------------------------------------------------------
        if data_sizes is not None:
            self.data_sizes: dict[str, int | None] = dictconfig_to_dict(data_sizes)
        else:
            self.data_sizes = {}

        _allowed = {"train", "val", "test"}
        _unknown = set(self.data_sizes) - _allowed
        if _unknown:
            raise ValueError(
                f"Unknown keys in data_sizes: {_unknown}. Allowed: {sorted(_allowed)}"
            )

        self.map_batch_size: int = int(map_batch_size)

        # --------------------------------------------------------------
        # cache_id: обязательно включаем data_sizes, иначе кэш от 74k
        # подхватится при запуске с 10k (и наоборот).
        # --------------------------------------------------------------
        self.cache_id: str = get_datamodule_hash(
            self.data_files,
            tokenizer=tokenizer.name_or_path,
            template=self.user_prompt,
            logic_version=self.logic_version,
            system_prompt=self.system_prompt or "",
            few_shot=self.few_shot,
            reasoning_mode=self.reasoning_mode,
            reasoning_field=self.reasoning_field,
            reasoning_format=self.reasoning_format,
            data_sizes=self.data_sizes,
        )

        self.cache_dir: str = os.path.join(cache_dir, self.cache_id)
        self.tags_cache_path: str = os.path.join(
            self.cache_dir, "valid_tags_by_lang.json"
        )
        self.valid_tags_by_lang: dict[str, set[str]] = {}

        self.train_sampler_cfg: DictConfig | None = train_sampler
        self.train_langs_path: str = os.path.join(self.cache_dir, "train_langs.json")
        self.train_langs: list[str] = []

        self.train_collator = hydra.utils.instantiate(
            train_collator_cfg, tokenizer=self.tokenizer
        )
        self.val_collator = hydra.utils.instantiate(
            val_collator_cfg, tokenizer=self.tokenizer
        )

    # ================================================================== #
    #                       ТОКЕНИЗАТОР: ОБЁРТКИ                         #
    # ================================================================== #
    @staticmethod
    def _sort_by_input_length(ds: Dataset) -> Dataset:
        """Сортирует датасет по длине input_ids (по возрастанию) для минимизации паддинга."""
        lengths = [len(ids) for ids in ds["input_ids"]]
        order = sorted(range(len(lengths)), key=lengths.__getitem__)
        return ds.select(order)

    @staticmethod
    def _extract_tags_from_outputs(outputs: list[str]) -> set[str]:
        tags: set[str] = set()
        for out in outputs:
            for part in out.split("/"):
                if ":" in part:
                    _, tag = part.rsplit(":", 1)
                    tag = tag.strip()
                    if tag:
                        tags.add(tag)
        return tags

    @staticmethod
    def _to_id_list(encoded: Any) -> list[int]:
        """Приводит вывод ``apply_chat_template`` / ``tokenizer`` к ``list[int]``.

        Поддерживает:
            * ``list[int]`` — обычный случай (transformers 4.x c return_dict=False);
            * ``BatchEncoding`` / ``ModelOutput`` — берём ``.input_ids``;
            * ``dict`` — берём ``["input_ids"]``;
            * ``torch.Tensor`` / ``numpy.ndarray`` — через ``.tolist()``;
            * batch-форму (список списков) — разворачиваем внешнее измерение.
        """
        if hasattr(encoded, "input_ids"):
            encoded = encoded.input_ids  # type: ignore[union-attr]
        elif isinstance(encoded, dict):
            encoded = encoded["input_ids"]
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if isinstance(encoded, list) and encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        return [int(x) for x in encoded]

    def _apply_chat_template_to_ids(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> list[int]:
        """Обёртка над ``apply_chat_template``, всегда возвращает ``list[int]``.

        Все аргументы (``add_generation_prompt``, ``enable_thinking`` и т.д.)
        прокидываются как есть. ``tokenize=True`` и ``return_dict=False``
        выставляются принудительно.
        """
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            **kwargs,
        )
        return self._to_id_list(encoded)

    # ================================================================== #
    #                     ФОРМИРОВАНИЕ СООБЩЕНИЙ                         #
    # ================================================================== #

    def _format_prompt(self, word: str, lang: str = "") -> str:
        """Безопасное форматирование: подставляет только те поля, которые есть в шаблоне."""
        spaced_word = " ".join(list(word))
        # Python str.format проигнорирует лишние kwargs, которых нет в строке шаблона!
        return self.user_prompt.format(
            word=word,
            lang=lang,
            spaced_word=spaced_word,
        )

    def _build_user_content(self, example: dict[str, Any]) -> str:
        """Собирает содержимое user-сообщения: шаблон + слово (+ язык / буквы)."""
        word = example["input"].strip()
        lang = example.get("lang", "").strip()
        return self._format_prompt(word=word, lang=lang)

    def _build_assistant_content(self, example: dict[str, Any]) -> str:
        """Собирает содержимое assistant-сообщения.

        Если включён ``reasoning_mode="from_dataset"`` и в примере есть
        непустое поле ``reasoning``, оно подставляется в ``reasoning_format``
        вместе с финальным ответом. Иначе возвращается только ответ.
        """
        answer: str = example["output"].strip()

        if self.reasoning_mode == "none":
            return answer

        reasoning = (example.get(self.reasoning_field) or "").strip()
        if not reasoning:
            return answer

        return self.reasoning_format.format(reasoning=reasoning, answer=answer)

    def _build_messages(
        self,
        example: dict[str, Any],
        with_assistant: bool,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        example_lang: str = example.get("lang", "").strip()

        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        for shot in self.few_shot:
            shot_lang = shot.get("lang", example_lang)
            messages.append(
                {
                    "role": "user",
                    "content": self._format_prompt(word=shot["word"], lang=shot_lang),
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": shot["answer"],
                }
            )

        messages.append({"role": "user", "content": self._build_user_content(example)})

        if with_assistant:
            messages.append(
                {
                    "role": "assistant",
                    "content": self._build_assistant_content(example),
                }
            )

        return messages

    # ================================================================== #
    #                          ТОКЕНИЗАЦИЯ                               #
    # ================================================================== #

    def _tokenize_train(self, examples: dict[str, list]) -> dict[str, list]:
        """Токенизация для обучения (SFT), батчированная версия.

        Лосс считается только на реплике ассистента: промпт маскируется -100.
        Принимает словарь списков (batched=True), возвращает словарь списков.
        """
        batch_size = len(examples["input"])
        input_ids_batch: list[list[int]] = []
        labels_batch: list[list[int]] = []
        attention_mask_batch: list[list[int]] = []

        # 16k токенов на пример — это уже заведомо баг шаблона/токенизатора.
        MAX_SEQ_LEN_SANITY = 16384

        for i in range(batch_size):
            example = {key: values[i] for key, values in examples.items()}
            messages = self._build_messages(example, with_assistant=True)

            if not self._logged_first_train:
                logger.info("[_tokenize_train] первый пример, messages=%r", messages)
                self._logged_first_train = True

            prompt_ids = self._apply_chat_template_to_ids(
                messages[:-1],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_ids = self._apply_chat_template_to_ids(
                messages,
                add_generation_prompt=False,
                enable_thinking=False,
            )

            # --------------------------------------------------------------
            #                  SANITY-CHECK: длина
            # --------------------------------------------------------------
            if len(full_ids) > MAX_SEQ_LEN_SANITY:
                raise ValueError(
                    f"full_ids length {len(full_ids)} > {MAX_SEQ_LEN_SANITY}. "
                    f"Похоже, шаблон чата или токенизатор сломаны. "
                    f"input={example.get('input', '')[:120]!r}, "
                    f"output={example.get('output', '')[:120]!r}, "
                    f"tail of decoded: "
                    f"{self.tokenizer.decode(full_ids[-20:], skip_special_tokens=False)!r}"
                )

            # --------------------------------------------------------------
            #                       ЗАЩИТНЫЕ ПРОВЕРКИ
            # --------------------------------------------------------------
            if not prompt_ids:
                raise ValueError(
                    "prompt_ids пуст. Проверьте шаблон чата и содержимое messages. "
                    f"messages={messages!r}"
                )
            if not full_ids:
                raise ValueError(
                    "full_ids пуст. Проверьте шаблон чата и содержимое messages. "
                    f"messages={messages!r}"
                )

            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError(
                    "prompt_ids не является префиксом full_ids. "
                    f"len(prompt_ids)={len(prompt_ids)}, len(full_ids)={len(full_ids)}. "
                    f"Хвост prompt_ids: {prompt_ids[-5:]!r}. "
                    f"Соответствующий кусок full_ids: "
                    f"{full_ids[max(0, len(prompt_ids) - 5) : len(prompt_ids)]!r}. "
                    "Скорее всего, шаблон чата содержит переменную часть "
                    "(дата, счётчик, случайность)."
                )

            if len(full_ids) <= len(prompt_ids):
                raise ValueError(
                    f"len(full_ids)={len(full_ids)} <= len(prompt_ids)={len(prompt_ids)}. "
                    "Похоже, assistant-сообщение пустое. "
                    f"messages={messages!r}"
                )

            prompt_len: int = len(prompt_ids)
            labels: list[int] = [-100] * prompt_len + full_ids[prompt_len:]

            if all(lbl == -100 for lbl in labels):
                raise ValueError(
                    "Все labels == -100. Нет ни одного supervised-токена. "
                    f"messages={messages!r}"
                )

            # full_ids уже свежий list, копия не нужна.
            input_ids_batch.append(full_ids)
            labels_batch.append(labels)
            attention_mask_batch.append([1] * len(full_ids))

        return {
            "input_ids": input_ids_batch,
            "labels": labels_batch,
            "attention_mask": attention_mask_batch,
        }

    def _tokenize_validation(self, examples: dict[str, list]) -> dict[str, list]:
        """Токенизация для генерационной валидации (только промпт), батчированная."""
        batch_size = len(examples["input"])
        input_ids_batch: list[list[int]] = []
        attention_mask_batch: list[list[int]] = []
        targets_batch: list[str] = []
        words_batch: list[str] = []
        langs_batch: list[str] = []

        for i in range(batch_size):
            example = {key: values[i] for key, values in examples.items()}
            messages = self._build_messages(example, with_assistant=False)

            prompt_ids = self._apply_chat_template_to_ids(
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            if not prompt_ids:
                raise ValueError(
                    "prompt_ids пуст на валидации. Проверьте шаблон чата. "
                    f"messages={messages!r}"
                )

            input_ids_batch.append(list(prompt_ids))
            attention_mask_batch.append([1] * len(prompt_ids))
            targets_batch.append(example["output"].strip())
            words_batch.append(example["input"].strip())
            langs_batch.append((example.get("lang") or "default").strip())

        return {
            "input_ids": input_ids_batch,
            "attention_mask": attention_mask_batch,
            "target": targets_batch,
            "word": words_batch,
            "lang": langs_batch,
        }

    # ================================================================== #
    #                       РУЧНАЯ ТОКЕНИЗАЦИЯ                           #
    # ================================================================== #

    def _tokenize_dataset_manual(
        self,
        hf_dataset: Any,
        tokenize_fn: Callable[[dict[str, list]], dict[str, list]],
        desc: str,
        batch_size: int,
    ) -> Dataset:
        """Ручная токенизация датасета без ``datasets.map``.

        Обходит fingerprint-механизм ``datasets`` (который через ``dill``
        сериализует bound-метод и может зависать на Python 3.13 +
        Rust-токенизаторах с большим словарём).

        Args:
            hf_dataset: сырой HF-датасет.
            tokenize_fn: функция токенизации, принимает и возвращает
                словарь списков (batched-режим).
            desc: человекочитаемое описание для логов.
            batch_size: размер батча для обработки.

        Returns:
            Новый ``Dataset`` с колонками, которые вернула ``tokenize_fn``.
        """
        import time

        n = len(hf_dataset)
        if n == 0:
            raise ValueError(f"[{desc}] empty dataset, cannot tokenize.")

        logger.info(
            "[%s] manual tokenization started: n=%d, batch_size=%d, RSS=%.2f GB",
            desc,
            n,
            batch_size,
            self._rss_gb(),
        )

        # Определяем колонки результата по первому батчу.
        first_batch_slice = hf_dataset[0 : min(batch_size, n)]
        first_result = tokenize_fn(first_batch_slice)
        if not isinstance(first_result, dict):
            raise TypeError(
                f"[{desc}] tokenize_fn must return dict, got {type(first_result).__name__}"
            )

        result_keys: list[str] = list(first_result.keys())
        accum: dict[str, list[Any]] = {k: list(v) for k, v in first_result.items()}

        logger.info(
            "[%s] result keys=%s, first batch size=%d",
            desc,
            result_keys,
            len(first_result[result_keys[0]]),
        )

        t0 = time.perf_counter()
        last_log = t0
        processed = len(first_result[result_keys[0]])

        for start in range(batch_size, n, batch_size):
            end = min(start + batch_size, n)
            batch_slice = hf_dataset[start:end]
            batch_result = tokenize_fn(batch_slice)

            if set(batch_result.keys()) != set(result_keys):
                raise ValueError(
                    f"[{desc}] batch at offset {start} returned different keys: "
                    f"{set(batch_result.keys())} vs {set(result_keys)}"
                )

            for k in result_keys:
                accum[k].extend(batch_result[k])

            processed += len(batch_result[result_keys[0]])

            # Логируем раз в ~5 секунд, чтобы не спамить.
            now = time.perf_counter()
            if now - last_log >= 5.0:
                elapsed = now - t0
                rate = processed / elapsed if elapsed > 0 else 0.0
                eta = (n - processed) / rate if rate > 0 else float("inf")
                logger.info(
                    "[%s] progress %d/%d (%.1f%%) | %.1f ex/s | "
                    "elapsed=%.1fs | ETA=%.1fs | RSS=%.2f GB",
                    desc,
                    processed,
                    n,
                    100.0 * processed / n,
                    rate,
                    elapsed,
                    eta,
                    self._rss_gb(),
                )
                last_log = now

        elapsed = time.perf_counter() - t0
        logger.info(
            "[%s] tokenization loop done in %.2f sec (n=%d, %.1f ex/s). RSS=%.2f GB",
            desc,
            elapsed,
            processed,
            processed / elapsed if elapsed > 0 else 0.0,
            self._rss_gb(),
        )

        # ------------------------------------------------------------------
        # Сборка Dataset
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        logger.info("[%s] building Dataset.from_dict...", desc)
        ds = Dataset.from_dict(accum)
        logger.info(
            "[%s] Dataset.from_dict done in %.2f sec, n=%d, features=%s",
            desc,
            time.perf_counter() - t0,
            len(ds),
            ds.features,
        )
        return ds

    # ================================================================== #
    #                       ПОДГОТОВКА ДАННЫХ                            #
    # ================================================================== #

    @staticmethod
    def _load_txt_split(path: str, lang: str = "") -> Dataset:
        """Загружает .txt со строками вида ``input<TAB>output`` и проставляет lang."""
        inputs: list[str] = []
        outputs: list[str] = []
        langs: list[str] = []

        with open(path, encoding="utf-8") as f:
            for lineno, raw in enumerate(f, 1):
                line = raw.strip()
                if not line or line.lstrip().startswith("#"):
                    continue

                row_lang, word, morph = parse_txt_line(line, default_lang=lang)
                word = unicodedata.normalize("NFC", word.strip())
                morph = unicodedata.normalize("NFC", morph.strip())
                if not word or not morph:
                    raise ValueError(
                        f"[{path}:{lineno}] пустое поле input/output: {line!r}"
                    )

                inputs.append(word)
                outputs.append(morph)
                langs.append(row_lang)

        logger.info(
            "[DATA] loaded txt split: %s (n=%d, unique_langs=%d)",
            path,
            len(inputs),
            len(set(langs)),
        )
        return Dataset.from_dict({"input": inputs, "output": outputs, "lang": langs})

    def _load_single_source(
        self, spec: str | dict[str, Any], split_name: str
    ) -> Dataset:
        """Загружает один источник данных (из строки-пути или словаря с параметрами).

        Поддерживаемые ключи в spec (если dict):
            * path (str)               — путь к файлу (.txt / .json / .jsonl)
            * lang (str, default="")   — тег языка для подстановки в {lang}
            * max_samples (int | None) — ограничить число примеров (для replay buffer)
            * upsample (int, default=1)— во сколько раз повторить датасет
            * seed (int, default=42)   — сид для перемешивания при max_samples
        """
        from datasets import concatenate_datasets

        if isinstance(spec, str):
            path = spec
            lang = ""
            max_samples = None
            upsample = 1
            seed = 42
        elif isinstance(spec, dict):
            path = spec["path"]
            lang = str(spec.get("lang", ""))
            max_samples = spec.get("max_samples", None)
            upsample = int(spec.get("upsample", 1))
            seed = int(spec.get("seed", 42))
        else:
            raise TypeError(f"[DATA] Unsupported data_paths spec type: {type(spec)}")

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"[DATA] split '{split_name}': file not found: {path}"
            )

        lower = path.lower()
        if lower.endswith((".jsonl", ".json")):
            ds = load_dataset("json", data_files=path, split="train")
            if "lang" not in ds.column_names:
                ds = ds.add_column("lang", [lang] * len(ds))
        elif lower.endswith(".txt") or "." not in os.path.basename(lower):
            ds = self._load_txt_split(path, lang=lang)
        else:
            raise ValueError(
                f"[DATA] split '{split_name}': file not json or text: {path}"
            )

        if split_name == "train":
            for row_lang, out in zip(ds["lang"], ds["output"]):
                norm_lang = (row_lang or "default").strip() or "default"
                tags = self._extract_tags_from_outputs([out])
                self.valid_tags_by_lang.setdefault(norm_lang, set()).update(tags)

            logger.info(
                "[DATA] collected tags from %s for %d langs",
                path,
                len(self.valid_tags_by_lang),
            )

        # 1. Subsampling (например, берем 2000 примеров из source языка для replay)
        if max_samples is not None:
            max_samples = int(max_samples)
            if max_samples < len(ds):
                logger.info(
                    "[DATA] '%s' (%s): subsampling %d -> %d examples",
                    split_name,
                    path,
                    len(ds),
                    max_samples,
                )
                ds = ds.shuffle(seed=seed).select(range(max_samples))

        # 2. Upsampling (повторяем малый язык N раз)
        if upsample > 1:
            logger.info(
                "[DATA] '%s' (%s): upsampling x%d (%d -> %d examples)",
                split_name,
                path,
                upsample,
                len(ds),
                len(ds) * upsample,
            )
            ds = concatenate_datasets([ds] * upsample)

        return ds

    def _load_raw_dataset(self, data_files: dict[str, Any]) -> DatasetDict:
        """Загружает сырой датасет. Поддерживает как одиночные пути, так и списки миксов."""
        from datasets import concatenate_datasets

        splits: dict[str, Dataset] = {}

        for split_name, spec in data_files.items():
            if spec is None:
                continue

            if isinstance(spec, list):
                # Если передан список источников — загружаем каждый и конкатенируем
                datasets_list = [
                    self._load_single_source(item, split_name) for item in spec
                ]
                combined = concatenate_datasets(datasets_list)
                # Перемешиваем объединенный сплит (особенно важно для train микса)
                if split_name == "train":
                    combined = combined.shuffle(seed=42)
                logger.info(
                    "[DATA] split '%s': combined %d sources -> total %d examples",
                    split_name,
                    len(datasets_list),
                    len(combined),
                )
                splits[split_name] = combined
            else:
                splits[split_name] = self._load_single_source(spec, split_name)

        return DatasetDict(splits)  # type: ignore

    def _subset(self, dataset: Any, split_name: str) -> Any:
        """Возвращает подвыборку датасета согласно self.data_sizes."""
        size = self.data_sizes.get(split_name)
        if size is None:
            return dataset

        size = int(size)
        if size <= 0:
            raise ValueError(f"data_sizes['{split_name}'] must be positive, got {size}")

        n_total = len(dataset)
        if size >= n_total:
            logger.info(
                "[DATA] data_sizes['%s']=%d >= len=%d; using full split.",
                split_name,
                size,
                n_total,
            )
            return dataset

        logger.info(
            "[DATA] subsetting %s: %d -> %d examples.",
            split_name,
            n_total,
            size,
        )
        return dataset.select(range(size))

    @staticmethod
    def _rss_gb() -> float:
        """Текущий RSS процесса в гигабайтах (или -1, если psutil нет)."""
        try:
            import psutil

            return psutil.Process(os.getpid()).memory_info().rss / 1e9
        except Exception:
            return -1.0

    def prepare_data(self) -> None:
        """Токенизирует и кэширует датасет. Вызывается один раз.

        Использует ручную токенизацию без ``datasets.map`` — обходит
        fingerprint-механизм ``datasets``, который через ``dill`` может
        зависать на Python 3.13 + Rust-токенизаторах с большим словарём.
        """
        import time

        t_start = time.perf_counter()
        logger.info("[DATA] prepare_data() started. cache_dir=%s", self.cache_dir)
        logger.info("[DATA] RSS at start: %.2f GB", self._rss_gb())

        if (
            os.path.exists(self.cache_dir)
            and os.path.exists(self.tags_cache_path)
            and os.path.exists(self.train_langs_path)
        ):
            logger.info(
                "[DATA] cache dir exists: %s — skip tokenization.", self.cache_dir
            )
            return

        logger.warning(
            "[DATA] cache dir doesn't exist: %s — will tokenize.", self.cache_dir
        )

        # ------------------------------------------------------------------
        # 1. Загрузка сырого датасета
        # ------------------------------------------------------------------
        logger.info("[DATA] loading raw dataset from %r", self.data_files)
        t0 = time.perf_counter()
        raw_dataset = self._load_raw_dataset(self.data_files)
        logger.info(
            "[DATA] load_dataset finished in %.2f sec. splits=%s. RSS=%.2f GB",
            time.perf_counter() - t0,
            list(raw_dataset.keys()),
            self._rss_gb(),
        )

        # ------------------------------------------------------------------
        # 1b. Подвыборки согласно data_sizes
        # ------------------------------------------------------------------
        train_raw = self._subset(raw_dataset["train"], "train")
        val_raw = self._subset(raw_dataset["val"], "val")

        logger.info(
            "[DATA] effective sizes: train=%d, val=%d. RSS=%.2f GB",
            len(train_raw),
            len(val_raw),
            self._rss_gb(),
        )

        # ------------------------------------------------------------------
        # 2. Токенизация train
        # ------------------------------------------------------------------
        train_dataset = self._tokenize_dataset_manual(
            train_raw,
            self._tokenize_train,
            desc="train",
            batch_size=self.map_batch_size,
        )
        logger.info(
            "[DATA] train tokenized (n=%d). RSS=%.2f GB",
            len(train_dataset),
            self._rss_gb(),
        )

        # ------------------------------------------------------------------
        # 3. Токенизация val_loss
        # ------------------------------------------------------------------
        val_loss_dataset = self._tokenize_dataset_manual(
            val_raw,
            self._tokenize_train,
            desc="val_loss",
            batch_size=self.map_batch_size,
        )
        logger.info(
            "[DATA] val_loss tokenized (n=%d). RSS=%.2f GB",
            len(val_loss_dataset),
            self._rss_gb(),
        )

        # ------------------------------------------------------------------
        # 4. Токенизация val_gen
        # ------------------------------------------------------------------
        val_gen_dataset = self._tokenize_dataset_manual(
            val_raw,
            self._tokenize_validation,
            desc="val_gen",
            batch_size=self.map_batch_size,
        )
        logger.info(
            "[DATA] val_gen tokenized (n=%d). RSS=%.2f GB",
            len(val_gen_dataset),
            self._rss_gb(),
        )

        splits_to_save = {
            "train": train_dataset,
            "val_loss": val_loss_dataset,
            "val_gen": val_gen_dataset,
        }

        if "test" in raw_dataset:
            test_raw = self._subset(raw_dataset["test"], "test")
            test_gen_dataset = self._tokenize_dataset_manual(
                test_raw,
                self._tokenize_validation,
                desc="test_gen",
                batch_size=self.map_batch_size,
            )
            splits_to_save["test_gen"] = test_gen_dataset
            logger.info(
                "[DATA] test_gen tokenized (n=%d). RSS=%.2f GB",
                len(test_gen_dataset),
                self._rss_gb(),
            )

        # ------------------------------------------------------------------
        # 5. Сохранение на диск
        # ------------------------------------------------------------------
        tokenized_dataset = DatasetDict(splits_to_save)  # type: ignore

        logger.info(
            "[DATA] saving tokenized dataset to %s ... RSS=%.2f GB",
            self.cache_dir,
            self._rss_gb(),
        )
        t0 = time.perf_counter()
        tokenized_dataset.save_to_disk(self.cache_dir)
        logger.info(
            "[DATA] save_to_disk finished in %.2f sec. RSS=%.2f GB",
            time.perf_counter() - t0,
            self._rss_gb(),
        )

        with open(self.train_langs_path, "w", encoding="utf-8") as f:
            json.dump(list(train_raw["lang"]), f, ensure_ascii=False)

        with open(self.tags_cache_path, "w", encoding="utf-8") as f:
            json.dump(
                {k: sorted(v) for k, v in self.valid_tags_by_lang.items()},
                f,
                ensure_ascii=False,
                indent=2,
            )
        logger.info("[DATA] saved valid_tags_by_lang to %s", self.tags_cache_path)

        logger.info(
            "[DATA] prepare_data() done in %.2f sec total.",
            time.perf_counter() - t_start,
        )

    def setup(self, stage: str | None = None) -> None:
        tokenized_dataset = load_from_disk(self.cache_dir)

        if os.path.exists(self.tags_cache_path):
            with open(self.tags_cache_path, encoding="utf-8") as f:
                raw_tags = json.load(f)
            if isinstance(raw_tags, dict):
                self.valid_tags_by_lang = {k: set(v) for k, v in raw_tags.items()}

        if stage in ("fit", None):
            if os.path.exists(self.train_langs_path):
                with open(self.train_langs_path, encoding="utf-8") as f:
                    self.train_langs = json.load(f)

            self.train_ds = tokenized_dataset["train"]
            self.val_loss_ds = tokenized_dataset["val_loss"]
            self.val_gen_ds = self._sort_by_input_length(tokenized_dataset["val_gen"])  # type:ignore

            if self.log_examples:
                self._log_example("train", self.train_ds[0])
                self._log_example("val_gen", self.val_gen_ds[0])

        if stage in ("test", "predict", None):
            test_split = (
                tokenized_dataset["test_gen"]
                if "test_gen" in tokenized_dataset
                else tokenized_dataset["val_gen"]
            )
            self.test_ds = self._sort_by_input_length(test_split)  # type:ignore

            if self.log_examples:
                self._log_example("test", self.test_ds[0])

    # ================================================================== #
    #                         DATALOADERS                                #
    # ================================================================== #

    def _make_loader(
        self,
        dataset: Any,
        collator: Any,
        padding_side: PaddingSide,
        cfg: dict[str, Any],
    ) -> DataLoader:
        """Фабрика DataLoader'ов: единая точка настройки collate_fn."""
        return DataLoader(
            dataset,
            collate_fn=partial(
                collate_fn,
                tokenizer=self.tokenizer,
                collator=collator,
                padding_side=padding_side,
            ),
            **cfg,
        )

    def train_dataloader(self) -> DataLoader:
        cfg = dict(self.train_cfg)
        logger.info(f"[SAMPLER] {self.train_sampler_cfg}")
        if self.train_sampler_cfg is not None:
            if not self.train_langs:
                raise RuntimeError(
                    f"train_sampler_cfg is set, but {self.train_langs_path} not found. "
                    "Clear cache or re-run prepare_data()."
                )
            sampler = hydra.utils.instantiate(
                self.train_sampler_cfg,
                langs=self.train_langs,
            )
            cfg["shuffle"] = False
            cfg["sampler"] = sampler

        return self._make_loader(
            self.train_ds,
            self.train_collator,
            padding_side="right",
            cfg=cfg,
        )

    def val_dataloader(self) -> list[DataLoader]:
        """Два валидационных лоадера: [loss, gen]."""
        loss_dl = self._make_loader(
            self.val_loss_ds,
            self.train_collator,
            padding_side="right",
            cfg={
                **self.val_cfg,
                "batch_size": min(4, self.val_cfg.get("batch_size", 4)),
            },
        )
        gen_dl = self._make_loader(
            self.val_gen_ds,
            self.val_collator,
            padding_side="left",
            cfg=self.val_cfg,
        )
        return [loss_dl, gen_dl]

    def test_dataloader(self) -> DataLoader:
        return self._make_loader(
            self.test_ds,
            self.val_collator,
            padding_side="left",
            cfg=self.val_cfg,
        )

    # ================================================================== #
    #                            ЛОГИРОВАНИЕ                             #
    # ================================================================== #

    def _log_example(
        self,
        name: str,
        example: dict[str, Any],
        max_chars: int = 2000,
    ) -> None:
        """Печатает один токенизированный пример для отладки.

        Для train / val_loss: показывает полный текст и ту часть, где
        labels != -100 (то есть на чём реально считается лосс).
        Для val_gen / test: показывает промпт и эталонный target.

        Args:
            name: человекочитаемое имя сплита для лога.
            example: один элемент датасета после токенизации.
            max_chars: обрезать длинные тексты, чтобы не засорять лог.
        """
        # На случай, если из датасета прилетит BatchEncoding/тензор —
        # нормализуем так же, как в _tokenize_train.
        input_ids: list[int] = self._to_id_list(example["input_ids"])
        labels: list[int] | None = example.get("labels")

        # Декодируем БЕЗ удаления спецтокенов — иначе не увидим ChatML-обёртку.
        full_text = self.tokenizer.decode(input_ids, skip_special_tokens=False)
        if len(full_text) > max_chars:
            full_text = (
                full_text[:max_chars] + f"... [truncated, total {len(full_text)} chars]"  # type: ignore
            )

        logger.info("=" * 80)
        logger.info(f"[{name}] len(input_ids) = {len(input_ids)}")
        logger.info(f"[{name}] FULL TEXT:\n{full_text}")

        if labels is not None:
            labels_list = (
                self._to_id_list(labels) if not isinstance(labels, list) else labels
            )
            sup_start = next(
                (i for i, lbl in enumerate(labels_list) if lbl != -100),
                len(labels_list),
            )
            supervised_ids = input_ids[sup_start:]
            supervised_text = self.tokenizer.decode(
                supervised_ids, skip_special_tokens=False
            )
            if len(supervised_text) > max_chars:
                supervised_text = supervised_text[:max_chars] + "... [truncated]"  # type: ignore

            logger.info(
                f"[{name}] SUPERVISED PART (labels != -100), "
                f"len = {len(supervised_ids)}:\n{supervised_text}"
            )

        if "target" in example:
            logger.info(f"[{name}] TARGET: {example['target']}")
        if "word" in example:
            logger.info(f"[{name}] WORD: {example['word']}")

        logger.info("=" * 80)


# ====================================================================== #
#                            COLLATE FN                                  #
# ====================================================================== #


def collate_fn(
    batch: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizer,
    collator: Any,
    padding_side: PaddingSide,
) -> dict[str, Any]:
    """Ставит сторону паддинга токенизатору и вызывает реальный коллатор."""
    tokenizer.padding_side = padding_side
    return collator(batch)
