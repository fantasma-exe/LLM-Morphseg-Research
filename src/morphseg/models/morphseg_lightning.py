import copy
import gc
import json
import logging
import os
import unicodedata
import typing as tp

import hydra
import pytorch_lightning as L
import torch
from omegaconf import DictConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.optim import Optimizer
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    PreTrainedTokenizer,
)

from morphseg.utils import MorphemeMetrics, dictconfig_to_dict

logger = logging.getLogger(__name__)


class MorphSegModule(L.LightningModule):
    # =========================================================================
    # 1. INITIALIZATION AND STATE MANAGEMENT
    # =========================================================================

    def __init__(
        self,
        model_cfg: DictConfig,
        log_cfg: DictConfig,
        lora_cfg: DictConfig,
        generation: DictConfig,
        tokenizer: PreTrainedTokenizer,
        quantization_cfg: DictConfig | None = None,
        optimizer_cfg: DictConfig | None = None,
        scheduler_cfg: DictConfig | None = None,
        scheduler_settings: DictConfig | None = None,
        ckpt_path: str | None = None,
        save_path: str | None = None,
    ) -> None:
        super().__init__()
        self.strict_loading = False

        self.model_cfg = copy.deepcopy(model_cfg)
        self.log_cfg = log_cfg
        self.lora_cfg = dictconfig_to_dict(lora_cfg)
        self.gen_cfg = generation
        self.optimizer_cfg = optimizer_cfg
        self.scheduler_cfg = scheduler_cfg
        self.scheduler_settings = scheduler_settings
        self.training_step_cnt = 0
        self.save_path = save_path if save_path else ""

        dtype_map = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.model_cfg.torch_dtype, torch.float32)

        bnb_cfg = None
        if quantization_cfg is not None and quantization_cfg.get(
            "use_quantization", False
        ):
            quant_kwargs = dictconfig_to_dict(quantization_cfg)
            quant_kwargs.pop("use_quantization", None)

            if "bnb_4bit_compute_dtype" in quant_kwargs:
                quant_kwargs["bnb_4bit_compute_dtype"] = dtype_map[
                    quant_kwargs["bnb_4bit_compute_dtype"]
                ]

            bnb_cfg = BitsAndBytesConfig(**quant_kwargs)

        attn_impl = self.model_cfg.get("attn_implementation", "sdpa")
        hf_cfg = AutoConfig.from_pretrained(
            self.model_cfg.model_name,
            trust_remote_code=self.model_cfg.trust_remote_code,
            local_files_only=True,
        )
        model_type = getattr(hf_cfg, "model_type", "")
        self._needs_token_type_ids = model_type in ("gemma3", "gemma3_text")

        if model_type == "gemma3":
            from transformers import Gemma3ForConditionalGeneration

            model_cls = Gemma3ForConditionalGeneration
        else:
            model_cls = AutoModelForCausalLM

        self.model, loading_info = model_cls.from_pretrained(
            pretrained_model_name_or_path=self.model_cfg.model_name,
            quantization_config=bnb_cfg,
            trust_remote_code=self.model_cfg.trust_remote_code,
            dtype=torch_dtype,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation=attn_impl,
            output_loading_info=True,
        )  # type: ignore
        missing_keys = sorted(
            k for k in loading_info.get("missing_keys", []) if k != "lm_head.weight"
        )
        if missing_keys:
            raise RuntimeError(
                f"При загрузке {self.model_cfg.model_name} ({model_cls.__name__}) "
                f"не загрузились {len(missing_keys)} весов: {missing_keys[:10]}"
            )

        if bnb_cfg is not None:
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=self.model_cfg.get(
                    "use_grad_checkpointing", True
                ),
            )

        lora = LoraConfig(**self.lora_cfg)
        self.model = get_peft_model(self.model, lora)

        if bnb_cfg is None and self.model_cfg.get("use_grad_checkpointing", True):
            self.model.config.use_cache = False  # type: ignore
            if hasattr(self.model.config, "text_config"):
                self.model.config.text_config.use_cache = False  # type: ignore
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}  # type: ignore
            )
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()  # type: ignore
        logger.info(
            "[MODEL] gradient_checkpointing=%s, use_cache=%s",
            getattr(self.model, "is_gradient_checkpointing", False),
            getattr(self.model.config, "use_cache", None),
        )

        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = ckpt["state_dict"]
            missing, unexpected = self.load_state_dict(sd, strict=False)
            loaded = len(sd) - len(unexpected)
            logger.info(
                "Loaded ckpt %s: loaded=%d, missing=%d, unexpected=%d. Unexpected (first 20): %s",
                ckpt_path,
                loaded,
                len(missing),
                len(unexpected),
                unexpected[:20],
            )
            if loaded == 0:
                raise RuntimeError(
                    f"Из чекпоинта {ckpt_path} не загрузилось ни одного веса! "
                    f"Проверь совпадение ключей state_dict."
                )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        self.tokenizer = tokenizer
        self.validation_step_outputs: list[dict[str, tp.Any]] = []
        self.test_step_outputs: list[dict[str, tp.Any]] = []

    def forward(self, input_ids, attention_mask, labels=None) -> tp.Any:
        kwargs: dict[str, tp.Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if self._needs_token_type_ids:
            kwargs["token_type_ids"] = torch.zeros_like(input_ids)
        return self.model(**kwargs)

    def on_load_checkpoint(self, checkpoint: dict[str, tp.Any]) -> None:
        sd = checkpoint["state_dict"]
        checkpoint["state_dict"] = {
            k: v
            for k, v in sd.items()
            if not (
                k.endswith(
                    (".absmax", ".quant_map", ".nested_absmax", ".nested_quant_map")
                )
                or ".quant_state." in k
            )
        }

    def on_save_checkpoint(self, checkpoint: dict[str, tp.Any]) -> None:
        trainable_keys = {
            name for name, param in self.named_parameters() if param.requires_grad
        }
        checkpoint["state_dict"] = {
            k: v for k, v in checkpoint["state_dict"].items() if k in trainable_keys
        }

    def _build_gen_kwargs(
        self,
        section: tp.Literal["base", "retry"],
    ) -> dict[str, tp.Any]:
        """Собирает kwargs для HF `generate()` из self.gen_cfg[section]."""
        cfg = self.gen_cfg[section]

        # Если у модели несколько eos токенов (например, <|im_end|> и <|endoftext|>),
        # берем их из конфига модели, иначе фоллбэк на токенизатор
        model_eos = getattr(self.model.generation_config, "eos_token_id", None)
        eos_token_id = (
            model_eos if model_eos is not None else self.tokenizer.eos_token_id
        )

        kwargs: dict[str, tp.Any] = {
            "max_new_tokens": cfg.max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": eos_token_id,
            "num_beams": cfg.num_beams,
            "do_sample": cfg.do_sample,
            "use_cache": True,
        }

        if cfg.do_sample:
            kwargs["temperature"] = cfg.temperature_start
            kwargs["top_p"] = cfg.top_p
            kwargs["top_k"] = cfg.top_k
            if "min_p" in cfg:
                kwargs["min_p"] = cfg.min_p
        else:
            kwargs["temperature"] = None
            kwargs["top_p"] = None
            kwargs["top_k"] = None

        if "repetition_penalty" in cfg:
            kwargs["repetition_penalty"] = cfg.repetition_penalty

        return kwargs

    # =========================================================================
    # 2. TRAINING AND OPTIMIZATION
    # =========================================================================

    def training_step(self, batch, batch_idx) -> tp.Any:
        self.training_step_cnt += 1
        outputs = self(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        loss = outputs.loss
        self.log(
            "train/loss",
            loss.detach(),
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=batch["input_ids"].size(0),
        )
        self._log_memory("train")

        # if self.training_step_cnt % self.model_cfg.clean_memory_every_nsteps == 0:
        #     gc.collect()
        #     torch.cuda.empty_cache()

        return loss

    def on_before_optimizer_step(self, optimizer: Optimizer) -> None:
        trainable_grad_norm = [
            p.grad.detach().norm(2) for p in self.parameters() if p.grad is not None
        ]
        if trainable_grad_norm:
            total_norm = torch.norm(torch.stack(trainable_grad_norm), 2)
            self.log("grad_norm_l2", total_norm.item(), on_step=True, on_epoch=False)

    def configure_optimizers(self) -> tp.Any:
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = hydra.utils.instantiate(
            self.optimizer_cfg,
            params=trainable_params,
        )
        total_steps = (
            self.trainer.max_steps
            if self.trainer.max_steps != -1
            else self.trainer.estimated_stepping_batches
        )
        scheduler = hydra.utils.call(
            self.scheduler_cfg,
            optimizer=optimizer,
            total_steps=total_steps,
            _recursive_=False,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, **(self.scheduler_settings or {})},
        }

    # =========================================================================
    # 3. VALIDATION AND TESTING
    # =========================================================================

    def validation_step(self, batch, batch_idx, dataloader_idx=0) -> None:
        # dataloader_idx == 0: лосс на валидации.
        if dataloader_idx == 0:
            outputs = self(
                input_ids=batch["input_ids"],
                labels=batch["labels"],
                attention_mask=batch["attention_mask"],
            )
            self.log(
                "val_loss",
                outputs.loss.detach(),
                prog_bar=True,
                on_epoch=True,
                batch_size=batch["input_ids"].size(0),
                add_dataloader_idx=False,
            )
            self._log_memory("val", postfix="_loss")

        # dataloader_idx == 1: генерация и метрики (только на «генерационных» эпохах).
        elif dataloader_idx == 1:
            should_generate = (
                self.current_epoch + 1
            ) % self.log_cfg.val_every_nepochs == 0 or (
                self.current_epoch + 1
            ) == self.log_cfg.max_epochs
            if should_generate:
                clean_preds = self._generate_predictions(batch)

                self.validation_step_outputs.append(
                    {
                        "preds": clean_preds,
                        "targets": batch["target"],
                        "words": batch["word"],
                        "langs": batch.get("lang", ["default"] * len(clean_preds)),
                    }
                )
                self._log_memory("val", postfix="_generation")

    def on_validation_epoch_end(self) -> None:
        if not self.validation_step_outputs:
            return

        self._evaluate_by_language(self.validation_step_outputs, mode="val")
        self.validation_step_outputs.clear()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_step(self, batch, batch_idx) -> None:
        clean_preds = self._generate_predictions(batch)

        self.test_step_outputs.append(
            {
                "preds": clean_preds,
                "targets": batch["target"],
                "words": batch["word"],
                "langs": batch.get("lang", ["default"] * len(clean_preds)),
            }
        )

    def on_test_epoch_end(self) -> None:
        if not self.test_step_outputs:
            return
        self._evaluate_by_language(self.test_step_outputs, mode="test")
        self.test_step_outputs.clear()

    @staticmethod
    def _flatten_outputs(
        outputs: list[dict[str, tp.Any]],
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        """Разворачивает список батчей в четыре плоских списка."""
        all_preds = [p for batch in outputs for p in batch["preds"]]
        all_targets = [t for batch in outputs for t in batch["targets"]]
        all_words = [w for batch in outputs for w in batch["words"]]
        all_langs = [
            l
            for batch in outputs
            for l in batch.get("langs", ["default"] * len(batch["preds"]))
        ]
        return all_preds, all_targets, all_words, all_langs

    def _evaluate_by_language(
        self,
        outputs: list[dict[str, tp.Any]],
        mode: tp.Literal["val", "test"],
    ) -> None:
        all_preds, all_targets, all_words, all_langs = self._flatten_outputs(outputs)

        unique_langs = sorted(set(all_langs))
        per_lang_metrics: dict[str, dict[str, float]] = {}

        for lang in unique_langs:
            idx = [i for i, l in enumerate(all_langs) if l == lang]
            l_preds = [all_preds[i] for i in idx]
            l_targets = [all_targets[i] for i in idx]
            l_words = [all_words[i] for i in idx]

            target_tags = {
                part.rsplit(":", 1)[1]
                for t in l_targets
                for part in t.split("/")
                if ":" in part
            }
            eval_tags = self._get_valid_tags(lang) | target_tags

            metric_calculator = MorphemeMetrics(allowed_types=eval_tags)
            m = metric_calculator.compute(l_preds, l_targets, l_words)
            per_lang_metrics[lang] = m

            short_lang: str = (
                lang.split("[")[-1].rstrip("]") if "[" in lang else (lang or "default")
            )

            prefixed_m = {f"{mode}_{short_lang}_{k}": v for k, v in m.items()}
            self.log_dict(prefixed_m, prog_bar=False, on_step=False, on_epoch=True)

            self._log_and_save_analysis(
                mode=f"{mode}_{short_lang}",
                words=l_words,
                targets=l_targets,
                preds=l_preds,
                metrics=m,
            )

        if per_lang_metrics:
            all_keys = sorted({k for m in per_lang_metrics.values() for k in m})
            macro_metrics = {}
            for k in all_keys:
                vals = [m[k] for m in per_lang_metrics.values() if k in m]
                macro_metrics[f"{mode}_macro_{k}"] = sum(vals) / len(vals)
            self.log_dict(macro_metrics, prog_bar=False, on_step=False, on_epoch=True)

    # =========================================================================
    # 4. GENERATION
    # =========================================================================

    def _get_valid_tags(self, lang: str | None = None) -> set[str]:
        dm = (
            getattr(self.trainer, "datamodule", None)
            if self._trainer is not None
            else None
        )
        tags_map: dict[str, set[str]] = getattr(dm, "valid_tags_by_lang", {}) or {}
        if lang is not None and lang in tags_map:
            return tags_map[lang]
        return self.VALID_TAGS

    def _generate_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        gen_kwargs: dict[str, tp.Any],
    ) -> torch.Tensor:
        """Один проход generate(). Возвращает ТОЛЬКО новые токены."""
        generated_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **gen_kwargs,
        )
        return generated_ids[:, input_ids.shape[1] :]

    def _decode_and_clean(self, gen_ids: torch.Tensor) -> list[str]:
        """Декодирует и берёт первую строку каждого ответа."""
        preds = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        return [p.split("\n")[0].strip() for p in preds]

    VALID_TAGS = {"ROOT", "PREF", "SUFF", "END", "POST", "LINK", "HYPN"}

    def _check_reconstruction(
        self, pred: str, word: str, lang: str | None = None
    ) -> bool:
        if not pred:
            return False

        pred = unicodedata.normalize("NFC", pred)
        word = unicodedata.normalize("NFC", word)

        allowed_tags = self._get_valid_tags(lang)
        reconstructed_chars: list[str] = []

        for part in pred.split("/"):
            if ":" not in part:
                return False
            morph, tag = part.rsplit(":", 1)
            if not morph or tag not in allowed_tags:
                return False
            reconstructed_chars.append(morph)

        return unicodedata.normalize(
            "NFC", "".join(reconstructed_chars)
        ) == unicodedata.normalize("NFC", word)

    def _generate_predictions(self, batch: dict[str, tp.Any]) -> list[str]:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        gen_ids = self._generate_forward(
            input_ids, attention_mask, self._build_gen_kwargs("base")
        )
        final_preds = self._decode_and_clean(gen_ids)
        max_retries = int(self.gen_cfg.get("max_retries", 0))
        if max_retries <= 0:
            return final_preds

        words: list[str] = batch["word"]
        langs: list[str] = batch.get("lang", ["default"] * len(words))
        recon_ok = [
            self._check_reconstruction(p, w, l)
            for p, w, l in zip(final_preds, words, langs)
        ]
        needs_retry_idx = [i for i, ok in enumerate(recon_ok) if not ok]
        n_initial_fail = len(needs_retry_idx)

        if needs_retry_idx:
            retry_cfg = self.gen_cfg.retry
            retry_kwargs = self._build_gen_kwargs("retry")
            retries = 0

            while needs_retry_idx and retries < max_retries:
                retries += 1

                retry_inputs = input_ids[needs_retry_idx]
                retry_masks = attention_mask[needs_retry_idx]

                retry_kwargs["temperature"] = (
                    retry_cfg.temperature_start
                    + retry_cfg.temperature_step * (retries - 1)
                )

                retry_gen_ids = self._generate_forward(
                    retry_inputs, retry_masks, retry_kwargs
                )
                retry_preds = self._decode_and_clean(retry_gen_ids)

                new_needs_retry: list[int] = []
                for local_idx, global_idx in enumerate(needs_retry_idx):
                    new_pred = retry_preds[local_idx]
                    if self._check_reconstruction(
                        new_pred, words[global_idx], langs[global_idx]
                    ):
                        final_preds[global_idx] = new_pred
                    else:
                        new_needs_retry.append(global_idx)

                needs_retry_idx = new_needs_retry

            n_final_fail = len(needs_retry_idx)
            logger.debug(
                "[retry] batch=%d, initial_recon_fail=%d, used_retries=%d, "
                "still_failing=%d, fixed=%d",
                len(words),
                n_initial_fail,
                retries,
                n_final_fail,
                n_initial_fail - n_final_fail,
            )

        return final_preds

    # =========================================================================
    # 5. ANALYSIS, LOGGING AND FILE OUTPUT
    # =========================================================================

    def _log_memory(
        self,
        mode: tp.Literal["train", "val"],
        postfix: str = "",
    ) -> None:
        """Логирует текущее потребление VRAM (no-op без CUDA)."""
        if not torch.cuda.is_available():
            return

        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        self.log(
            f"debug/{mode}/vram_allocated{postfix}",
            allocated,
            on_step=True,
            on_epoch=False,
            add_dataloader_idx=False,
        )
        self.log(
            f"debug/{mode}/vram_reserved{postfix}",
            reserved,
            on_step=True,
            on_epoch=False,
            add_dataloader_idx=False,
        )

    def _log_and_save_analysis(
        self,
        mode: str,
        words: list[str],
        targets: list[str],
        preds: list[str],
        metrics: dict[str, float] | None = None,
    ) -> None:
        """Единая точка: логирует сводку и сохраняет все предсказания в файл."""
        assert len(words) == len(targets) == len(preds), (
            f"Длины не совпадают: words={len(words)}, targets={len(targets)}, "
            f"preds={len(preds)}"
        )

        records: list[dict[str, tp.Any]] = []
        n_correct = 0
        n_recon_ok = 0
        for w, t, p in zip(words, targets, preds):
            valid_format, reconstructs = MorphemeMetrics.check_segmentation(p, w)
            correct = (
                valid_format
                and reconstructs
                and unicodedata.normalize("NFC", t) == unicodedata.normalize("NFC", p)
            )
            records.append(
                {
                    "word": w,
                    "target": t,
                    "pred": p,
                    "correct": correct,
                    "valid_format": valid_format,
                    "reconstructs": reconstructs,
                }
            )
            n_correct += int(correct)
            n_recon_ok += int(reconstructs)

        n_total = len(records)
        n_errors = n_total - n_correct
        n_recon_fail = n_total - n_recon_ok

        # --- лог сводки ---
        logger.info("=" * 70)
        logger.info(
            "[%s] epoch=%d, n=%d, correct=%d (%.4f), errors=%d, recon_fail=%d",
            mode,
            self.current_epoch + 1,
            n_total,
            n_correct,
            n_correct / max(1, n_total),
            n_errors,
            n_recon_fail,
        )
        if metrics:
            logger.info(
                "[%s] metrics: %s", mode, json.dumps(metrics, ensure_ascii=False)
            )

        # --- показываем примеры ошибок ---
        errors = [r for r in records if not r["correct"]]
        n_show = min(self.log_cfg.num_print_sample, len(errors))
        if n_show:
            logger.info("[%s] first %d errors:", mode, n_show)
            for r in errors[:n_show]:
                logger.info(
                    "word=%s\n     target: %s\n     pred:   %s\n     recon: %s",
                    r["word"],
                    r["target"],
                    r["pred"],
                    r["reconstructs"],
                )
        logger.info("=" * 70)

        # --- сохраняем в файлы ---
        self._save_analysis(
            mode=mode,
            records=records,
            metrics=metrics or {},
            n_total=n_total,
            n_correct=n_correct,
            n_errors=n_errors,
            n_recon_fail=n_recon_fail,
        )

    def _save_analysis(
        self,
        mode: str,
        records: list[dict[str, tp.Any]],
        metrics: dict[str, float],
        n_total: int,
        n_correct: int,
        n_errors: int,
        n_recon_fail: int,
    ) -> None:
        """Сохраняет полный JSON и JSON только с ошибками.

        Путь берётся из ``self.trainer.default_root_dir`` — это тот самый
        ``run.dir``, который Hydra прокидывает в Trainer. Соответственно:
            * при обучении (mode="val")  → ``$RUN_DIR/train/``
            * при тесте  (mode="test")   → ``$RUN_DIR/test/``

        Если в ``log_cfg.predictions_subdir`` задана подпапка (например,
        ``"predictions"``), файлы складываются в неё, иначе — в корень run.dir.
        """
        epoch = self.current_epoch

        full_path = os.path.join(self.save_path, f"{mode}_ep{epoch:03d}_full.json")
        payload = {
            "mode": mode,
            "epoch": epoch,
            "global_step": self.trainer.global_step,
            "n_total": n_total,
            "n_correct": n_correct,
            "n_errors": n_errors,
            "n_recon_fail": n_recon_fail,
            "accuracy": n_correct / max(1, n_total),
            "metrics": metrics,
            "examples": records,
        }
        with open(full_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.info("[%s] saved full predictions → %s", mode, full_path)

        if n_errors:
            err_path = os.path.join(self.save_path, f"{mode}_ep{epoch:03d}_errors.json")
            errors = [r for r in records if not r["correct"]]
            with open(err_path, "w", encoding="utf-8") as f:
                json.dump(errors, f, ensure_ascii=False, indent=2)
            logger.info("[%s] saved %d errors → %s", mode, n_errors, err_path)
