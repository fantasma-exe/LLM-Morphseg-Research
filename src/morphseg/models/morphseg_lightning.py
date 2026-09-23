import copy
import gc
import json
import logging
import os
import typing as tp

import hydra
import pytorch_lightning as L
import torch
from omegaconf import DictConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.optim import Optimizer
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, PreTrainedTokenizer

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
        tokenizer: PreTrainedTokenizer,
        quantization_cfg: DictConfig | None = None,
        optimizer_cfg: DictConfig | None = None,
        scheduler_cfg: DictConfig | None = None,
        scheduler_settings: DictConfig | None = None,
        ckpt_path: str | None = None,
        save_path: str | None = None,
    ) -> None:
        super().__init__()

        self.model_cfg = copy.deepcopy(model_cfg)
        self.log_cfg = log_cfg
        self.lora_cfg = dictconfig_to_dict(lora_cfg)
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

        # --- опциональная квантизация ---
        bnb_cfg = None
        if quantization_cfg is not None and quantization_cfg.get(
            "use_quantization", False
        ):
            quant_kwargs = dictconfig_to_dict(quantization_cfg)
            quant_kwargs.pop("enabled", None)

            if "bnb_4bit_compute_dtype" in quant_kwargs:
                quant_kwargs["bnb_4bit_compute_dtype"] = dtype_map[
                    quant_kwargs["bnb_4bit_compute_dtype"]
                ]

            bnb_cfg = BitsAndBytesConfig(**quant_kwargs)

        self.model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.model_cfg.model_name,
            quantization_config=bnb_cfg,
            trust_remote_code=self.model_cfg.trust_remote_code,
            dtype=torch_dtype,
            local_files_only=True,
            use_safetensors=True,
        )

        if bnb_cfg is not None:
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=self.model_cfg.get(
                    "use_grad_checkpointing", False
                ),
            )

        lora = LoraConfig(**self.lora_cfg)
        self.model = get_peft_model(self.model, lora)

        if bnb_cfg is None and self.model_cfg.get("use_grad_checkpointing", False):
            self.model.gradient_checkpointing_enable()  # type: ignore
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()  # type: ignore

        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            missing, unexpected = self.load_state_dict(ckpt["state_dict"], strict=False)
            logger.info(
                "Loaded ckpt %s: missing=%d, unexpected=%d. Unexpected keys (first 50): %s",
                ckpt_path,
                len(missing),
                len(unexpected),
                unexpected[: min(50, len(unexpected))],
            )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        self.tokenizer = tokenizer
        self.validation_step_outputs: list[dict[str, tp.Any]] = []
        self.test_step_outputs: list[dict[str, tp.Any]] = []

    def forward(self, input_ids, attention_mask, labels=None) -> tp.Any:
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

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
            loss.item(),
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            batch_size=batch["input_ids"].size(0),
        )
        self._log_memory("train")

        if self.training_step_cnt % self.model_cfg.clean_memory_every_nsteps == 0:
            gc.collect()
            torch.cuda.empty_cache()

        return loss

    def on_before_optimizer_step(self, optimizer: Optimizer) -> None:
        trainable_grad_norm = [
            p.grad.detach().norm(2) for p in self.parameters() if p.grad is not None
        ]
        if trainable_grad_norm:
            total_norm = torch.norm(torch.stack(trainable_grad_norm), 2)
            self.log("grad_norm_l2", total_norm.item(), on_step=True, on_epoch=False)

    def configure_optimizers(self) -> tp.Any:
        optimizer = hydra.utils.instantiate(
            self.optimizer_cfg, params=self.parameters()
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
                outputs.loss.item(),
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
                clean_preds = self._generate_with_retry(batch, max_retries=2)

                self.validation_step_outputs.append(
                    {
                        "preds": clean_preds,
                        "targets": batch["target"],
                        "words": batch["word"],
                    }
                )
                self._log_memory("val", postfix="_generation")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_validation_epoch_end(self) -> None:
        if not self.validation_step_outputs:
            return

        all_preds, all_targets, all_words = self._flatten_outputs(
            self.validation_step_outputs
        )

        metric_calculator = MorphemeMetrics()
        metrics = metric_calculator.compute(all_preds, all_targets, all_words)
        self.log_dict(metrics, prog_bar=True, on_step=False, on_epoch=True)

        self._log_and_save_analysis(
            mode="val",
            words=all_words,
            targets=all_targets,
            preds=all_preds,
            metrics=metrics,
        )

        self.validation_step_outputs.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_step(self, batch, batch_idx) -> None:
        clean_preds = self._generate_with_retry(batch, max_retries=2)

        self.test_step_outputs.append(
            {
                "preds": clean_preds,
                "targets": batch["target"],
                "words": batch["word"],
            }
        )

    def on_test_epoch_end(self) -> None:
        if not self.test_step_outputs:
            return

        all_preds, all_targets, all_words = self._flatten_outputs(
            self.test_step_outputs
        )

        metric_calculator = MorphemeMetrics()
        metrics = metric_calculator.compute(all_preds, all_targets, all_words)
        metrics = {f"test_{k}": v for k, v in metrics.items()}
        self.log_dict(metrics, prog_bar=True, on_step=False, on_epoch=True)

        self._log_and_save_analysis(
            mode="test",
            words=all_words,
            targets=all_targets,
            preds=all_preds,
            metrics=metrics,
        )

        self.test_step_outputs.clear()

    @staticmethod
    def _flatten_outputs(
        outputs: list[dict[str, tp.Any]],
    ) -> tuple[list[str], list[str], list[str]]:
        """Разворачивает список батчей в три плоских списка."""
        all_preds = [p for batch in outputs for p in batch["preds"]]
        all_targets = [t for batch in outputs for t in batch["targets"]]
        all_words = [w for batch in outputs for w in batch["words"]]
        return all_preds, all_targets, all_words

    # =========================================================================
    # 4. RETRY GENERATION AND MECHANISM
    # =========================================================================

    def _generate_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Один проход генерации. Возвращает ТОЛЬКО новые токены."""
        gen_kwargs: dict[str, tp.Any] = {
            "max_new_tokens": self.model_cfg.max_tokens_val_generation,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "num_beams": 1,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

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

    def _check_reconstruction(self, pred: str, word: str) -> bool:
        """Проверяет, что склейка морфем из предсказания даёт исходное слово."""
        reconstructed = "".join(
            part.split(":")[0] for part in pred.split("/") if ":" in part
        )
        return reconstructed == word

    def _generate_with_retry(
        self,
        batch: dict[str, tp.Any],
        max_retries: int = 2,
    ) -> list[str]:
        """Генерация с ретраями для примеров, где не удалось восстановить слово.

        Алгоритм:
            1. Жадная генерация для всего батча.
            2. Для примеров, где reconstruction не удался, — ретрай с семплингом
               (температура растёт с номером попытки).
            3. Если ретрай дал корректную реконструкцию — фиксируем её и
               больше не трогаем этот пример. Если нет — сохраняем результат
               последней попытки (как и раньше), но уже не перезатираем
               корректную реконструкцию из предыдущих итераций.

        Returns:
            Список предсказаний той же длины, что и батч.
        """
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        words: list[str] = batch["word"]

        # --- попытка 1: жадная генерация ---
        gen_ids = self._generate_forward(input_ids, attention_mask, do_sample=False)
        final_preds = self._decode_and_clean(gen_ids)

        recon_ok = [
            self._check_reconstruction(p, w) for p, w in zip(final_preds, words)
        ]
        needs_retry_idx = [i for i, ok in enumerate(recon_ok) if not ok]
        n_initial_fail = len(needs_retry_idx)

        retries = 0
        while needs_retry_idx and retries < max_retries:
            retries += 1

            retry_inputs = input_ids[needs_retry_idx]
            retry_masks = attention_mask[needs_retry_idx]

            retry_gen_ids = self.model.generate(
                input_ids=retry_inputs,
                attention_mask=retry_masks,
                max_new_tokens=self.model_cfg.max_tokens_val_generation,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                num_beams=1,
                do_sample=True,
                temperature=0.2 + 0.1 * retries,
                top_p=0.9,
            )
            retry_preds = self._decode_and_clean(
                retry_gen_ids[:, retry_inputs.shape[1] :]
            )

            new_needs_retry: list[int] = []
            for local_idx, global_idx in enumerate(needs_retry_idx):
                new_pred = retry_preds[local_idx]
                new_ok = self._check_reconstruction(new_pred, words[global_idx])

                if new_ok:
                    # Успешная реконструкция — фиксируем.
                    final_preds[global_idx] = new_pred
                elif retries == max_retries:
                    # Последняя попытка и она не удалась — сохраняем как есть,
                    # чтобы было что анализировать (иначе останется жадный ответ).
                    final_preds[global_idx] = new_pred
                else:
                    # Ещё будут попытки — не трогаем текущий результат,
                    # попробуем ещё раз с другой температурой.
                    new_needs_retry.append(global_idx)

            needs_retry_idx = new_needs_retry

        n_final_fail = len(needs_retry_idx)
        if n_initial_fail > 0:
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
        mode: tp.Literal["val", "test"],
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
            correct = t == p
            recon = self._check_reconstruction(p, w)
            records.append(
                {
                    "word": w,
                    "target": t,
                    "pred": p,
                    "correct": correct,
                    "reconstructs": recon,
                }
            )
            n_correct += int(correct)
            n_recon_ok += int(recon)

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

        # --- полный JSON со всеми примерами ---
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

        # --- JSON только с ошибками ---
        if n_errors:
            err_path = os.path.join(self.save_path, f"{mode}_ep{epoch:03d}_errors.json")
            errors = [r for r in records if not r["correct"]]
            with open(err_path, "w", encoding="utf-8") as f:
                json.dump(errors, f, ensure_ascii=False, indent=2)
            logger.info("[%s] saved %d errors → %s", mode, n_errors, err_path)
