from datetime import datetime
from pathlib import Path

import hydra
import torch
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import seed_everything
from transformers import AutoTokenizer

from morphseg.stage import (
    StageAction,
    StageStatus,
    decide_stage_action,
    get_stage,
    load_run_info,
    require_finished_stage,
    resolve_stage_ckpt,
    save_run_info,
    update_stage,
)


def _run_info_dir(cfg: DictConfig) -> Path:
    explicit = cfg.get("run_info_dir")
    return Path(explicit) if explicit else Path(cfg.run.dir).parent


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def train(cfg: DictConfig) -> None:
    mp.set_start_method("spawn", force=True)
    torch.set_float32_matmul_precision("high")
    print(OmegaConf.to_yaml(cfg))

    run_info_path = _run_info_dir(cfg) / "run_info.json"
    run_info = load_run_info(run_info_path)
    run_info.setdefault("experiment_name", cfg.experiment.name)
    run_info.setdefault("experiment_id", cfg.experiment.id)

    stage_name: str = cfg.stage.name
    stage_cfg = cfg.stage

    action, resume_ckpt = decide_stage_action(
        get_stage(run_info, stage_name),
        force_restart=bool(stage_cfg.get("force_restart", False)),
        rerun_finished=bool(stage_cfg.get("rerun_finished", False)),
    )
    print(f"[stage={stage_name}] action={action.value}, resume_ckpt={resume_ckpt}")

    if action is StageAction.SKIP:
        print(f"[stage={stage_name}] already finished — skipping.")
        return

    # Weight init from a previous stage (only on a fresh start, NOT on resume —
    # resume restores everything including base weights from the PL ckpt).
    init_ckpt: str | None = None
    if action is StageAction.START and stage_cfg.get("init_from"):
        prev_name = stage_cfg.init_from
        prev = require_finished_stage(run_info, prev_name)
        init_ckpt = resolve_stage_ckpt(prev)
        print(f"[stage={stage_name}] init weights from '{prev_name}': {init_ckpt}")

    last_ckpt = str(Path(cfg.run.dir) / "checkpoints" / "last.ckpt")
    update_stage(
        run_info,
        stage_name,
        status=StageStatus.RUNNING.value,
        started_at=datetime.now().isoformat(),
        finished_at=None,
        training_run_dir=str(Path.cwd().absolute()),
        last_ckpt=last_ckpt,
        best_ckpt=None,
        init_from=stage_cfg.get("init_from") or None,
        init_from_ckpt=init_ckpt,
        error=None,
    )
    save_run_info(run_info, run_info_path)

    try:
        seed_everything(cfg.const.seed, workers=True)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_cfg.model_name)

        model = hydra.utils.instantiate(
            cfg.model,
            tokenizer=tokenizer,
            save_path=cfg.run.dir,
            ckpt_path=init_ckpt,  # weight init only
            _recursive_=False,
        )
        datamodule = hydra.utils.instantiate(
            cfg.datamodule,
            tokenizer=tokenizer,
            _recursive_=False,
        )
        trainer = hydra.utils.instantiate(
            cfg.trainer,
            logger=hydra.utils.instantiate(cfg.logger),
        )

        trainer.fit(
            model=model,
            datamodule=datamodule,
            ckpt_path=resume_ckpt,  # PL full-state resume
            weights_only=False,
        )

        ckpt_cb = trainer.checkpoint_callback
        best_ckpt = getattr(ckpt_cb, "best_model_path", None) or None
        update_stage(
            run_info,
            stage_name,
            status=StageStatus.FINISHED.value,
            best_ckpt=best_ckpt,
            finished_at=datetime.now().isoformat(),
        )
    except Exception as e:
        update_stage(
            run_info,
            stage_name,
            status=StageStatus.FAILED.value,
            error=str(e),
            finished_at=datetime.now().isoformat(),
        )
        raise  # ← важно: не глотать ошибку
    finally:
        # Catch KeyboardInterrupt / SIGTERM-style exits that bypass `except`.
        stage = get_stage(run_info, stage_name) or {}
        if stage.get("status") == StageStatus.RUNNING.value:
            update_stage(
                run_info,
                stage_name,
                status=StageStatus.INTERRUPTED.value,
                finished_at=datetime.now().isoformat(),
            )
        save_run_info(run_info, run_info_path)
        print(f"run_info: {run_info}")


if __name__ == "__main__":
    train()
