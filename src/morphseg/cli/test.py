from datetime import datetime
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import seed_everything
from transformers import AutoTokenizer

from morphseg.stage import (
    StageStatus,
    load_run_info,
    require_finished_stage,
    resolve_stage_ckpt,
    save_run_info,
    update_test,
)


def _is_inside(child: Path, parent: Path) -> bool:
    child_r = child.resolve()
    parent_r = parent.resolve()
    return child_r == parent_r or parent_r in child_r.parents


def _resolve_test_io(cfg: DictConfig) -> tuple[str | None, Path, dict, str | None]:
    """Определяет: (ckpt_path, out_run_info_path, out_run_info_dict, source_run_info_str)."""
    run_dir = Path(cfg.run.dir)
    explicit_ckpt = cfg.test.get("ckpt_path")
    source_dir_cfg = cfg.get("run_info_dir")
    stage_name = cfg.test.get("init_from")
    ckpt_type = cfg.test.get("ckpt_type", "best")

    # 0. Базовая модель без чекпоинта (zero-shot baseline)
    if not explicit_ckpt and not stage_name:
        out_path = run_dir / "run_info.json"
        out_info = load_run_info(out_path)
        out_info.setdefault("experiment_name", cfg.experiment.name)
        out_info.setdefault("experiment_id", cfg.experiment.id)
        return None, out_path, out_info, None

    # 1. Прямой путь до чекпоинта: старый run_info.json не нужен
    if explicit_ckpt:
        ckpt_path = str(explicit_ckpt)
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(f"[test] ckpt_path not found: {ckpt_path}")
        out_path = run_dir / "run_info.json"
        out_info = load_run_info(out_path)
        out_info.setdefault("experiment_name", cfg.experiment.name)
        out_info.setdefault("experiment_id", cfg.experiment.id)
        return ckpt_path, out_path, out_info, None

    # 2. Берём чекпоинт из run_info.json указанного эксперимента
    if not source_dir_cfg:
        raise ValueError(
            "[test] Нужно указать либо 'run_info_dir', либо 'test.ckpt_path'."
        )

    source_dir = Path(source_dir_cfg)
    source_path = source_dir / "run_info.json"
    source_info = load_run_info(source_path)

    ckpt_path = resolve_stage_ckpt(
        require_finished_stage(source_info, stage_name),
        prefer=ckpt_type,
    )

    # Если тест запущен внутри той же папки эксперимента ($RUN_DIR/test) — пишем в общий run_info.json.
    # Если это отдельный запуск в новой папке — пишем новый run_info.json рядом с результатами теста.
    if _is_inside(run_dir, source_dir):
        return ckpt_path, source_path, source_info, None

    out_path = run_dir / "run_info.json"
    out_info = load_run_info(out_path)
    out_info.setdefault("experiment_name", cfg.experiment.name)
    out_info.setdefault("experiment_id", cfg.experiment.id)
    out_info["source_experiment_name"] = source_info.get("experiment_name")
    out_info["source_experiment_id"] = source_info.get("experiment_id")
    out_info["source_run_info"] = str(source_path.resolve())
    return ckpt_path, out_path, out_info, str(source_path.resolve())


@hydra.main(version_base="1.3", config_path="../configs", config_name="test")
def test(cfg: DictConfig) -> None:
    mp.set_start_method("spawn", force=True)
    print(OmegaConf.to_yaml(cfg))

    ckpt_path, out_run_info_path, run_info, source_run_info = _resolve_test_io(cfg)
    stage_name = cfg.test.get("init_from")

    print(f"[test] using ckpt: {ckpt_path}")
    print(f"[test] writing run_info to: {out_run_info_path}")

    update_test(
        run_info,
        status=StageStatus.RUNNING.value,
        started_at=datetime.now().isoformat(),
        finished_at=None,
        test_run_dir=str(Path(cfg.run.dir).resolve()),
        init_from=stage_name,
        ckpt_type=cfg.test.get("ckpt_type", "best"),
        ckpt_path=ckpt_path,
        source_run_info=source_run_info,
        error=None,
    )
    save_run_info(run_info, out_run_info_path)

    try:
        seed_everything(cfg.const.seed, workers=True)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_cfg.model_name)

        model = hydra.utils.instantiate(
            cfg.model,
            tokenizer=tokenizer,
            ckpt_path=ckpt_path,
            save_path=cfg.run.dir,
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

        results = trainer.test(model=model, datamodule=datamodule)
        update_test(
            run_info,
            status=StageStatus.FINISHED.value,
            metrics=results,
            finished_at=datetime.now().isoformat(),
        )
        print(results)
    except Exception as e:
        update_test(
            run_info,
            status=StageStatus.FAILED.value,
            error=str(e),
            finished_at=datetime.now().isoformat(),
        )
        raise
    finally:
        if (run_info.get("test") or {}).get("status") == StageStatus.RUNNING.value:
            update_test(
                run_info,
                status=StageStatus.INTERRUPTED.value,
                finished_at=datetime.now().isoformat(),
            )
        save_run_info(run_info, out_run_info_path)


if __name__ == "__main__":
    test()
