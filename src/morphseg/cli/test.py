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


@hydra.main(version_base="1.3", config_path="../configs", config_name="test")
def test(cfg: DictConfig) -> None:
    mp.set_start_method("spawn", force=True)
    print(OmegaConf.to_yaml(cfg))

    run_info_path = Path(cfg.run_info_dir) / "run_info.json"
    run_info = load_run_info(run_info_path)

    stage_name = cfg.test.init_from
    best_ckpt_path = resolve_stage_ckpt(require_finished_stage(run_info, stage_name))
    print(f"[test] using stage '{stage_name}' ckpt: {best_ckpt_path}")

    update_test(
        run_info,
        status=StageStatus.RUNNING.value,
        started_at=datetime.now().isoformat(),
        finished_at=None,
        test_run_dir=str(Path.cwd().absolute()),
        init_from=stage_name,
        ckpt_path=best_ckpt_path,
        error=None,
    )
    save_run_info(run_info, run_info_path)

    try:
        seed_everything(cfg.const.seed, workers=True)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_cfg.model_name)

        model = hydra.utils.instantiate(
            cfg.model,
            tokenizer=tokenizer,
            ckpt_path=best_ckpt_path,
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
        save_run_info(run_info, run_info_path)


if __name__ == "__main__":
    test()
