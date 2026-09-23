from datetime import datetime
from pathlib import Path

import hydra
import torch
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import seed_everything
from transformers import AutoTokenizer

from morphseg.utils import load_json, save_run_info


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def train(cfg: DictConfig) -> None:
    mp.set_start_method("spawn", force=True)
    torch.set_float32_matmul_precision("high")
    print(OmegaConf.to_yaml(cfg))

    if cfg.training.resume:
        run_info = load_json(str(Path(cfg.run_info_dir) / "run_info.json"))
        run_info["train"].pop("error", None)
        run_info["train"]["status"] = "running"
        resume_from_checkpoint = run_info["train"]["last_ckpt"]
    else:
        last_checkpoint_path = Path(cfg.run.dir) / "checkpoints" / "last.ckpt"
        run_info = {
            "experiment_name": cfg.experiment.name,
            "experiment_id": cfg.experiment.id,
            "train": {
                "last_ckpt": str(last_checkpoint_path),
                "status": "running",
                "started_at": datetime.now().isoformat(),
                "training_run_dir": str(Path.cwd().absolute()),
            },
        }
        resume_from_checkpoint = None

    experiment_run_dir = Path(cfg.run.dir).parent
    save_run_info(run_info, str(experiment_run_dir))

    try:
        seed_everything(cfg.training.seed, workers=True)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_cfg.model_name)

        model = hydra.utils.instantiate(
            cfg.model,
            tokenizer=tokenizer,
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

        trainer.fit(
            model=model,
            datamodule=datamodule,
            ckpt_path=resume_from_checkpoint,
            weights_only=False,
        )

        run_info["train"]["status"] = "finished"
        run_info["train"]["best_ckpt"] = trainer.checkpoint_callback.best_model_path

    except Exception as e:
        run_info["train"]["status"] = "failed"
        run_info["train"]["error"] = str(e)
        print(e)
    finally:
        if run_info["train"]["status"] == "running":
            run_info["train"]["status"] = "unexpected interraption"

        run_info["train"]["finished_at"] = datetime.now().isoformat()

        save_run_info(run_info, str(experiment_run_dir))

        print(f"{run_info=}")


if __name__ == "__main__":
    train()
