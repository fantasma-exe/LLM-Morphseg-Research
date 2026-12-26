"""Shared run_info.json state for multi-stage sequential training."""

from __future__ import annotations

import json
import os
import typing as tp
from enum import Enum
from pathlib import Path


class StageStatus(str, Enum):
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"
    INTERRUPTED = "unexpected_interruption"


class StageAction(str, Enum):
    START = "start"
    RESUME = "resume"
    SKIP = "skip"


def load_run_info(path: str | os.PathLike) -> dict:
    p = Path(path)
    if not p.exists():
        return {"stages": {}}
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_run_info(run_info: dict, path: str | os.PathLike) -> None:
    """Atomic write: tmp + rename. Safe under SIGKILL."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)
    tmp.replace(p)


def get_stage(run_info: dict, name: str) -> dict | None:
    return run_info.get("stages", {}).get(name)


def update_stage(run_info: dict, name: str, **fields: tp.Any) -> dict:
    stage = run_info.setdefault("stages", {}).setdefault(name, {})
    stage.update(fields)
    return stage


def update_test(run_info: dict, **fields: tp.Any) -> dict:
    test = run_info.setdefault("test", {})
    test.update(fields)
    return test


def decide_stage_action(
    stage: dict | None,
    *,
    force_restart: bool = False,
    rerun_finished: bool = False,
) -> tuple[StageAction, str | None]:
    """Decide what to do with the given stage.

    Returns (action, resume_ckpt_path).
    """
    if force_restart or stage is None:
        return StageAction.START, None

    status = stage.get("status")
    if status == StageStatus.FINISHED.value:
        if rerun_finished:
            return StageAction.START, None
        return StageAction.SKIP, None

    # running | failed | interrupted → try to resume from last ckpt.
    last_ckpt = stage.get("last_ckpt")
    if last_ckpt and Path(last_ckpt).exists():
        return StageAction.RESUME, last_ckpt
    return StageAction.START, None


def resolve_stage_ckpt(
    stage: dict,
    prefer: tp.Literal["best", "last"] = "best",
) -> str:
    """Resolve checkpoint of a finished stage ('best' > 'last', or strictly 'last')."""
    if prefer == "last":
        ckpt = stage.get("last_ckpt")
    elif prefer == "best":
        ckpt = stage.get("best_ckpt") or stage.get("last_ckpt")
    else:
        raise ValueError(
            f"Unknown ckpt preference: {prefer!r}. Expected 'best' or 'last'."
        )

    if not ckpt or not Path(ckpt).exists():
        raise RuntimeError(
            f"Stage has no usable checkpoint (prefer={prefer!r}): "
            f"best={stage.get('best_ckpt')!r}, last={stage.get('last_ckpt')!r}"
        )
    return ckpt


def require_finished_stage(run_info: dict, name: str) -> dict:
    stage = get_stage(run_info, name)
    if stage is None:
        raise RuntimeError(f"Stage '{name}' not found in run_info.")
    if stage.get("status") != StageStatus.FINISHED.value:
        raise RuntimeError(
            f"Stage '{name}' has status '{stage.get('status')}', expected 'finished'."
        )
    return stage
