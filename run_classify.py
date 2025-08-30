#!/usr/bin/env python3
"""
DDP runner for Exp_Classification
- mirrors your run_dpvae.py style but is simplified for classification
- expects Exp_Classification._build_model() to return logits [B, num_class]
"""
import os, json, random
from pathlib import Path
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
import hydra
from omegaconf import DictConfig, OmegaConf

from src.exp.exp_basic import Exp_Basic  # base class for device/setup
from src.exp.exp_classification import Exp_Classification  # your new class

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

MODES = {"train": "train", "test": "test"}

def _is_rank0() -> bool:
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0

def disable_wandb_if_needed():
    if not _is_rank0():
        os.environ.update({"WANDB_MODE": "disabled", "WANDB_SILENT": "true", "WANDB_DISABLED": "true"})

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_name(cfg):
    # tolerate: cfg.model is dict with .type OR a plain string
    if hasattr(cfg.model, "type"):
        return cfg.model.type
    if isinstance(cfg.model, str):
        return cfg.model
    return "model"

def run_name_from_cfg(cfg) -> str:
    ds   = getattr(cfg.data, "dataset", "DATA")
    sd   = getattr(cfg, "seed", 0)
    mdl  = _model_name(cfg)
    return f"{ds}_s{sd}_{mdl}"

def run_dir_from_cfg(cfg) -> Path:
    return Path("./temp/logs/exp_classif") / run_name_from_cfg(cfg)

@torch.no_grad()
def broadcast_model_state(model, src: int = 0):
    if not (dist.is_available() and dist.is_initialized()):
        return
    for t in model.state_dict().values():
        dist.broadcast(t, src)

def main(rank: int, world_size: int, cfg: DictConfig):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    disable_wandb_if_needed()

    seed_all(cfg.seed * (rank + 1))
    cfg.rank = rank

    # Build experiment/model
    exp = Exp_Classification(cfg)
    run_dir = run_dir_from_cfg(cfg)
    ckpt_dir = run_dir / "checkpoints"
    if _is_rank0():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp.save_dir = run_dir
    if hasattr(exp.model, "save_dir"): exp.model.save_dir = run_dir

    # Wrap with DDP
    model = DDP(exp.model, device_ids=[rank], find_unused_parameters=False)
    exp.model = model

    if cfg.run_mode == MODES["train"]:
        # Train then evaluate on test
        trained = exp.train(setting=f"{cfg.data.dataset}-{cfg.seed}")
        if _is_rank0():
            torch.save(trained.state_dict(), ckpt_dir / "final_model.pth")
        dist.barrier()
        # test
        print(f">>>>>>> testing (train) on rank {rank} <<<<<<<<<")
        exp.test(setting=f"{cfg.data.dataset}-{cfg.seed}", test=0)
    elif cfg.run_mode == MODES["test"]:
        # Load the best or final checkpoint if present
        if _is_rank0():
            candidates = []
            best = ckpt_dir / "checkpoint.pth"
            final = ckpt_dir / "final_model.pth"
            if best.exists():  candidates.append(best)
            if final.exists(): candidates.append(final)
            if candidates:
                sd = torch.load(candidates[0], map_location="cpu")
                try:
                    exp.model.load_state_dict(sd if "state_dict" not in sd else sd["state_dict"], strict=False)
                except:
                    # tolerate shape drift
                    cur = exp.model.state_dict()
                    kept = {k: v for k, v in (sd if "state_dict" not in sd else sd["state_dict"]).items()
                            if k in cur and cur[k].shape == v.shape}
                    cur.update(kept); exp.model.load_state_dict(cur, strict=False)
        dist.barrier()
        broadcast_model_state(exp.model, src=0)
        print(f">>>>>>> testing (inference) on rank {rank} <<<<<<<<<")
        res = exp.test(setting=f"{cfg.data.dataset}-{cfg.seed}", test=1)
        if _is_rank0() and res is not None:
            (run_dir / "results").mkdir(parents=True, exist_ok=True)
            with open(run_dir / "results" / f"test_{cfg.seed}.json", "w") as f:
                json.dump({"accuracy": float(res)}, f, indent=2)
    else:
        raise ValueError(f"Unknown run_mode: {cfg.run_mode}")

    dist.destroy_process_group()

@hydra.main(version_base="1.3", config_path="configs", config_name="run")
def hydra_main(cfg: DictConfig):
    # Derive world size from devices list
    devs = cfg.device_config.devices
    if isinstance(devs, str):
        world_size = len(devs.split(","))
    else:
        world_size = int(devs)
    mp.spawn(main, args=(world_size, cfg), nprocs=world_size, join=True)

if __name__ == "__main__":
    hydra_main()
