#!/usr/bin/env python3
"""
Simplified training pipeline for dpvae only - using simple Exp_ETT way
"""
import os, random, json

import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import torch
import hydra
from omegaconf import DictConfig
from pytorch_lightning.utilities import rank_zero_info

# Import experiment classes
from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

# Set environment variables for multiprocessing
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ['MASTER_ADDR'] = 'localhost'
os.environ['MASTER_PORT'] = '12355'
os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'INFO'

# Constants
MODES = {
    'pretrain': 'pretrain',
    'diffusion': 'diffusion', 
    'finetune': 'finetune',
    'test_pretrain': 'test_pretrain',
    'test_diffusion': 'test_diffusion',
    'test_finetune': 'test_finetune'
}

def _is_global_rank0_env() -> bool:
    """Check if this is the global rank 0 process."""
    r = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    return r == 0

def _disable_wandb_for_non_rank0():
    """Disable wandb for non-rank0 processes."""
    if not _is_global_rank0_env():
        os.environ.update({
            "WANDB_MODE": "disabled",
            "WANDB_SILENT": "true", 
            "WANDB_DISABLED": "true"
        })

# Disable wandb for non-rank0 processes immediately
_disable_wandb_for_non_rank0()

def seed_all(seed: int) -> None:
    """Set all random seeds properly."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()

def is_rank0() -> bool:
    return (not is_dist()) or dist.get_rank() == 0

def run_name_from_cfg(cfg) -> str:
    ds   = getattr(cfg.data, "dataset", "DATA")
    P    = getattr(cfg.data, "prediction_length", getattr(cfg, "pred_len", 0))
    C    = getattr(cfg.data, "context_length",    getattr(cfg, "seq_len", 0))
    feat = getattr(cfg.data, "features", "M")
    sd   = getattr(cfg, "seed", 0)
    return f"{ds}_pred{P}_cont{C}_s{sd}_{feat}"

def run_dir_from_cfg(cfg) -> Path:
    base = Path("./temp/logs/exp_dypve")
    return base / run_name_from_cfg(cfg)

@torch.no_grad()
def broadcast_model_state(model, src: int = 0):
    """Broadcast model state (params + buffers) from src to all ranks."""
    if not is_dist():
        return
    for tensor in model.state_dict().values():
        dist.broadcast(tensor, src)


from src.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

def load_state_dict_compatible(model: torch.nn.Module, ckpt_path: Path) -> None:
    """
    Load checkpoint but ignore keys that don't exist or whose shapes don't match.
    Also drop obsolete discriminator FiLM t_proj weights if present.
    """
    raw = torch.load(str(ckpt_path), map_location="cpu")
    sd  = raw.get("state_dict", raw.get("model_state_dict", raw))
    # strip DDP prefix
    sd  = { (k[7:] if k.startswith("module.") else k): v for k, v in sd.items() }
    # drop known-bad keys (legacy discriminator FiLM time proj)
    sd  = { k: v for k, v in sd.items() if ".film.t_proj." not in k }

    cur = model.state_dict()
    kept = { k: v for k, v in sd.items() if (k in cur and v.shape == cur[k].shape) }

    missing = [k for k in cur.keys() if k not in kept]
    unexpected = [k for k in sd.keys() if k not in cur]

    if is_rank0():
        print(f"[load] kept={len(kept)} missing={len(missing)} unexpected={len(unexpected)}")
        if unexpected[:10]: print("  unexpected (first 10):", unexpected[:10])
        if missing[:10]:    print("  missing (first 10):   ", missing[:10])

    cur.update(kept)
    model.load_state_dict(cur, strict=False)



def main(rank: int, world_size: int, cfg: DictConfig):
    """Main function with multiprocessing support."""
    # Initialize distributed training
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    # Set device for this process
    # Set seeds for reproducibility
    seed_all(cfg.seed * (rank + 1))
    # Set rank in config
    cfg.rank = rank
            # Run the appropriate pipeline
    rm = cfg.run_mode
    exp = Exp_Long_Term_Forecast(cfg)
    run_dir = run_dir_from_cfg(cfg)
    ckpt_dir = run_dir / "checkpoints"
    if is_rank0():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    exp.save_dir = run_dir
    if hasattr(exp.model, "save_dir"):
        exp.model.save_dir = run_dir
    if rm in (MODES['pretrain'], MODES['diffusion'], MODES['finetune']):        
        exp.model = DDP(exp.model, device_ids=[rank], find_unused_parameters=True)        
        # Set modes on model
        exp.model.pretrain_mode = (rm == MODES["pretrain"])
        exp.model.joint_finetune_mode = (
            rm == MODES["finetune"] or getattr(getattr(cfg, "diffusion", object()), "joint_finetune_mode", False)
        )
        # Let the class do the heavy lifting (it already has AMP/val/checkpointing)
        # Ensure its train() writes to run_dir/checkpoints
        exp.train(mode=rm)
        print(  '>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(rm))
        mae, mse = exp.test(mode="test_pretrain")
        print(f"test_{rm} mae:{mae}, mse:{mse}")
        # Optional: barrier so all ranks leave together
    elif rm in (MODES['test_pretrain'], MODES['test_diffusion'], MODES['test_finetune']):
        run_dir  = run_dir_from_cfg(cfg)
        ckpt_dir = run_dir / "checkpoints"
        exp.model = DDP(exp.model, device_ids=[rank])
        if is_rank0():
            if ckpt_dir.exists():
                # prefer best -> final -> any *.pth
                candidates = []
                best = ckpt_dir / "best_model.pth"
                final = ckpt_dir / "final_model.pth"
                if best.exists():  candidates.append(best)
                if final.exists(): candidates.append(final)
                if not candidates:
                    # grab most recent *.pth
                    files = sorted(ckpt_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime)
                    if files: candidates.append(files[-1])
                if candidates:
                    print(f"📁 Loading checkpoint: {candidates[0]}")
                    try:
                        load_state_dict_compatible(exp.model, candidates[0])
                    except Exception as e:
                        print(f"⚠️ Failed to load checkpoint: {e}, using current model")
                else:
                    print("⚠️ No checkpoint files found, using current model")
            else:
                print("⚠️ No checkpoint directory found, using current model")

        # sync weights to all ranks
        broadcast_model_state(exp.model, src=0)
        # run test (expecting exp.test(mode=...))
        results = exp.test(mode=rm)

        # rank-0: save results
        if is_rank0() and results:
            out = run_dir / f"test_results_{rm}_{getattr(cfg, 'seed', 0)}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                json.dump(results, f, indent=2)
            print(f"✅ Test results saved to: {out}")
            print(f"📊 Results: {results}")
    else:
        raise ValueError(f"Unknown run_mode: {rm}")

@hydra.main(version_base="1.3", config_path="configs", config_name="run")
def hydra_main(cfg: DictConfig):
    """Hydra main function that spawns multiprocessing."""
    # Check if we should use multiprocessing
    if cfg.device_config.use_multi_gpu and len(cfg.device_config.devices.split(",")) > 1:
        world_size = len(cfg.device_config.devices.split(","))
        mp.spawn(main, args=(world_size, cfg), nprocs=world_size, join=True)
    else:
        # Single GPU or CPU - run directly
        try:
            main(0, 1, cfg)
        except Exception as e:
            print(f"❌ Error in single GPU mode: {e}")
            raise

if __name__ == '__main__':
    hydra_main()