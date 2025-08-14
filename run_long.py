# run_long_hydra.py
import os
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

import hydra
from omegaconf import DictConfig
from pathlib import Path

from src.exp.exp_ETT import Exp_ETT  # your Hydra-based Exp class


def _parse_devices(devs: str):
    # e.g. "0,1,2,3" -> [0,1,2,3]
    return [int(x) for x in str(devs).strip("'\"").split(",") if x != ""]


def _rank0_only():
    r = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    return r == 0


def _init_env_for_rank(rank, world_size, master_addr="127.0.0.1", master_port="12355"):
    os.environ.setdefault("MASTER_ADDR", master_addr)
    os.environ.setdefault("MASTER_PORT", master_port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)


def _main_worker(rank: int, world_size: int, devices, cfg: DictConfig):
    # --- set CUDA for this rank ---
    local_gpu = devices[rank]
    torch.cuda.set_device(local_gpu)
    _init_env_for_rank(rank, world_size)

    # Optional: silence wandb on non-rank0
    if rank != 0:
        os.environ["WANDB_MODE"] = "disabled"
        os.environ["WANDB_SILENT"] = "true"
        os.environ["WANDB_DISABLED"] = "true"

    # --- DDP init ---
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    # --- make sure Exp_ETT sees rank ---
    cfg.rank = rank  # your Exp_ETT reads self.args.rank for device placement

    # --- run ---
    try:
        Exp = Exp_ETT

        # Compose a setting string (matches your previous style)
        dataset = cfg.data.dataset
        setting = f"{dataset}_{cfg.model.type}_sl{cfg.data.context_length}_pl{cfg.data.prediction_length}" \
                  f"_ll{cfg.data.prediction_length}_bs{cfg.data.batch_size}_hd{cfg.model.params.d_model}" \
                  f"_lv{cfg.model.params.depth}_dr{cfg.model.params.dropout}_ki{cfg.model.params.K_IMF}_rin0_s{cfg.seed}"

        # Build experiment
        exp = Exp(cfg)
        # Put model on this rank's device BEFORE wrapping with DDP
        exp.model = exp.model.to(local_gpu)
        exp.model = DDP(exp.model, device_ids=[local_gpu], output_device=local_gpu, find_unused_parameters=False)

        # Train or Evaluate (mirror your previous logic)
        evaluate = getattr(cfg, "evaluate", False) or str(getattr(cfg, "run_mode", "")).startswith("test")
        if evaluate:
            if rank == 0:
                print(f">>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
            mse, mae = exp.test(setting, evaluate=1)
            if rank == 0:
                print(f"Final mean normed mse:{mse:.4f}, mae:{mae:.4f}")
        else:
            if rank == 0:
                print(f">>>>>>>start training : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>")
            exp.train(setting)
            if rank == 0:
                print(f">>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
            mae, mse = exp.test(setting)
            if rank == 0:
                print(f"Final mean normed mse:{mse:.4f}, mae:{mae:.4f}")
    finally:
        dist.barrier()
        dist.destroy_process_group()

@hydra.main(version_base="1.3", config_path="configs", config_name="run")
def main(cfg: DictConfig):
    """
    Launch exactly like your Hydra run.py, but this one uses mp.spawn DDP
    with Exp_ETT.
    """
    # devices from Hydra config, e.g. cfg.device_config.devices: "0,1,2,3"
    if getattr(cfg.device_config, "use_multi_gpu", True):
        devices = _parse_devices(cfg.device_config.devices)
    else:
        # single device like "cuda:0"
        devices = [int(str(cfg.device_config.device).split(":")[-1])]

    world_size = len(devices)
    # Optional: create output dir (rank 0 will write)
    save_dir = Path.cwd() / "temp" / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    if _rank0_only():
        save_dir.mkdir(parents=True, exist_ok=True)

    # spawn one process per GPU
    mp.spawn(
        _main_worker,
        args=(world_size, devices, cfg),
        nprocs=world_size,
        join=True
    )


if __name__ == "__main__":
    main()