#!/usr/bin/env python3
"""
Optimized training pipeline for meld (latent diffusion model) - using D-PAD style multiprocessing
Eliminates OmegaConf overhead and uses direct argument passing
"""
import os, random, json
import argparse
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from pathlib import Path
import numpy as np
import torch

# Import experiment classes
from src.exp.exp_meld import Exp_Long_Term_Forecast

# Set environment variables for multiprocessing
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ['MASTER_ADDR'] = 'localhost'
os.environ['MASTER_PORT'] = '12355'
os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'INFO'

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

def run_name_from_args(args) -> str:
    """Generate run name from arguments - much faster than OmegaConf"""
    return f"{args.data}_pred{args.pred_len}_cont{args.seq_len}_s{args.seed}_{args.features}"

def run_dir_from_args(args) -> Path:
    base = Path("./temp/logs/exp_meld")
    return base / run_name_from_args(args)

@torch.no_grad()
def broadcast_model_state(model, src: int = 0):
    """Broadcast model state (params + buffers) from src to all ranks."""
    if not is_dist():
        return
    for tensor in model.state_dict().values():
        dist.broadcast(tensor, src)

class SimpleConfig:
    """Simple config class that mimics OmegaConf structure but much faster"""
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            if isinstance(value, dict):
                setattr(self, key, SimpleConfig(**value))
            else:
                setattr(self, key, value)

def create_config_from_args(args, rank=0):
    """Convert argparse args to a simple config object - much faster than OmegaConf"""
    return SimpleConfig(
        data=SimpleConfig(
            dataset=args.data,
            prediction_length=args.pred_len,
            context_length=args.seq_len,
            features=args.features,
            target=args.target,
            root_path=args.root_path,
            data_path=args.data_path,
            batch_size=args.batch_size,
            label_length=0,  # Required by data loader
            embed='timeF',   # Required by data loader
            num_workers=1,   # Required by data loader
        ),
        model=SimpleConfig(
            enc_hidden=args.enc_hidden,
            dec_hidden=args.dec_hidden,
            dropout=args.dropout,
            levels=args.levels,
            K_IMP=args.K_IMP,
            num_heads=args.num_heads,
            type='exp_meld',  # Changed for meld model
            params=SimpleConfig(
                hidden_size=args.enc_hidden,
                num_layers=args.levels,
                dropout=args.dropout,
                K_IMP=args.K_IMP,
                num_heads=args.num_heads,
                num_components=args.K_IMP,
                residual_block='s4',
                init_skip=True,
                enc_in=1,  # Changed to match rearranged data shape
                c_out=7,
                d_model=32,
                use_features=True,
                use_warmup_padding=False,
                # Meld-specific parameters
                timesteps=args.timesteps,
                diffusion_scheduler=args.diffusion_scheduler,
                latent_dim=args.latent_dim,
                encoder_type='meld',
                diffusion_mode=args.diffusion_mode,
                joint_finetune_mode=args.joint_finetune_mode,
            ),
            encoder_type='meld',
        ),
        train=SimpleConfig(
            train_epochs=args.train_epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            lr=args.lr,
            loss=args.loss,
            lradj=args.lradj,
            use_amp=args.use_amp,
            max_epochs=args.train_epochs,
            learning_rate=args.lr,
            precision_mode='mixed16',
            check_val_every_n_epoch=1,
            eval_every=1,
            inverse=False,
            use_validation_set=True,
        ),
        patience=args.patience,
        device_config=SimpleConfig(
            use_multi_gpu=args.use_multi_gpu,
            devices=args.devices,
            device='cuda:0',
            gpu_type='cuda',
            use_gpu=True,
        ),
        diffusion=SimpleConfig(
            epochs=args.train_epochs,
            load_epochs=args.train_epochs,
            sampler='DDPM',
            sampler_params=SimpleConfig(
                num_samples=100,
            ),
        ),
        pretrain=SimpleConfig(
            epochs=args.train_epochs,
            load_pretrain_epochs=None,
        ),
        seed=args.seed,
        run_mode=args.run_mode,
        rank=rank,
        log_dir=str(run_dir_from_args(args)),
        checkpoints=str(run_dir_from_args(args) / "checkpoints"),
        lr=args.lr,
        num_features=4,
        num_channels=7,
        decomp_kind=args.decomp_kind,
        overlap=args.overlap,
    )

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



def main(rank: int, world_size: int, args):
    """Main function with multiprocessing support - optimized version for meld"""
    # Set environment variables for distributed training
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    
    # Initialize distributed training
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    seed_all(args.seed * (rank + 1))
    
    # Create config from args - much faster than OmegaConf
    cfg = create_config_from_args(args, rank)
    
    exp = Exp_Long_Term_Forecast(cfg)
    run_dir = run_dir_from_args(args)
    ckpt_dir = run_dir / "checkpoints"
    
    if is_rank0():
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    exp.save_dir = run_dir
    if hasattr(exp.model, "save_dir"):
        exp.model.save_dir = run_dir   
    
    exp.model = DDP(exp.model, device_ids=[rank], find_unused_parameters=True)        
    
    # Set modes on model for meld
    exp.model.pretrain_mode = (args.run_mode == "pretrain")
    exp.model.joint_finetune_mode = (
        args.run_mode == "finetune" or args.joint_finetune_mode
    )
    
    # Run the appropriate pipeline
    if args.run_mode in ['pretrain', 'diffusion', 'finetune']:
        exp.train()
        print(f'>>>>>>>testing : {args.run_mode}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        mae, mse = exp.test()
        print(f"test_{args.run_mode} mae:{mae}, mse:{mse}")
    elif args.run_mode in ['test_pretrain', 'test_diffusion', 'test_finetune']:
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
        # run test
        results = exp.test()

        # rank-0: save results
        if is_rank0() and results:
            out = run_dir / f"test_results_{args.run_mode}_{args.seed}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                json.dump(results, f, indent=2)
            print(f"✅ Test results saved to: {out}")
            print(f"📊 Results: {results}")
    else:
        raise ValueError(f"Unknown run_mode: {args.run_mode}")

def parse_args():
    """Parse command line arguments - much faster than OmegaConf"""
    parser = argparse.ArgumentParser(description='MELD Training - Optimized Version')
    
    # Dataset settings
    parser.add_argument('--data', type=str, default='ETTh1', 
                       choices=['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'ECL', 'traffic', 'weather', 'electricity', 'exchange'],
                       help='name of dataset')
    parser.add_argument('--root_path', type=str, default='./datasets/long/', 
                       help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', 
                       help='location of the data file')
    parser.add_argument('--features', type=str, default='M', choices=['S', 'M'], 
                       help='features S is univariate, M is multivariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature')
    
    # Model settings
    parser.add_argument('--seq_len', type=int, default=336, help='look back window')
    parser.add_argument('--pred_len', type=int, default=336, help='prediction sequence length')
    parser.add_argument('--enc_hidden', type=int, default=336, help='hidden size of encoder')
    parser.add_argument('--dec_hidden', type=int, default=336, help='hidden size of decoder')
    parser.add_argument('--dropout', type=float, default=0.5, help='dropout')
    parser.add_argument('--levels', type=int, default=2, help='number of levels')
    parser.add_argument('--K_IMP', type=int, default=6, help='number of components')
    parser.add_argument('--num_heads', type=int, default=1, help='number of attention heads')
    
    # Meld-specific settings
    parser.add_argument('--timesteps', type=int, default=1000, help='number of diffusion timesteps')
    parser.add_argument('--diffusion_scheduler', type=str, default='linear', 
                       choices=['linear', 'cosine', 'quadratic'], help='diffusion scheduler type')
    parser.add_argument('--latent_dim', type=int, default=32, help='latent dimension')
    parser.add_argument('--diffusion_mode', type=str, default='conditional', 
                       choices=['conditional', 'no_latent', 'autoregressive', 'no_latent_auto'],
                       help='diffusion mode')
    parser.add_argument('--joint_finetune_mode', action='store_true', default=False,
                       help='use joint finetune mode')
    
    # Training settings
    parser.add_argument('--train_epochs', type=int, default=100, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=512, help='batch size')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--loss', type=str, default='mae', help='loss function')
    parser.add_argument('--lradj', type=int, default=1, help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', default=False, 
                       help='use automatic mixed precision training')
    
    # Device settings
    parser.add_argument('--use_multi_gpu', action='store_true', default=True, 
                       help='use multi-GPU training')
    parser.add_argument('--devices', type=str, default='0,1,2,3', 
                       help='comma-separated list of GPU devices')
    
    # Other settings
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--overlap', type=int, default=0, help='overlap size')
    parser.add_argument('--run_mode', type=str, default='pretrain', 
                       choices=['pretrain', 'diffusion', 'finetune', 'test_pretrain', 'test_diffusion', 'test_finetune'], 
                       help='run mode')
    parser.add_argument('--decomp_kind', type=str, default='haar', help='decomposition kind')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    
    # Check if we should use multiprocessing
    if args.use_multi_gpu and len(args.devices.split(",")) > 1:
        world_size = len(args.devices.split(","))
        print(f"Starting multi-GPU training with {world_size} GPUs")
        mp.spawn(main, args=(world_size, args), nprocs=world_size, join=True)
    else:
        # Single GPU or CPU - run directly
        try:
            print("Starting single GPU training")
            main(0, 1, args)
        except Exception as e:
            print(f"❌ Error in single GPU mode: {e}")
            raise