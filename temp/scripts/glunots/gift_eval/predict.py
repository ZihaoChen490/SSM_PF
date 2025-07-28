# temp/scripts/gluonts/gift_eval/predict.py
import os, torch
from lightning.pytorch import Trainer, seed_everything
from omegaconf import OmegaConf
from src.utils.data_utils import prepare_test_dataloader, create_dynamight_model

def main():
    # 1) load config and override dataset
    cfg = OmegaConf.load("configs/default.yaml")
    cfg.data.dataset = "gift_eval"
    cfg.data.root_path = "temp/datasets/gift_eval"
    cfg.data.data_path = "validation"
    seed_everything(cfg.seed, workers=True)

    # 2) build test loader
    test_dl = prepare_test_dataloader(cfg, mode="pretrain")

    # 3) load your best pretrain checkpoint
    ckpt = os.path.join(cfg.checkpoint_dir, "best-pretrain.ckpt")
    model = create_dynamight_model.load_from_checkpoint(ckpt, cfg=cfg)

    # 4) run inference
    trainer = Trainer(
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg.device_config.device.split(":")[-1])],
    )
    preds = trainer.predict(model, test_dl)
    preds = torch.cat([p.cpu() for p in preds], dim=0)

    # 5) save
    out = "temp/exp/gift_eval_preds.pt"
    torch.save(preds, out)
    print("✅ Saved predictions to", out)

if __name__ == "__main__":
    main()
