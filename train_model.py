import logging
from omegaconf import DictConfig, OmegaConf

import lightning
import pytorch_lightning as pl
from pathlib import Path
import hydra

from pytorch_lightning.callbacks import ModelCheckpoint,RichProgressBar
from gluonts.dataset.split import OffsetSplitter
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify


import wandb
import random
from src.test_encoder import evaluate_autoencoder, evaluate_guidance
from src.utilytools.data_utils import  prepare_dataset_and_transforms
from src.utilytools import create_splitter
from src.callback import EvaluateCallback, EvalDiffusionCallback
from src.sampler import DDPMGuidance, DDIMGuidance,latentDDPMGuidance, latentDDIMGuidance,ConsistencyGuidance   
from run import test_pretrain_model, prepare_test_dataloader


import torch


guidance_map = {"ddpm": latentDDPMGuidance, "ddim": latentDDIMGuidance, 'csm':ConsistencyGuidance}


def load_pretrained_model(model, pretrain_ckpt_path, device):
    #print('pretrain_ckpt_path',pretrain_ckpt_path)
    ckpt = torch.load(pretrain_ckpt_path, map_location=device)
    if "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    # print("Missing keys:", missing_keys)
    # print("Unexpected keys:", unexpected_keys)
    #missing_cm_keys = [k for k in model.state_dict().keys() if k.startswith("cm.")]
    # for key in missing_cm_keys:
    #     # Map the cm key to an equivalent encoder key (modify as needed)
    #     corresponding_encoder_key = key.replace("cm.", "denoiser.")
    #     if corresponding_encoder_key in state_dict:
    #         state_dict[key] = state_dict[corresponding_encoder_key]
    #     else:
    #         raise KeyError(
    #             f"Cannot find corresponding encoder key for '{key}' in checkpoint!"
    #         )            
    #model.load_state_dict(state_dict, strict=True)
    return model


            
            
def run_training(cfg: DictConfig):
    test_loader, model, device, save_dir=prepare_test_dataloader(cfg, True)
    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    print('Hey, we load the datasets')

    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_dir = save_dir
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    num_rolling_evals = int(len(dataset.test) / len(dataset.train))
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    training_splitter = create_splitter(
        past_length=cfg["context_length"] + max(model.lags_seq),
        future_length=cfg["prediction_length"],
        mode="train",
    )
    #dataset = Cached(transformed_data)
    #log_first_batch_info(data_loader, save_dir)
    print('Hey, we load the dataloader')
    wandb_logger = None
    if cfg.wandb.enable and not cfg.fast_dev_run:
        wandb_logger = lightning.pytorch.loggers.WandbLogger(
            entity=cfg.wandb.entity,
            name=cfg.wandb.name,
            project=cfg.wandb.project,
            log_model=False,
            save_dir = str(save_dir)
        )
        print(f"Wandb ID: {wandb_logger.version}")
    pretrain_epochs = cfg.get("pretrain_epochs", 100)
    load_pretrain_epochs = cfg.get("load_pretrain_epochs", 1000)
    pretrain_ckpt_path = save_dir / f"pretrain_epoch={str(int(load_pretrain_epochs)-1)}.ckpt"    
        # 2) If user wants pretrain stage0

    print("Hey, we just loaded the pretrained stage.")
    pretrain_loader = TrainDataLoader(
            dataset=Cached(transformed_data),  # or a subset
            batch_size=cfg["batch_size"],
            stack_fn=batchify,
            transform=training_splitter,
            # maybe no transform if you only want direct autoencoder, or same transform
            num_batches_per_epoch=cfg["num_batches_per_epoch"])
    pretrain_callbacks = [
        ModelCheckpoint(
            dirpath= save_dir,
            monitor="pretrain_loss",
            mode="min",
            filename="pretrain_{epoch}",
            save_top_k=-1,               # Save all checkpoints
            every_n_epochs=100,           # Save every 100 epochs
            save_on_train_epoch_end=True
        ),
        RichProgressBar(),
    ]
    pretrain_trainer = pl.Trainer(
        logger=wandb_logger,  # <--- important
        default_root_dir=str(save_dir),
        max_epochs=cfg.get("pretrain_epochs", 25),
        callbacks=pretrain_callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,        
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=100,
        precision=32,
    )
    if cfg.get("do_pretrain", False):
        print('pretrain_ckpt_path',pretrain_ckpt_path)
        if pretrain_ckpt_path.exists():
            model=load_pretrained_model(model, pretrain_ckpt_path, device)
            if load_pretrain_epochs == pretrain_epochs:    
                pretrain_metrics = evaluate_autoencoder(cfg, model, dataset.test,transformation ,save_dir, wandb_logger, num_samples=cfg["num_samples"])
            else:
                model.pretrain_mode = True
                pretrain_trainer.fit(model, train_dataloaders=pretrain_loader)  # your DataLoader
                # Save or use best checkpoint
                best_pretrain_ckpt = pretrain_callbacks[0].best_model_path
                model = model.to(device)
                #evaluate_autoencoder(cfg, model, dataset.test,transformation ,save_dir, wandb_logger, num_samples=cfg["num_samples"])
                # Optionally load best checkpoint to continue from that
                if best_pretrain_ckpt:
                    model = model.load_from_checkpoint(best_pretrain_ckpt)
        else:
            # Enable pretrain mode
            print("Pretraining model stage")
            model.pretrain_mode = True
            # Pretrain trainer
            pretrain_trainer.fit(model, train_dataloaders=pretrain_loader)  # your DataLoader
            # Save or use best checkpoint
            best_pretrain_ckpt = pretrain_callbacks[0].best_model_path
            model = model.to(device)
            #pretrain_metrics = evaluate_autoencoder(cfg, model, dataset.test,transformation ,save_dir, wandb_logger, num_samples=cfg["num_samples"])
            # Optionally load best checkpoint to continue from that
            if best_pretrain_ckpt:
                model = model.load_from_checkpoint(best_pretrain_ckpt)
    # with open( save_dir / "pretrain_res.yaml", "w") as fp:
    #     yaml.dump(
    #         {"config": config_dict, "pretrain_metrics": pretrain_metrics, },
    #         fp,
    #     )
    # Now disable pretrain
    
    # test_pretrain_model(cfg, model, test_loader, device, save_dir)
    model.pretrain_mode = False   
    diff_callbacks = []
    model = model.to(device)
    print('num_rolling_evals',num_rolling_evals)
    if cfg["use_validation_set"]:
        idx=1
        transformed_data = transformation.apply(training_data, is_train=True)
        train_val_splitter = OffsetSplitter(
            offset=-cfg["prediction_length"] * num_rolling_evals
        )
        _, val_gen = train_val_splitter.split(training_data)
        val_data = val_gen.generate_instances(
            cfg["prediction_length"], num_rolling_evals
        )
        print('Hey, we load the validation set')
        subset_fraction = 0.08
        num_instances = int(len(dataset.test) * subset_fraction)
        num_val = int(len(val_data) * subset_fraction)
        # If dataset.test is indexable (like a list), you can do:
        sampled_test_dataset = random.sample(list(dataset.test), num_instances)
        sampled_val_data = random.sample(list(val_data), num_val)
        # Then pass sampled_test_dataset to your EvaluateCallback:
        diff_callbacks = [
            EvalDiffusionCallback(
                context_length=cfg["context_length"],
                prediction_length=cfg["prediction_length"],
                sampler=cfg["sampler"],
                sampler_kwargs=cfg["sampler_params"],
                num_samples=cfg["num_samples"],
                model=model,
                transformation=transformation,
                test_loader = test_loader,
                val_dataset=sampled_val_data,
                save_dir = str(save_dir),
                eval_every=100,
            )
        ]
    else:
        idx=0
        transformed_data = transformation.apply(training_data, is_train=True)
    dataset_name = cfg["dataset"]
    log_monitor = "diffusion_loss"
    data_loader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=cfg["num_batches_per_epoch"],
    )

    print('save_dir',save_dir)
    checkpoint_callback = ModelCheckpoint(
        dirpath= str(save_dir),
        save_top_k=-1,               # Save all checkpoints
        every_n_epochs=100,           # Save every 100 epochs
        monitor=f"{log_monitor}",
        mode="min",
        filename="diff_{epoch:03d}",
        save_last=True,
        #save_weights_only=True,
    )
    diff_callbacks.append(checkpoint_callback)
    diff_callbacks.append(RichProgressBar())

    #plot_first(data_loader,wandb_logger,save_dir,name="original_test_sample")
    diff_trainer = pl.Trainer(
        logger=wandb_logger,
        default_root_dir=save_dir,
        check_val_every_n_epoch=100,#cfg.eval_every,
        max_epochs=cfg["max_epochs"],
        callbacks=diff_callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=False,        
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=50,
        precision=16,
    )

    
    config_epoch = str(int(cfg["max_epochs"])-1)
    
    print('dataset_name: ',dataset_name)

    diffusion_ckpt_path = save_dir / f"diff_epoch_{config_epoch}.ckpt"
    print('diffusion_ckpt_path: ',diffusion_ckpt_path)
    
    if diffusion_ckpt_path.exists():
        logger.info(f"Loading {diffusion_ckpt_path}.")
        model=load_pretrained_model(model, diffusion_ckpt_path, device)
    else:
        diff_trainer.fit(model,  train_dataloaders=data_loader)
        best_file_path = diff_callbacks[idx].best_model_path
        if best_file_path:
            model = model.load_from_checkpoint(best_file_path)
    model = model.to(device)
    logger.info("Diffusion Training completed.")

    # metrics = (evaluate_guidance(cfg, model, dataset.test,transformation ,save_dir, wandb_logger, num_samples=cfg["num_samples"]) if cfg.get("do_final_eval", True) else "Final eval not performed")
    # with open( save_dir / "results.yaml", "w") as fp:
    #     yaml.dump(
    #         {
    #             "config": config_dict,
    #             "metrics": metrics,
    #         },
    #         fp,
    #     )


@hydra.main(version_base="1.3", config_path="./configs", config_name=None)
def main(cfg: DictConfig):
    run_training(cfg)

if __name__ == "__main__":
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)
    main()
