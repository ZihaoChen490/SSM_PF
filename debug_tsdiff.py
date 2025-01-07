
from omegaconf import DictConfig
from utils import create_splitter
from data_utils import prepare_dataset_and_transforms
from gluonts.dataset.split import OffsetSplitter
from gluonts.dataset.loader import TrainDataLoader
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from gluonts.evaluation import make_evaluation_predictions, Evaluator
from gluonts.dataset.field_names import FieldName
from pytorch_lightning.callbacks import ModelCheckpoint,RichProgressBar
from pathlib import Path
import lightning
import logging
import hydra
from callback import EvaluateCallback
import torch
import pytorch_lightning as pl


def debug_tsdiff(cfg: DictConfig):

    training_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    

    num_rolling_evals = int(len(dataset.test) / len(dataset.train))

    training_splitter = create_splitter(
        past_length=cfg["context_length"] + max(model.lags_seq),
        future_length=cfg["prediction_length"],
        mode="train",
    )

    callbacks = []
    
    if cfg["use_validation_set"]:
        transformed_data = transformation.apply(training_data, is_train=True)
        train_val_splitter = OffsetSplitter(
            offset=-cfg["prediction_length"] * num_rolling_evals
        )
        _, val_gen = train_val_splitter.split(training_data)
        val_data = val_gen.generate_instances(
            cfg["prediction_length"], num_rolling_evals
        )
        callbacks = [
            EvaluateCallback(
                context_length=cfg["context_length"],
                prediction_length=cfg["prediction_length"],
                sampler=cfg["sampler"],
                sampler_kwargs=cfg["sampler_params"],
                num_samples=cfg["num_samples"],
                model=model,
                transformation=transformation,
                test_dataset=dataset.test,
                val_dataset=val_data,
                eval_every=cfg["eval_every"],
            )
        ]
    else:
        transformed_data = transformation.apply(training_data, is_train=True)
    

    dataset_name = cfg["dataset"]
    log_monitor = "train_loss"
    filename = dataset_name + "-{epoch:03d}-{train_loss:.3f}"

    data_loader = TrainDataLoader(
        Cached(transformed_data),
        batch_size=cfg["batch_size"],
        stack_fn=batchify,
        transform=training_splitter,
        num_batches_per_epoch=cfg["num_batches_per_epoch"],
    )

    # raise ValueError("Stop here for debugging")
    checkpoint_callback = ModelCheckpoint(
        save_top_k=3,
        monitor=f"{log_monitor}",
        mode="min",
        filename=filename,
        save_last=True,
        save_weights_only=True,
    )
    callbacks.append(checkpoint_callback)
    callbacks.append(RichProgressBar())
    
    save_dir = Path.cwd() / cfg.log_dir / cfg.wandb.project / cfg.wandb.name
    save_dir.mkdir(parents=True, exist_ok=True)
    #log_first_batch_info(data_loader, save_dir)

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
        
    
    print('callbacks',callbacks)

    trainer = pl.Trainer(
        logger=wandb_logger,
        default_root_dir=str(save_dir),
        check_val_every_n_epoch=cfg.eval_every,
        max_epochs=cfg["max_epochs"],
        callbacks=callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,        
        accelerator="gpu" if torch.cuda.is_available() else None,
        devices=[int(cfg["device"].split(":")[-1])],
        enable_progress_bar=True,
        gradient_clip_val=cfg.get("gradient_clip_val", None),
        log_every_n_steps=20,
    )

    #ckpt_path = save_dir / filename
    trainer.fit(
        model,       train_dataloaders=data_loader,
        ckpt_path=cfg.ckpt_path,    )
    

@hydra.main(version_base="1.3", config_path="./config/uncond", config_name="train_electricity.yaml")
def main(cfg: DictConfig):
    debug_tsdiff(cfg)

if __name__ == "__main__":
    logger = logging.getLogger(__file__)
    logger.setLevel(logging.INFO)
    main()

