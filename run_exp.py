import logging
import copy
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
import lightning
import hydra
from lightning.pytorch.callbacks import ModelCheckpoint, ModelSummary

from data import Dataset,TimeSeriesPairWrapper, Compose, RandomCrop, Normalize, Jittering, Scaling, TimeWarping, WindowSlicing, Permutation, MagnitudeWarping, Reverse, TimeShift, TimeMasking, FrequencyMasking, NewTimeSeriesPairWrapper
from transformer import CausalTransformer, LatentDiffusionTransformer, CausalTransformerDecoder
from blade_scheduler import Blade_NoiseScheduler as NoiseScheduler
from utils import take_per_row, hierarchical_contrastive_loss, split_with_nan, centerize_vary_length_series
from byol import DiffusionBYOL
from einops import rearrange
from sklearn.decomposition import PCA
import torch
from src.callback.transforms import RevInCB
from src.callback.patch_mask import PatchCB
from datautils import get_dls, load_UCR
from train import TransposeDataset,  Trainer

import tasks
import numpy as np

from torch.utils.data import TensorDataset

       


def run_training(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    
    log = logging.getLogger(__name__)

    print(cfg)
    # prepare dataset
    train_dataset = Dataset(**cfg.dataset,
        split="train",)
    mean, std = train_dataset.get_mean_std()

    test_dataset = Dataset(
        **cfg.dataset,
        split="test",)

    train_data, train_labels, test_data, test_labels = load_UCR(cfg.dataset.name)

    assert train_data.ndim == 3
    
    # Set default iteration count based on the size of the dataset
    if cfg.epochs is None:
        cfg.epochs = 200 if train_data.size <= 100000 else 600

    # Optionally split the data based on max_train_length (for large time series)
    if cfg.max_train_length is not None:
        sections = train_data.shape[1] // cfg.max_train_length
        print(f'Sections: {sections}')
        if sections >= 2:
            train_data = np.concatenate(split_with_nan(train_data, sections, axis=1), axis=0)

    # Preprocess: Handle temporal missing data and centerize sequences
    temporal_missing = np.isnan(train_data).all(axis=-1).any(axis=0)
    if temporal_missing[0] or temporal_missing[-1]:
        train_data = centerize_vary_length_series(train_data)

    # Remove completely missing sequences
    train_data = train_data[~np.isnan(train_data).all(axis=2).all(axis=1)]
    
    # Create a PyTorch dataset and DataLoader
    train_dataset = TensorDataset(torch.from_numpy(train_data).float())
    print(f'Training dataset size: {len(train_dataset)}')
    

    
    
        
    
    # transform = Compose([
    #     RandomCrop(cfg.encoder.sequence_len),
    #     #Normalize(mean, std),
    # ])
    
    # # Create a list of augmentations
    # time_series_transforms = [
    #     Jittering(sigma=0.03),
    #     Scaling(sigma=0.1),
    #     TimeWarping(sigma=0.2),
    #     WindowSlicing(slice_ratio=0.9),
    #     Permutation(n_segments=4),
    #     MagnitudeWarping(sigma=0.2),
    #     #RandomCrop(size=50),
    #     TimeMasking(mask_ratio=0.2),
    #     FrequencyMasking(mask_ratio=0.2),
    #     Reverse(),
    #     TimeShift(shift_max=0.1),
    # ]

    # train_dataset = TimeSeriesPairWrapper(**cfg.dataset,split="train",    transform=transform,    transform_list=time_series_transforms)   
    # train_dataset.transform = transform
    # test_dataset.transform = transform
    # #test_dataset=TransposeDataset(test_dataset)
    # ssl_train_loader = DataLoader(train_dataset,    shuffle=True,    batch_size=cfg.batch_size,    num_workers=cfg.num_workers,    drop_last=True,    persistent_workers=True)

    #dls = get_dls(cfg)
    # Create SSL DataLoaders
    # train_dataset =  NewTimeSeriesPairWrapper(dls.train.dataset, transform_list=time_series_transforms)
    # test_dataset = dls.test.dataset
    #test_dataset = TransposeDataset(dls.test.dataset)

    # x,target = dls.train.dataset[0]

    x , target = test_dataset[1]
    print('x:',x.shape, 'target:',target)
    channels = x.shape[0]
    print('channels:', channels)
    # # Example: Applying a specific transform by index
    # transform_index = 0  # Choose an action index
    # augmented_data = time_series_transforms[transform_index](input_time_series)

    try:
        num_classes = len(train_dataset.metadata["class_values"])
    except:
        num_classes = cfg.target_points
    print('num_classes:',num_classes)

    encoder = CausalTransformer(**cfg.encoder, num_classes=num_classes, channels=channels)
    decoder =CausalTransformerDecoder(**cfg.decoder, channels=channels)
    denoiser = LatentDiffusionTransformer(**cfg.denoiser)
    noise_scheduler = NoiseScheduler(
        num_timesteps=cfg.denoiser.steps,
        **cfg.noise_scheduler,
        )
    model = DiffusionBYOL(encoder, decoder, denoiser, noise_scheduler)



    
    
    ssl_train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=min(cfg.batch_size, len(train_dataset)),
        num_workers=cfg.num_workers,
        drop_last=True,
        persistent_workers=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=min(cfg.batch_size, len(train_dataset)),
        shuffle=True,
        drop_last=True
    )

    log.info(f"Training on {len(ssl_train_loader) * cfg.batch_size} samples")

    val_loader = DataLoader(
        test_dataset,
        drop_last=False,
        shuffle=False,
        batch_size=cfg.get("eval_batch_size", cfg.batch_size), 
        num_workers=2,
        persistent_workers=True,
    )

    lr = cfg.base_lr * cfg.batch_size * torch.cuda.device_count()
    #optimizer = Adam(model.trainable_parameters(), lr=lr, weight_decay=cfg.weight_decay)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=lr)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_decay_epochs, gamma=cfg.lr_decay_rate)

    wrapper = Trainer(
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        cfg=OmegaConf.to_container(cfg),
        
    )

    wandb = None
    if cfg.wandb.enable and not cfg.fast_dev_run:
        wandb = lightning.pytorch.loggers.WandbLogger(
            entity=cfg.wandb.entity,
            name=cfg.wandb.name,
            project=cfg.wandb.project,
            log_model=False,
        )
        print(f"Wandb ID: {wandb.version}")
        
    

        
    #save_callback = SaveModelCallback(save_interval=save_interval, save_path=save_path, model=model, optimizer=optimizer)
    callbacks = [
        #RevInCB(channels, denorm=False, affine=False),
        # PatchCB(patch_len=cfg.patch_len, stride=cfg.stride),
        ModelCheckpoint(
            save_last=True,
            every_n_epochs=cfg.eval_epochs,
        ),
        ModelSummary(max_depth=3),
    ]
    #trainer = Trainer(model,optimizer,lr_scheduler, cfg)

    trainer = lightning.Trainer(
        logger=wandb,
        default_root_dir=cfg.log_dir,
        check_val_every_n_epoch=cfg.eval_epochs,
        max_epochs=cfg.epochs,
        callbacks=callbacks,
        num_sanity_val_steps=cfg.num_sanity_val_steps,
        fast_dev_run=cfg.fast_dev_run,
        accelerator="gpu",
        gradient_clip_val=1.0,
        log_every_n_steps=1,
    )

    for logger in trainer.loggers:
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    # To resume from a checkpoint rather than training from scratch,
    # set ckpt_path on the command line.
    trainer.fit(
        wrapper,
        ssl_train_loader,
        val_loader,
        ckpt_path=cfg.ckpt_path,
    )
    out, eval_res = tasks.eval_classification(model, train_data, train_labels, test_data, test_labels, eval_protocol='svm')    
    # if cfg.eval:
    #     if task_type == 'classification':
    #         out, eval_res = tasks.eval_classification(model, train_data, train_labels, test_data, test_labels, eval_protocol='svm')
    #     elif task_type == 'forecasting':
    #         out, eval_res = tasks.eval_forecasting(model, data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols)
    #     elif task_type == 'anomaly_detection':
    #         out, eval_res = tasks.eval_anomaly_detection(model, all_train_data, all_train_labels, all_train_timestamps, all_test_data, all_test_labels, all_test_timestamps, delay)
    #     elif task_type == 'anomaly_detection_coldstart':
    #         out, eval_res = tasks.eval_anomaly_detection_coldstart(model, all_train_data, all_train_labels, all_train_timestamps, all_test_data, all_test_labels, all_test_timestamps, delay)
    #     else:
    #         assert False
    #     pkl_save(f'{run_dir}/out.pkl', out)
    #     pkl_save(f'{run_dir}/eval_res.pkl', eval_res)
    #     print('Evaluation result:', eval_res)

    # print("Finished.")

@hydra.main(version_base="1.3", config_path="./config", config_name="ucr_train.yaml")
def main(cfg: DictConfig):
    run_training(cfg)

if __name__ == "__main__":
    main()






# class SaveModelCallback(Callback):
#     def __init__(self, save_interval, save_path, model, optimizer=None):
#         self.save_interval = save_interval  # Interval at which to save the model (e.g., every N steps)
#         self.save_path = save_path  # Directory where the model will be saved
#         self.model = model  # The model to save
#         self.optimizer = optimizer  # Optional: save optimizer state as well

#     def on_batch_end(self, trainer, pl_module):
#         """Save the model at specified intervals."""
#         if trainer.global_step % self.save_interval == 0:
#             # Save model and optimizer state
#             save_model(
#                 path=f"{self.save_path}/model_step_{trainer.global_step}.pth",
#                 model=self.model,
#                 opt=self.optimizer
#             )
#             print(f"Model saved at step {trainer.global_step}")

#     def on_epoch_end(self, trainer, pl_module):
#         """Optionally save at the end of each epoch as well."""
#         save_model(
#             path=f"{self.save_path}/model_epoch_{trainer.current_epoch}.pth",
#             model=self.model,
#             opt=self.optimizer
#         )
#         print(f"Model saved at epoch {trainer.current_epoch}")