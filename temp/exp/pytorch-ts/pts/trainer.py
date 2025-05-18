# src/custom_trainer.py (or embed this class in main.py)
import time
import os
from pathlib import Path
from typing import List, Optional, Union
import logging  # Added for trainer specific logging

from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from gluonts.core.component import validated

import wandb

# It's good practice for a reusable class like Trainer to have its own logger
# or to be passed a logger instance. For simplicity here, using a basic logger.
trainer_log = logging.getLogger(__name__)

import logging
from pathlib import Path
from typing import Optional, Union, List, Tuple, Iterator, Any

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from tqdm.auto import tqdm
from gluonts.core.component import validated # Assuming this is from gluonts

# --- W&B ---
import wandb # Assuming wandb is globally available or passed appropriately

# It's good practice to have a logger specific to the trainer or passed to it.
# For this example, I'll define one here. In a larger project, it might be configured elsewhere.
trainer_log = logging.getLogger(__name__)
# Basic configuration for the logger if it's not configured by Hydra/main script
if not trainer_log.hasHandlers():
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    trainer_log.addHandler(handler)
    trainer_log.setLevel(logging.INFO)


class Trainer:
    @validated()
    def __init__(
            self,
            epochs: int = 50,
            batch_size: int = 32, # Note: batch_size is used by DataLoader, not directly in Trainer loop logic
            num_batches_per_epoch: int = 50,
            learning_rate: float = 1e-4,
            weight_decay: float = 1e-6,
            maximum_learning_rate: float = 1e-4,  # For OneCycleLR
            clip_gradient: Optional[float] = None,
            device: Optional[Union[torch.device, str]] = None,
            log_every_n_batches: int = 1, # For logging batch loss to wandb
            val_num_batches_per_epoch: Optional[int] = None, # Number of batches for validation

            # Early Stopping Parameters
            early_stopping_enabled: bool = True,
            early_stopping_patience: int = 10,
            early_stopping_metric: str = "val_loss_epoch", # Metric to monitor
            early_stopping_min_delta: float = 0.0001, # Minimum change to qualify as improvement
            early_stopping_mode: str = "min", # "min" for loss, "max" for accuracy
            save_best_model: bool = True, # Save the model that achieves the best validation metric
            # New parameter for loading from checkpoint
            checkpoint_path: Optional[Union[str, Path]] = None,

            **kwargs,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size # batch_size is typically handled by DataLoader construction
        self.num_batches_per_epoch = num_batches_per_epoch
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.maximum_learning_rate = maximum_learning_rate
        self.clip_gradient = clip_gradient
        self.device = torch.device(device) if isinstance(device, str) else device
        self.log_every_n_batches = log_every_n_batches
        self.val_num_batches_per_epoch = val_num_batches_per_epoch

        # Early stopping attributes
        self.early_stopping_enabled = early_stopping_enabled
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_metric = early_stopping_metric
        self.early_stopping_min_delta = early_stopping_min_delta
        if early_stopping_mode not in ["min", "max"]:
            raise ValueError("early_stopping_mode must be 'min' or 'max'")
        self.early_stopping_mode = early_stopping_mode
        self.save_best_model = save_best_model

        self.kwargs = kwargs # Store other kwargs if needed

        # Initialize early stopping state
        self.epochs_no_improve = 0
        self.best_metric_val = float('inf') if self.early_stopping_mode == "min" else float('-inf')
        self.early_stopping_triggered = False
        self.best_model_path = None

        if checkpoint_path:
            self.checkpoint_path = Path(checkpoint_path)
        else:
            self.checkpoint_path = None


    def __call__(
            self,
            net: nn.Module,
            train_iter: Iterator, # DataLoader is an iterator
            validation_iter: Optional[Iterator] = None, # DataLoader is an iterator
    ) -> None:
        """
        Trains the network.

        Args:
            net: The neural network to train.
            train_iter: DataLoader for training data.
            validation_iter: Optional DataLoader for validation data.
        """

        # --- Load from Checkpoint if path is provided ---
        if self.checkpoint_path is not None:
            if self.checkpoint_path.exists():
                trainer_log.info(f"Loading model from checkpoint: {self.checkpoint_path}")
                try:
                    # Load state dict, ensuring it's mapped to the correct device
                    state_dict = torch.load(self.checkpoint_path, map_location=self.device)
                    net.load_state_dict(state_dict)
                    net.eval()  # Set to evaluation mode
                    trainer_log.info(f"Model successfully loaded from {self.checkpoint_path} and set to eval mode.")
                    return net  # Return the loaded predictor
                except Exception as e:
                    trainer_log.error(f"Failed to load model from {self.checkpoint_path}: {e}")
                    trainer_log.warning("Proceeding with training from scratch as checkpoint loading failed.")
                    # Fall through to training if loading fails (optional behavior, could also raise error)
            else:
                trainer_log.warning(
                    f"Checkpoint path {self.checkpoint_path} not found. Proceeding with training from scratch.")
                if train_iter is None:  # If trying to load only, and it fails, this is an issue.
                    raise FileNotFoundError(
                        f"Checkpoint {self.checkpoint_path} not found and no training data provided.")



        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        trainer_log.info(f"Training on device: {self.device}")
        net.to(self.device)

        optimizer = Adam(
            net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

        # Ensure steps_per_epoch is at least 1 for OneCycleLR
        steps_per_epoch_for_scheduler = max(1, self.num_batches_per_epoch)
        lr_scheduler = OneCycleLR(
            optimizer,
            max_lr=self.maximum_learning_rate,
            steps_per_epoch=steps_per_epoch_for_scheduler,
            epochs=self.epochs,
            pct_start = 0.5,
        )

        global_step = 0 # For WandB step logging

        # Base path for model checkpoints (relative to Hydra's output directory)
        # Hydra typically changes os.getcwd() to the output directory
        base_checkpoint_dir = Path(os.getcwd())
        epoch_checkpoints_dir = base_checkpoint_dir / "model_checkpoints_per_epoch"
        epoch_checkpoints_dir.mkdir(parents=True, exist_ok=True)
        if self.save_best_model and self.early_stopping_enabled:
            self.best_model_path = base_checkpoint_dir / "best_model.pth"


        for epoch_no in range(self.epochs):
            tic = time.time() # Start epoch timer
            cumm_epoch_loss_train = 0.0
            processed_batches_train = 0
            net.train() # Set network to training mode

            # Training loop for one epoch
            with tqdm(train_iter, total=self.num_batches_per_epoch,
                      desc=f"Epoch {epoch_no + 1}/{self.epochs} Training", unit="batch") as it:
                for batch_no, data_entry in enumerate(it, start=1):
                    optimizer.zero_grad()

                    try:
                        # Move data to device
                        inputs = [v.to(self.device) for v in data_entry.values()]
                        output = net(*inputs) # Forward pass
                    except Exception as e:
                        trainer_log.error(f"Error during forward pass or data moving in training batch {batch_no}: {e}")
                        continue # Skip batch

                    # Assuming loss is the first output or the only output
                    loss = output[0] if isinstance(output, (list, tuple)) else output

                    if torch.isnan(loss):
                        trainer_log.warning(f"NaN loss encountered at epoch {epoch_no + 1}, batch {batch_no}. Stopping training.")
                        if wandb.run: wandb.finish(exit_code=1) # Mark run as failed
                        self.early_stopping_triggered = True # Ensure loop termination
                        return # Exit training call

                    cumm_epoch_loss_train += loss.item()
                    processed_batches_train += 1
                    avg_epoch_loss_so_far = cumm_epoch_loss_train / processed_batches_train
                    it.set_postfix({"avg_loss": f"{avg_epoch_loss_so_far:.4f}"}, refresh=True)

                    loss.backward() # Backpropagation
                    if self.clip_gradient is not None:
                        nn.utils.clip_grad_norm_(net.parameters(), self.clip_gradient)

                    optimizer.step()
                    lr_scheduler.step() # Step OneCycleLR scheduler
                    global_step += 1

                    # Log batch metrics to WandB
                    if wandb.run and global_step % self.log_every_n_batches == 0:
                        try:
                            current_lr = lr_scheduler.get_last_lr()[0]
                            wandb.log({
                                "train_batch_loss": loss.item(),
                                "learning_rate": current_lr,
                                "epoch_fractional": epoch_no + (batch_no / self.num_batches_per_epoch),
                            }, step=global_step)
                        except Exception as e:
                            trainer_log.error(f"Wandb step logging failed: {e}")

                    # Stop epoch if num_batches_per_epoch is reached
                    if processed_batches_train >= self.num_batches_per_epoch:
                        break

            final_avg_epoch_loss_train = cumm_epoch_loss_train / processed_batches_train if processed_batches_train > 0 else 0.0

            # Validation loop for one epoch
            current_val_metric = None # Initialize for this epoch
            if validation_iter is not None and self.val_num_batches_per_epoch is not None and self.val_num_batches_per_epoch > 0:
                cumm_epoch_loss_val = 0.0
                processed_batches_val = 0
                net.eval() # Set network to evaluation mode

                total_val_batches_to_run = self.val_num_batches_per_epoch
                with tqdm(validation_iter, total=total_val_batches_to_run, colour="green",
                          desc=f"Epoch {epoch_no + 1}/{self.epochs} Validation", unit="batch") as it_val:
                    for batch_no_val, data_entry_val in enumerate(it_val, start=1):
                        try:
                            inputs_val = [v.to(self.device) for v in data_entry_val.values()]
                            with torch.no_grad(): # Disable gradient calculations
                                output_val = net(*inputs_val)
                        except Exception as e:
                            trainer_log.error(f"Error during forward pass or data moving in validation batch {batch_no_val}: {e}")
                            continue # Skip batch

                        loss_val = output_val[0] if isinstance(output_val, (list, tuple)) else output_val

                        if not torch.isnan(loss_val):
                            cumm_epoch_loss_val += loss_val.item()
                            processed_batches_val += 1

                        if processed_batches_val > 0:
                            avg_epoch_loss_val_so_far = cumm_epoch_loss_val / processed_batches_val
                            it_val.set_postfix({"avg_val_loss": f"{avg_epoch_loss_val_so_far:.4f}"}, refresh=True)

                        if processed_batches_val >= total_val_batches_to_run:
                            break

                if processed_batches_val > 0:
                    current_val_metric = cumm_epoch_loss_val / processed_batches_val
                else: # No validation batches were processed successfully
                    current_val_metric = float('inf') if self.early_stopping_mode == "min" else float('-inf')


            toc = time.time() # End epoch timer
            epoch_duration = toc - tic

            # Log epoch metrics
            epoch_log_data = {
                "epoch_num": epoch_no + 1,
                "train_loss_epoch": final_avg_epoch_loss_train,
                "epoch_duration_secs": epoch_duration,
            }
            if current_val_metric is not None:
                epoch_log_data[self.early_stopping_metric] = current_val_metric # e.g., "val_loss_epoch"

            trainer_log.info(
                f"Epoch {epoch_no + 1}/{self.epochs} finished in {epoch_duration:.2f}s. "
                f"Avg Train Loss: {final_avg_epoch_loss_train:.4f}" +
                (f", Avg {self.early_stopping_metric}: {current_val_metric:.4f}" if current_val_metric is not None else "")
            )

            # --- Save Model Checkpoint Per Epoch ---
            epoch_model_save_path = epoch_checkpoints_dir / f"model_epoch_{epoch_no + 1}.pth"
            try:
                torch.save(net.state_dict(), epoch_model_save_path)
                trainer_log.info(f"Epoch {epoch_no + 1} model saved to {epoch_model_save_path}")
                epoch_log_data["model_checkpoint_path"] = str(epoch_model_save_path)
            except Exception as e:
                trainer_log.error(f"Failed to save model checkpoint for epoch {epoch_no + 1}: {e}")

            if wandb.run:
                try:
                    wandb.log(epoch_log_data, step=global_step) # Log against global_step
                except Exception as e:
                    trainer_log.error(f"Wandb epoch logging failed for epoch {epoch_no + 1}: {e}")

            # --- Early Stopping Logic ---
            if self.early_stopping_enabled and current_val_metric is not None:
                improved = False
                if self.early_stopping_mode == "min":
                    if current_val_metric < self.best_metric_val - self.early_stopping_min_delta:
                        improved = True
                elif self.early_stopping_mode == "max": # "max" mode
                    if current_val_metric > self.best_metric_val + self.early_stopping_min_delta:
                        improved = True

                if improved:
                    self.best_metric_val = current_val_metric
                    self.epochs_no_improve = 0
                    trainer_log.info(
                        f"Validation metric improved to {self.best_metric_val:.4f} at epoch {epoch_no + 1}."
                    )
                    if self.save_best_model and self.best_model_path:
                        try:
                            torch.save(net.state_dict(), self.best_model_path)
                            trainer_log.info(f"Best model saved to {self.best_model_path}")
                            if wandb.run:
                                wandb.run.summary["best_val_metric"] = self.best_metric_val
                                wandb.run.summary["best_model_epoch"] = epoch_no + 1
                                wandb.run.summary["best_model_path"] = str(self.best_model_path)
                                # Optionally, save as a W&B artifact for the best model
                                # best_model_artifact = wandb.Artifact(f'best-model-{wandb.run.id}', type='model')
                                # best_model_artifact.add_file(str(self.best_model_path))
                                # wandb.log_artifact(best_model_artifact, aliases=["best", f"epoch_{epoch_no+1}"])
                        except Exception as e:
                            trainer_log.error(f"Failed to save best model at epoch {epoch_no + 1}: {e}")
                else:
                    self.epochs_no_improve += 1
                    trainer_log.info(
                        f"Validation metric did not improve for {self.epochs_no_improve} epoch(s). "
                        f"Best so far: {self.best_metric_val:.4f}."
                    )

                if self.epochs_no_improve >= self.early_stopping_patience:
                    trainer_log.info(
                        f"Early stopping triggered after {self.early_stopping_patience} epochs "
                        f"without improvement on '{self.early_stopping_metric}'. "
                        f"Best value was {self.best_metric_val:.4f}."
                    )
                    self.early_stopping_triggered = True
                    break # Exit training loop

            if self.early_stopping_triggered: # Check again in case of NaN loss exit
                break

        trainer_log.info("Training completed.")
        if self.early_stopping_triggered:
            trainer_log.info(f"Training was stopped early. Best validation metric ({self.early_stopping_metric}): {self.best_metric_val:.4f}")
        if self.save_best_model and self.best_model_path and self.best_model_path.exists():
            trainer_log.info(f"The best model (based on early stopping) is saved at: {self.best_model_path}")






# class Trainer:
#     @validated()
#     def __init__(
#             self,
#             epochs: int = 100,
#             batch_size: int = 32,
#             num_batches_per_epoch: int = 50,
#             learning_rate: float = 1e-3,
#             weight_decay: float = 1e-6,
#             maximum_learning_rate: float = 1e-2,  # For OneCycleLR
#             clip_gradient: Optional[float] = None,
#             device: Optional[Union[torch.device, str]] = None,
#             log_every_n_batches: int = 1,
#             val_num_batches_per_epoch: Optional[int] = None,  # Added from your main.py
#             **kwargs,  # Allow other kwargs like patience, early_stopping_metric
#     ) -> None:
#         self.epochs = epochs
#         self.batch_size = batch_size
#         self.num_batches_per_epoch = num_batches_per_epoch
#         self.learning_rate = learning_rate
#         self.weight_decay = weight_decay
#         self.maximum_learning_rate = maximum_learning_rate
#         self.clip_gradient = clip_gradient
#         self.device = device
#         self.log_every_n_batches = log_every_n_batches
#         self.val_num_batches_per_epoch = val_num_batches_per_epoch
#         # Store other kwargs if needed, e.g., for early stopping logic if added later
#         self.kwargs = kwargs
#
#     def __call__(
#             self,
#             net: nn.Module,
#             train_iter: DataLoader,
#             validation_iter: Optional[DataLoader] = None,
#     ) -> None:
#         # Ensure network is on the correct device
#         net.to(self.device)
#
#         optimizer = Adam(
#             net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
#         )
#
#         lr_scheduler = OneCycleLR(
#             optimizer,
#             max_lr=self.maximum_learning_rate,
#             steps_per_epoch=self.num_batches_per_epoch,
#             epochs=self.epochs,
#         )
#
#         global_step = 0
#
#         for epoch_no in range(self.epochs):
#             tic = time.time()
#             cumm_epoch_loss = 0.0
#             last_batch_no_train = 0
#             net.train()
#
#             with tqdm(train_iter, total=self.num_batches_per_epoch,
#                       desc=f"Epoch {epoch_no + 1}/{self.epochs} Training") as it:
#                 for batch_no, data_entry in enumerate(it, start=1):
#                     optimizer.zero_grad()
#
#                     inputs = [v.to(self.device) for v in data_entry.values()]
#                     output = net(*inputs)
#
#                     loss = output[0] if isinstance(output, (list, tuple)) else output
#
#                     if torch.isnan(loss):
#                         trainer_log.warning(
#                             f"NaN loss encountered at epoch {epoch_no + 1}, batch {batch_no}. Stopping training.")
#                         if wandb.run: wandb.finish(exit_code=1)
#                         return
#
#                     cumm_epoch_loss += loss.item()
#                     avg_epoch_loss_so_far = cumm_epoch_loss / batch_no
#                     it.set_postfix({"avg_loss": f"{avg_epoch_loss_so_far:.4f}"}, refresh=True)
#
#                     loss.backward()
#                     if self.clip_gradient is not None:
#                         nn.utils.clip_grad_norm_(net.parameters(), self.clip_gradient)
#
#                     optimizer.step()
#                     lr_scheduler.step()
#                     global_step += 1
#                     last_batch_no_train = batch_no
#
#                     if wandb.run and batch_no % self.log_every_n_batches == 0:
#                         try:
#                             current_lr = lr_scheduler.get_last_lr()[0]
#                             wandb.log({
#                                 "train_batch_loss": loss.item(),
#                                 "learning_rate": current_lr,
#                                 "epoch_fractional": epoch_no + (batch_no / self.num_batches_per_epoch),
#                             }, step=global_step)
#                         except Exception as e:
#                             trainer_log.error(f"Wandb step logging failed: {e}")
#
#                     if self.num_batches_per_epoch == batch_no:
#                         break
#
#             final_avg_epoch_loss_train = cumm_epoch_loss / last_batch_no_train if last_batch_no_train > 0 else 0.0
#
#             final_avg_epoch_loss_val = None
#             if validation_iter is not None and self.val_num_batches_per_epoch is not None and self.val_num_batches_per_epoch > 0:
#                 cumm_epoch_loss_val = 0.0
#                 val_batch_count = 0
#                 net.eval()
#
#                 # Determine total validation batches: use self.val_num_batches_per_epoch
#                 total_val_batches_to_run = self.val_num_batches_per_epoch
#
#                 with tqdm(validation_iter, total=total_val_batches_to_run, colour="green",
#                           desc=f"Epoch {epoch_no + 1}/{self.epochs} Validation") as it_val:
#                     for batch_no_val, data_entry_val in enumerate(it_val, start=1):
#                         inputs_val = [v.to(self.device) for v in data_entry_val.values()]
#                         with torch.no_grad():
#                             output_val = net(*inputs_val)
#
#                         loss_val = output_val[0] if isinstance(output_val, (list, tuple)) else output_val
#
#                         if not torch.isnan(loss_val):
#                             cumm_epoch_loss_val += loss_val.item()
#                             val_batch_count += 1
#
#                         if val_batch_count > 0:
#                             avg_epoch_loss_val_so_far = cumm_epoch_loss_val / val_batch_count
#                             it_val.set_postfix({"avg_val_loss": f"{avg_epoch_loss_val_so_far:.4f}"}, refresh=True)
#
#                         if batch_no_val == total_val_batches_to_run:  # Process exactly val_num_batches_per_epoch
#                             break
#
#                 final_avg_epoch_loss_val = cumm_epoch_loss_val / val_batch_count if val_batch_count > 0 else 0.0
#
#             toc = time.time()
#             epoch_duration = toc - tic
#
#             epoch_metrics = {
#                 "epoch_num": epoch_no + 1,  # Use a distinct key for epoch number itself
#                 "train_loss_epoch": final_avg_epoch_loss_train,
#                 "epoch_duration_secs": epoch_duration,
#             }
#             if final_avg_epoch_loss_val is not None:
#                 epoch_metrics["val_loss_epoch"] = final_avg_epoch_loss_val
#
#             # --- Save Model Checkpoint ---
#             # Models are saved relative to Hydra's output directory (os.getcwd())
#             save_dir_path = Path(os.getcwd()) / "model_checkpoints_per_epoch"
#             save_dir_path.mkdir(parents=True, exist_ok=True)
#             save_path = save_dir_path / f"model_epoch_{epoch_no + 1}.pth"
#
#             try:
#                 torch.save(net.state_dict(), save_path)
#                 trainer_log.info(f"Epoch {epoch_no + 1} model saved to {save_path}")
#                 # Log path to wandb if active
#                 if wandb.run:
#                     epoch_metrics["model_saved_path_in_hydra_output"] = str(save_path)
#                     # Optionally, save as a W&B artifact
#                     # model_artifact = wandb.Artifact(f'model-{wandb.run.id}-epoch-{epoch_no+1}', type='model')
#                     # model_artifact.add_file(str(save_path))
#                     # wandb.log_artifact(model_artifact) #, aliases=[f"epoch_{epoch_no+1}"])
#
#             except Exception as e:
#                 trainer_log.error(f"Failed to save model checkpoint for epoch {epoch_no + 1} to {save_path}: {e}")
#
#             if wandb.run:
#                 try:
#                     # Log epoch metrics against global_step or epoch_num
#                     # Using global_step aligns with batch-level metrics if also logged per global_step
#                     wandb.log(epoch_metrics, step=global_step)
#                 except Exception as e:
#                     trainer_log.error(f"Wandb epoch logging failed for epoch {epoch_no + 1}: {e}")
#
#             trainer_log.info(
#                 f"Epoch {epoch_no + 1}/{self.epochs} finished in {epoch_duration:.2f}s. "
#                 f"Avg Train Loss: {final_avg_epoch_loss_train:.4f}" +
#                 (f", Avg Val Loss: {final_avg_epoch_loss_val:.4f}" if final_avg_epoch_loss_val is not None else "")
#             )
#         trainer_log.info("Training completed.")
#         pass
#
#


# import time
# import os  # <-- Import os
# from pathlib import Path  # <-- Import Path
# from typing import List, Optional, Union
#
# from tqdm.auto import tqdm
#
# import torch
# import torch.nn as nn
# from torch.optim import Adam
# from torch.optim.lr_scheduler import OneCycleLR
# from torch.utils.data import DataLoader
#
# from gluonts.core.component import validated
#
# import wandb  # <-- Import wandb
#
#
# class Trainer:
#     @validated()
#     def __init__(
#         self,
#         epochs: int = 100,
#         batch_size: int = 32,
#         num_batches_per_epoch: int = 50,
#         learning_rate: float = 1e-3,
#         weight_decay: float = 1e-6,
#         maximum_learning_rate: float = 1e-2, # For OneCycleLR
#         clip_gradient: Optional[float] = None,
#         device: Optional[Union[torch.device, str]] = None,
#         log_every_n_batches: int = 1, # <-- Added: How often to log batch loss
#         **kwargs,
#     ) -> None:
#         self.epochs = epochs
#         self.batch_size = batch_size
#         self.num_batches_per_epoch = num_batches_per_epoch
#         self.learning_rate = learning_rate
#         self.weight_decay = weight_decay
#         self.maximum_learning_rate = maximum_learning_rate
#         self.clip_gradient = clip_gradient
#         self.device = device
#         self.log_every_n_batches = log_every_n_batches # Store logging frequency
#         self.val_num_batches_per_epoch = kwargs.get('val_num_batches_per_epoch', None)
#
#     def __call__(
#         self,
#         net: nn.Module,
#         train_iter: DataLoader,
#         validation_iter: Optional[DataLoader] = None,
#     ) -> None:
#
#         pass
#         #
#         # # Ensure wandb is initialized before proceeding
#         # if wandb.run is None:
#         #     print("WARNING: wandb.run is None. Wandb logging and saving disabled.")
#         #     # Or raise an error: raise ValueError("wandb.init() must be called before Trainer")
#         # val_num_batches_per_epoch = self.val_num_batches_per_epoch
#         #
#         # print("we have the total val batches to be ", val_num_batches_per_epoch,self.num_batches_per_epoch )
#         #
#         # optimizer = Adam(
#         #     net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
#         # )
#         #
#         # lr_scheduler = OneCycleLR(
#         #     optimizer,
#         #     max_lr=self.maximum_learning_rate,
#         #     steps_per_epoch=self.num_batches_per_epoch,
#         #     epochs=self.epochs,
#         # )
#
#         global_step = 0 # Initialize global step counter
#
#         for epoch_no in range(self.epochs):
#             # Mark epoch start time
#             tic = time.time()
#             cumm_epoch_loss = 0.0
#             last_batch_no = 0 # Keep track of actual batches processed
#             # net.train() # Set network to training mode
#
#             # --- Training loop ---
#             # with tqdm(train_iter, total=self.num_batches_per_epoch) as it:
#             #     it.set_description(f"Epoch {epoch_no + 1}/{self.epochs}")
#             #     for batch_no, data_entry in enumerate(it, start=1):
#             #         optimizer.zero_grad()
#             #
#             #         inputs = [v.to(self.device) for v in data_entry.values()]
#             #         output = net(*inputs)
#             #
#             #         if isinstance(output, (list, tuple)):
#             #             loss = output[0]
#             #         else:
#             #             loss = output
#             #
#             #         # Check for NaN loss
#             #         if torch.isnan(loss):
#             #            print(f"WARNING: NaN loss encountered at epoch {epoch_no+1}, batch {batch_no}. Stopping training.")
#             #            # Optionally finish wandb run with failure state
#             #            if wandb.run: wandb.finish(exit_code=1)
#             #            return # Exit training
#             #
#             #         cumm_epoch_loss += loss.item()
#             #         avg_epoch_loss = cumm_epoch_loss / batch_no
#             #         it.set_postfix(
#             #             {
#             #                 "avg_loss": f"{avg_epoch_loss:.4f}",
#             #             },
#             #             refresh=False,
#             #         )
#             #
#             #         loss.backward()
#             #         if self.clip_gradient is not None:
#             #             nn.utils.clip_grad_norm_(net.parameters(), self.clip_gradient)
#             #
#             #         optimizer.step()
#             #         lr_scheduler.step()
#             #         global_step += 1
#             #         last_batch_no = batch_no
#             #
#             #         # --- Wandb Log per Step ---
#             #         if wandb.run and batch_no % self.log_every_n_batches == 0:
#             #             try:
#             #                 current_lr = lr_scheduler.get_last_lr()[0]
#             #                 wandb.log({
#             #                     "train_batch_loss": loss.item(),
#             #                     "learning_rate": current_lr,
#             #                     "epoch": epoch_no + (batch_no / self.num_batches_per_epoch), # Fractional epoch
#             #                     "global_step": global_step
#             #                 }, step=global_step) # Log with global step
#             #             except Exception as e:
#             #                 print(f"Wandb step logging failed: {e}")
#             #         # --- End Wandb Log per Step ---
#             #
#             #
#             #         if self.num_batches_per_epoch == batch_no:
#             #             break
#             #     it.close()
#             #
#             # # Calculate final average loss for the epoch
#             # final_avg_epoch_loss = cumm_epoch_loss / last_batch_no if last_batch_no > 0 else 0.0
#
#             # --- Validation loop ---
#             final_avg_epoch_loss_val = None
#             if validation_iter is not None:
#                 cumm_epoch_loss_val = 0.0
#                 val_batch_count = 0
#                 # net.eval() # Set network to evaluation mode
#                 # Determine total validation batches if possible
#                 # try:
#                 #     total_val_batches = (self.num_batches_per_epoch * 1) // 7
#                 #
#                 #     print("we have the total val batches to be ", total_val_batches)
#                 # except TypeError:
#                 #     total_val_batches = None # Iterator doesn't have length
#
#                 with tqdm(validation_iter, total=self.val_num_batches_per_epoch, colour="green", desc="Validation") as it_val:
#                     for batch_no_val, data_entry in enumerate(it_val, start=1):
#                         print("just curious,,,,,,,,,,,,,", val_batch_count)
#                         inputs = [v.to(self.device) for v in data_entry.values()]
#                         with torch.no_grad():
#                             output = net(*inputs)
#                         if isinstance(output, (list, tuple)):
#                             loss_val = output[0]
#                         else:
#                             loss_val = output
#
#                         if not torch.isnan(loss_val): # Skip NaN validation losses
#                             cumm_epoch_loss_val += loss_val.item()
#                             val_batch_count += 1
#
#                         if val_batch_count > 0:
#                             avg_epoch_loss_val = cumm_epoch_loss_val / val_batch_count
#                             it_val.set_postfix(
#                                 {
#                                     "avg_val_loss": f"{avg_epoch_loss_val:.4f}",
#                                 },
#                                 refresh=False,
#                             )
#                         #  break condition based on num_batches_per_epoch
#                         if self.val_num_batches_per_epoch == val_batch_count :
#                             break
#                 it_val.close()
#                 # Calculate final average validation loss
#                 final_avg_epoch_loss_val = cumm_epoch_loss_val / val_batch_count if val_batch_count > 0 else 0.0
#
#             # --- Epoch End Logging & Saving ---
#             toc = time.time()
#             epoch_duration = toc - tic
#
#             # Prepare metrics for wandb log
#             epoch_metrics = {
#                 "epoch": epoch_no + 1,
#                 "train_loss_epoch": final_avg_epoch_loss,
#                 "epoch_duration_secs": epoch_duration,
#                 # Add global_step if you want to log epoch metrics against it too
#                 # "global_step": global_step
#             }
#             if final_avg_epoch_loss_val is not None:
#                 epoch_metrics["val_loss_epoch"] = final_avg_epoch_loss_val
#
#             # Save Model Checkpoint
#             if wandb.run: # Only save if wandb is active
#                 try:
#                     # Use run name or id for directory
#                     run_name = wandb.run.name if wandb.run.name else wandb.run.id
#                     save_dir = Path(f"./{run_name}")
#                     save_dir.mkdir(parents=True, exist_ok=True)
#                     save_path = save_dir / f"model_epoch_{epoch_no + 1}.pth"
#                     torch.save(net.state_dict(), save_path)
#                     # print(f"Epoch {epoch_no+1} model saved to {save_path}") # Optional print
#                     epoch_metrics["model_saved_path"] = str(save_path) # Log path
#                     # Optionally save as wandb artifact
#                     # model_artifact = wandb.Artifact(f'model-{wandb.run.id}', type='model')
#                     # model_artifact.add_file(str(save_path))
#                     # wandb.log_artifact(model_artifact, aliases=[f"epoch_{epoch_no+1}"])
#
#                 except Exception as e:
#                     print(f"Failed to save model checkpoint for epoch {epoch_no+1}: {e}")
#             else:
#                 print("Wandb run not active, skipping model saving.")
#
#             # Log epoch metrics to wandb
#             if wandb.run:
#                 try:
#                     wandb.log(epoch_metrics, step=global_step) # Log against global step
#                     # Or log against epoch number: wandb.log(epoch_metrics, step=epoch_no+1)
#                 except Exception as e:
#                      print(f"Wandb epoch logging failed: {e}")
#
#             print(f"Epoch {epoch_no+1}/{self.epochs} took {epoch_duration:.2f}s. "
#                   f"Avg Train Loss: {final_avg_epoch_loss:.4f}" +
#                   (f", Avg Val Loss: {final_avg_epoch_loss_val:.4f}" if final_avg_epoch_loss_val is not None else ""))
#             # --- End Epoch End ---