import time
import os  # <-- Import os
from pathlib import Path  # <-- Import Path
from typing import List, Optional, Union

from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from gluonts.core.component import validated

import wandb  # <-- Import wandb


class Trainer:
    @validated()
    def __init__(
        self,
        epochs: int = 100,
        batch_size: int = 32,
        num_batches_per_epoch: int = 50,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-6,
        maximum_learning_rate: float = 1e-2, # For OneCycleLR
        clip_gradient: Optional[float] = None,
        device: Optional[Union[torch.device, str]] = None,
        log_every_n_batches: int = 1, # <-- Added: How often to log batch loss
        **kwargs,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.num_batches_per_epoch = num_batches_per_epoch
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.maximum_learning_rate = maximum_learning_rate
        self.clip_gradient = clip_gradient
        self.device = device
        self.log_every_n_batches = log_every_n_batches # Store logging frequency

    def __call__(
        self,
        net: nn.Module,
        train_iter: DataLoader,
        validation_iter: Optional[DataLoader] = None,
    ) -> None:

        # Ensure wandb is initialized before proceeding
        if wandb.run is None:
            print("WARNING: wandb.run is None. Wandb logging and saving disabled.")
            # Or raise an error: raise ValueError("wandb.init() must be called before Trainer")

        optimizer = Adam(
            net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )

        lr_scheduler = OneCycleLR(
            optimizer,
            max_lr=self.maximum_learning_rate,
            steps_per_epoch=self.num_batches_per_epoch,
            epochs=self.epochs,
        )

        global_step = 0 # Initialize global step counter

        for epoch_no in range(self.epochs):
            # Mark epoch start time
            tic = time.time()
            cumm_epoch_loss = 0.0
            last_batch_no = 0 # Keep track of actual batches processed
            # net.train() # Set network to training mode

            # --- Training loop ---
            with tqdm(train_iter, total=self.num_batches_per_epoch) as it:
                it.set_description(f"Epoch {epoch_no + 1}/{self.epochs}")
                for batch_no, data_entry in enumerate(it, start=1):
                    optimizer.zero_grad()

                    inputs = [v.to(self.device) for v in data_entry.values()]
                    output = net(*inputs)

                    if isinstance(output, (list, tuple)):
                        loss = output[0]
                    else:
                        loss = output

                    # Check for NaN loss
                    if torch.isnan(loss):
                       print(f"WARNING: NaN loss encountered at epoch {epoch_no+1}, batch {batch_no}. Stopping training.")
                       # Optionally finish wandb run with failure state
                       if wandb.run: wandb.finish(exit_code=1)
                       return # Exit training

                    cumm_epoch_loss += loss.item()
                    avg_epoch_loss = cumm_epoch_loss / batch_no
                    it.set_postfix(
                        {
                            "avg_loss": f"{avg_epoch_loss:.4f}",
                        },
                        refresh=False,
                    )

                    loss.backward()
                    if self.clip_gradient is not None:
                        nn.utils.clip_grad_norm_(net.parameters(), self.clip_gradient)

                    optimizer.step()
                    lr_scheduler.step()
                    global_step += 1
                    last_batch_no = batch_no

                    # --- Wandb Log per Step ---
                    if wandb.run and batch_no % self.log_every_n_batches == 0:
                        try:
                            current_lr = lr_scheduler.get_last_lr()[0]
                            wandb.log({
                                "train_batch_loss": loss.item(),
                                "learning_rate": current_lr,
                                "epoch": epoch_no + (batch_no / self.num_batches_per_epoch), # Fractional epoch
                                "global_step": global_step
                            }, step=global_step) # Log with global step
                        except Exception as e:
                            print(f"Wandb step logging failed: {e}")
                    # --- End Wandb Log per Step ---


                    if self.num_batches_per_epoch == batch_no:
                        break
                it.close()

            # Calculate final average loss for the epoch
            final_avg_epoch_loss = cumm_epoch_loss / last_batch_no if last_batch_no > 0 else 0.0

            # --- Validation loop ---
            final_avg_epoch_loss_val = None
            if validation_iter is not None:
                cumm_epoch_loss_val = 0.0
                val_batch_count = 0
                # net.eval() # Set network to evaluation mode
                # Determine total validation batches if possible
                try:
                    total_val_batches = len(validation_iter)
                except TypeError:
                    total_val_batches = None # Iterator doesn't have length

                with tqdm(validation_iter, total=total_val_batches, colour="green", desc="Validation") as it_val:
                    for batch_no_val, data_entry in enumerate(it_val, start=1):
                        inputs = [v.to(self.device) for v in data_entry.values()]
                        with torch.no_grad():
                            output = net(*inputs)
                        if isinstance(output, (list, tuple)):
                            loss_val = output[0]
                        else:
                            loss_val = output

                        if not torch.isnan(loss_val): # Skip NaN validation losses
                            cumm_epoch_loss_val += loss_val.item()
                            val_batch_count += 1

                        if val_batch_count > 0:
                            avg_epoch_loss_val = cumm_epoch_loss_val / val_batch_count
                            it_val.set_postfix(
                                {
                                    "avg_val_loss": f"{avg_epoch_loss_val:.4f}",
                                },
                                refresh=False,
                            )
                        # Removed break condition based on num_batches_per_epoch
                        # Usually validation runs on the full validation set
                it_val.close()
                # Calculate final average validation loss
                final_avg_epoch_loss_val = cumm_epoch_loss_val / val_batch_count if val_batch_count > 0 else 0.0

            # --- Epoch End Logging & Saving ---
            toc = time.time()
            epoch_duration = toc - tic

            # Prepare metrics for wandb log
            epoch_metrics = {
                "epoch": epoch_no + 1,
                "train_loss_epoch": final_avg_epoch_loss,
                "epoch_duration_secs": epoch_duration,
                # Add global_step if you want to log epoch metrics against it too
                # "global_step": global_step
            }
            if final_avg_epoch_loss_val is not None:
                epoch_metrics["val_loss_epoch"] = final_avg_epoch_loss_val

            # Save Model Checkpoint
            if wandb.run: # Only save if wandb is active
                try:
                    # Use run name or id for directory
                    run_name = wandb.run.name if wandb.run.name else wandb.run.id
                    save_dir = Path(f"./{run_name}")
                    save_dir.mkdir(parents=True, exist_ok=True)
                    save_path = save_dir / f"model_epoch_{epoch_no + 1}.pth"
                    torch.save(net.state_dict(), save_path)
                    # print(f"Epoch {epoch_no+1} model saved to {save_path}") # Optional print
                    epoch_metrics["model_saved_path"] = str(save_path) # Log path
                    # Optionally save as wandb artifact
                    # model_artifact = wandb.Artifact(f'model-{wandb.run.id}', type='model')
                    # model_artifact.add_file(str(save_path))
                    # wandb.log_artifact(model_artifact, aliases=[f"epoch_{epoch_no+1}"])

                except Exception as e:
                    print(f"Failed to save model checkpoint for epoch {epoch_no+1}: {e}")
            else:
                print("Wandb run not active, skipping model saving.")

            # Log epoch metrics to wandb
            if wandb.run:
                try:
                    wandb.log(epoch_metrics, step=global_step) # Log against global step
                    # Or log against epoch number: wandb.log(epoch_metrics, step=epoch_no+1)
                except Exception as e:
                     print(f"Wandb epoch logging failed: {e}")

            print(f"Epoch {epoch_no+1}/{self.epochs} took {epoch_duration:.2f}s. "
                  f"Avg Train Loss: {final_avg_epoch_loss:.4f}" +
                  (f", Avg Val Loss: {final_avg_epoch_loss_val:.4f}" if final_avg_epoch_loss_val is not None else ""))
            # --- End Epoch End ---