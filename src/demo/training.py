import torch
import numpy as np
from src.utils.train_utils import load_pretrained_model  # if used for loading model weights

def resume_training(model, train_loader, device, lr, epochs):
    """
    Resume training for the specified number of epochs with the given learning rate.
    Returns a string log summarizing training progress.
    """
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()
    log_text = ""
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        count = 0
        for batch in train_loader:
            # Assume batch is a dictionary or tuple containing input 'x'
            if isinstance(batch, dict):
                x = batch["past_target"].to(device)
            else:
                x = batch[0].to(device)
            batch_size = x.size(0)
            t = torch.randint(0, model.timesteps, (batch_size,), device=device, dtype=torch.long)
            noise = torch.randn_like(x, device=device)
            x_noisy = model.q_sample(x, t, noise)
            # Forward pass: predict noise
            preds = model.denoiser(x_noisy, t, None)
            loss = criterion(preds, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            count += 1
        avg_loss = total_loss / max(count, 1)
        log_text += f"Epoch {epoch}: Loss = {avg_loss:.4f}\n"
        print(f"Epoch {epoch}/{epochs} - Loss: {avg_loss:.4f}")
    model.eval()
    return log_text
