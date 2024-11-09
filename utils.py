import numpy as np
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import wandb
from io import BytesIO

import math
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
# import jax
# import jax.numpy as jnp
# from flax import linen as nn
# import torchvision
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from sklearn.decomposition import PCA


def torch_pad_nan(arr, left=0, right=0, dim=0):
    if left > 0:
        padshape = list(arr.shape)
        padshape[dim] = left
        arr = torch.cat((torch.full(padshape, np.nan), arr), dim=dim)
    if right > 0:
        padshape = list(arr.shape)
        padshape[dim] = right
        arr = torch.cat((arr, torch.full(padshape, np.nan)), dim=dim)
    return arr

def collect_trajectory(env, policy, max_steps=256, render=False):
    """Collect a trajectory using the given policy."""
    # Reset the environment
    state = env.reset()
    trajectory = [state]
    done = False
    steps = 0
    while not done and steps < max_steps:
        # Get the action from the policy
        action = policy(state)
        # Take a step in the environment
        state, _, done, _ = env.step(action)
        trajectory.append(state)
        steps += 1
    return np.array(trajectory)


def trajectory_to_image(trajectory: np.ndarray, title=None, image_size=(800, 400)) -> np.ndarray:
    """Convert a trajectory to an image showing selected dimensions over sequence length."""
    # print('trajectory',trajectory.shape)
    if trajectory.ndim == 1:
        trajectory = trajectory.reshape(1, -1)
    selected_dims=[0,3,5]
    if len(selected_dims) > trajectory.shape[0]:
        selected_dims = list(range(trajectory.shape[0]))
    #print('selected_dims',selected_dims)
    # Define colors for each selected dimension
    colors = ['red', 'green', 'blue', 'purple', 'orange', 'cyan']
    # Ensure the selected_dims list has at most 3 dimensions
    # Create a figure and attach it to a canvas
    fig, axes = plt.subplots(len(selected_dims), 1, figsize=(image_size[0] / 100, image_size[1] / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)
    fig.tight_layout(pad=0.5)
    seq_length = trajectory.shape[1]
    #print('trajectory',trajectory.shape,'seq_length',seq_length)
    for idx, dim in enumerate(selected_dims):
        ax = axes[idx] if len(selected_dims) > 1 else axes
        ax.plot(np.arange(seq_length), trajectory[dim, :], label=f'Dim {dim+1}', color=colors[idx])
        ax.set_xlim(0, seq_length)
        dim_min = np.min(trajectory[dim, :])
        dim_max = np.max(trajectory[dim, :])
        ax.set_ylim(dim_min - 0.15, dim_max + 0.15)
        #ax.set_ylim(-1, 1)
        ax.set_ylabel(f'Dim {dim+1}')
        ax.legend(loc='upper right')
        ax.margins(0)
        ax.set_aspect('auto')
        ax.axis('on')

    # Add an overall title
    if title:
        fig.suptitle(title)

    # X label only on the bottom subplot
    axes[-1].set_xlabel('Sequence Length') if isinstance(axes, np.ndarray) else axes.set_xlabel('Sequence Length')

    # Remove x-axis labels from all but the bottom subplot
    if isinstance(axes, np.ndarray):
        for ax in axes[:-1]:
            ax.label_outer()

    # Retrieve a view on the renderer buffer
    canvas.draw()
    buf = canvas.buffer_rgba()

    # Convert to a NumPy array
    X = np.asarray(buf)
    plt.close()

    return X

def latent_trajectory_to_image(trajectory: np.ndarray, title=None, image_size=(800, 400)) -> np.ndarray:
    """Convert a trajectory to an image with two subplots, each showing different PCA dimensions."""
    
    # Create a figure and attach it to a canvas
    fig, axes = plt.subplots(1, 2, figsize=(image_size[0] / 100, image_size[1] / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)
    fig.tight_layout(pad=0.5)
    
    seq_length = trajectory.shape[0]

    # First subplot: PC1 vs Sequence Length
    ax1 = axes[0]
    ax1.plot(np.arange(seq_length), trajectory[:, 0], label='PC 1', color='red')
    ax1.set_xlim(0, seq_length)
    ax1.set_ylim(np.min(trajectory[:, 0]) - 1, np.max(trajectory[:, 0]) + 1)
    ax1.set_ylabel('PC 1')
    ax1.legend(loc='upper right')
    
    # Second subplot: PC2 vs Sequence Length
    ax2 = axes[1]
    ax2.plot(np.arange(seq_length), trajectory[:, 1], label='PC 2', color='blue')
    ax2.set_xlim(0, seq_length)
    ax2.set_ylim(np.min(trajectory[:, 1]) - 1, np.max(trajectory[:, 1]) + 1)
    ax2.set_ylabel('PC 2')
    ax2.legend(loc='upper right')

    # Set up the overall title
    fig.suptitle(title)
    
    # Retrieve a view on the renderer buffer
    canvas.draw()
    buf = canvas.buffer_rgba()
    # Convert to a NumPy array
    X = np.asarray(buf)
    plt.close()
    
    return X


def images_to_video(images: np.ndarray) -> np.ndarray:
    """Convert a sequence of images to a wandb video."""
    # We will convert it to a wandb video.
    images = images.transpose(0, 3, 1, 2)
    return wandb.Video(images, fps=4)

def pad_nan_to_target(array, target_length, axis=0, both_side=False):
    assert array.dtype in [np.float16, np.float32, np.float64]
    pad_size = target_length - array.shape[axis]
    if pad_size <= 0:
        return array
    npad = [(0, 0)] * array.ndim
    if both_side:
        npad[axis] = (pad_size // 2, pad_size - pad_size//2)
    else:
        npad[axis] = (0, pad_size)
    return np.pad(array, pad_width=npad, mode='constant', constant_values=np.nan)

def split_with_nan(x, sections, axis=0):
    assert x.dtype in [np.float16, np.float32, np.float64]
    arrs = np.array_split(x, sections, axis=axis)
    target_length = arrs[0].shape[axis]
    for i in range(len(arrs)):
        arrs[i] = pad_nan_to_target(arrs[i], target_length, axis=axis)
    return arrs

def take_per_row(A, indx, num_elem):
    all_indx = indx[:,None] + np.arange(num_elem)
    return A[torch.arange(all_indx.shape[0])[:,None], all_indx]

def centerize_vary_length_series(x):
    prefix_zeros = np.argmax(~np.isnan(x).all(axis=-1), axis=1)
    suffix_zeros = np.argmax(~np.isnan(x[:, ::-1]).all(axis=-1), axis=1)
    offset = (prefix_zeros + suffix_zeros) // 2 - prefix_zeros
    rows, column_indices = np.ogrid[:x.shape[0], :x.shape[1]]
    offset[offset < 0] += x.shape[1]
    column_indices = column_indices - offset[:, np.newaxis]
    return x[rows, column_indices]


def hierarchical_contrastive_loss(z1, z2, alpha=0.5, temporal_unit=0):
    loss = torch.tensor(0., device=z1.device)
    d = 0
    while z1.size(1) > 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2)
        if d >= temporal_unit:
            if 1 - alpha != 0:
                loss += (1 - alpha) * temporal_contrastive_loss(z1, z2)
        d += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
    if z1.size(1) == 1:
        if alpha != 0:
            loss += alpha * instance_contrastive_loss(z1, z2)
        d += 1
    return loss / d

# # Helper function to support different mask shapes.
# # Output shape supports (batch_size, number of heads, seq length, seq length)
# # If 2D: broadcasted over batch size and number of heads
# # If 3D: broadcasted over number of heads
# # If 4D: leave as is
# def expand_mask(mask):
#     assert mask.ndim >= 2, "Mask must be at least 2-dimensional with seq_length x seq_length"
#     if mask.ndim == 3:
#         mask = mask.unsqueeze(1)
#     while mask.ndim < 4:
#         mask = mask.unsqueeze(0)
#     return mask


# def scaled_dot_product(q, k, v, mask=None):
#     d_k = q.shape[-1]
#     attn_logits = jnp.matmul(q, jnp.swapaxes(k, -2, -1))
#     attn_logits = attn_logits / math.sqrt(d_k)
#     if mask is not None:
#         attn_logits = jnp.where(mask == 0, -9e15, attn_logits)
#     attention = nn.softmax(attn_logits, axis=-1)
#     values = jnp.matmul(attention, v)
#     return values, attention


# def cosine_warmup_schedule(base_lr: float, warmup: int, max_iters: int):
#     assert warmup > 0 and max_iters > 0
#     # Create function to return lr based on iteration count
#     def get_lr(train_iter):
#         lr_factor = 0.5 * (1 + np.cos(np.pi * train_iter / max_iters))
#         if train_iter <= warmup:
#             lr_factor *= train_iter * 1.0 / warmup
#         return lr_factor * base_lr
#     return get_lr

# def extract_features(model,params,dataset, save_file):
#         # Jit its forward pass for efficiency
#     apply_resnet = jax.jit(lambda imgs: model.apply(params, imgs, train=False))   
#     if not os.path.isfile(save_file):
#         data_loader = DataLoader(dataset, batch_size=128, shuffle=False, drop_last=False, 
#                                       collate_fn=lambda batch: np.stack([b[0] for b in batch], axis=0))
#         extracted_features = []
#         for imgs in tqdm(data_loader):
#             feats = apply_resnet(imgs)
#             # Average pooling on the last conv features to obtain a image-level feature vector
#             feats = feats['block4_2'].mean(axis=(1,2))
#             extracted_features.append(feats)
#         extracted_features = jnp.concatenate(extracted_features, axis=0)
#         extracted_features = jax.device_get(extracted_features)
#         np.savez_compressed(save_file, feats=extracted_features)
#     else:
#         extracted_features = np.load(save_file)['feats']
#     return extracted_features


# def visualize_exmp(indices, orig_dataset,SET_SIZE=10):
#     images = [orig_dataset[idx][0] for idx in indices.reshape(-1)]
#     images = jax.device_get(jnp.stack(images, axis=0)).astype(np.float32)
#     images = torch.from_numpy(images)
#     images = images.permute(0, 3, 1, 2)
#     img_grid = torchvision.utils.make_grid(images, nrow=SET_SIZE, normalize=True, pad_value=0.5, padding=16)
#     img_grid = img_grid.permute(1, 2, 0)

#     plt.figure(figsize=(12,8))
#     plt.title("Anomaly examples on CIFAR100")
#     plt.imshow(img_grid)
#     plt.axis('off')
#     plt.show()
#     plt.close()


