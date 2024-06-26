import numpy as np
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import wandb
from io import BytesIO

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import wandb
from io import BytesIO

def trajectory_to_image(trajectory: np.ndarray, image_size=(400, 400)) -> np.ndarray:
    """Convert a trajectory to an image."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import numpy as np

    # make a Figure and attach it to a canvas.
    fig = plt.figure(figsize=(image_size[0] / 100, image_size[1] / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)

    # Do some plotting here
    ax = fig.add_subplot(111)
    ax.margins(0)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.tight_layout(pad=0)
    for k in range(0,6):
        ax.plot(trajectory[:, k], trajectory[:, k+6])
        #ax.plot([j for j in range(trajectory.shape[0])], trajectory[:, k])
    #print(trajectory.max(),trajectory.min())
    ax.set_xlim(-1., 1.)
    ax.set_ylim(-1., 1.)
    # Retrieve a view on the renderer buffer
    canvas.draw()
    buf = canvas.buffer_rgba()
    # convert to a NumPy array
    X = np.asarray(buf)
    plt.close()
    return X


def images_to_video(images: np.ndarray) -> np.ndarray:
    """Convert a sequence of images to a wandb video."""
    # We will convert it to a wandb video.
    images = images.transpose(0, 3, 1, 2)
    #print('images', images.shape)
    last_frame = images[-1]
    repeat_last_frame = np.repeat(last_frame[np.newaxis, :], 49, axis=0)
    repeat_last_frame[:, 0, 0, 0] += np.arange(1, 50, dtype=np.uint8)
    first_frame = images[0:1]
    images = np.concatenate([images, repeat_last_frame, first_frame], axis=0)

    return wandb.Video(images, fps=4)