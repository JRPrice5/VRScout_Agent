import torch
from torch.nn.utils.rnn import pad_sequence


def collate_obstacles(batch):
    """
    Custom collate function to handle variable-length sequences in the batch.

    Args:
        batch: List of tuples (metadata, obstacles, poses, actions)

    Returns:
        Batched tensors with proper padding
    """
    # non zero Obstacle present but mask is true
    metadata, obstacle_windows, poses, actions = zip(*batch)
    lengths = torch.tensor([window.shape[0] for window in obstacle_windows])
    obstacle_windows = pad_sequence(obstacle_windows, batch_first=True)
    mask = torch.arange(obstacle_windows.shape[1])[None, :] >= lengths[:, None]

    return (
        torch.stack(metadata),
        obstacle_windows,
        torch.stack(poses),
        torch.stack(actions),
        mask,
    )
