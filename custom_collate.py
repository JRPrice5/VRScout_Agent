import torch
import numpy as np
from torch.nn.utils.rnn import pad_sequence


def collate_obstacles(batch):
    """
    Custom collate function to handle variable-length sequences in the batch.

    Args:
        batch: List of tuples (metadata, obstacles, poses, actions)

    Returns:
        Batched tensors with proper padding
    """
    metadata, obstacles, poses, actions = zip(*batch)
    lengths = torch.tensor([o.shape[0] if torch.all(o) else 0 for o in obstacles])
    obstacles = pad_sequence(obstacles, batch_first=True)
    mask = torch.arange(obstacles.shape[1])[None, :] >= lengths[:, None]

    return (
        torch.stack(metadata),
        obstacles,
        torch.stack(poses),
        torch.stack(actions),
        mask,
    )
