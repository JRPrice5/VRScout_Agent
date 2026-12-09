import os
from tqdm import tqdm
import random
import h5py
import numpy as np
import torch
from act_bs.config.root import RootConfig
from act_bs.agent.custom_collate import collate_obstacles as collate_fn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

cfg = OmegaConf.structured(RootConfig)


class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_dir, norm_stats, num_queries, episodes):
        super(EpisodicDataset).__init__()
        self.cfg = OmegaConf.structured(RootConfig)
        self.dataset_dir = dataset_dir
        self.episodes = episodes
        self.norm_stats = norm_stats
        self.num_queries = int(num_queries)

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        dataset_path = os.path.join(self.dataset_dir, self.episodes[index])
        metadata, obstacles, poses, actions = read_replay(dataset_path)
        jd, njs = get_jd_and_njs(metadata)

        obstacle_window, action_window, pose = get_random_sample(
            actions, poses, obstacles, jd, njs
        )

        metadata = torch.from_numpy(metadata).float()
        pose_data = torch.from_numpy(pose).float()
        action_data = torch.from_numpy(action_window).float()
        obstacle_data = torch.from_numpy(obstacle_window).float()

        # Convert numpy arrays to torch tensors and ensure float32 dtype
        action_mean = torch.tensor(self.norm_stats["action_mean"], dtype=torch.float32)
        action_std = torch.tensor(self.norm_stats["action_std"], dtype=torch.float32)

        # Normalize all actions as in the original implementation
        action_data = (action_data - action_mean) / action_std

        # Normalize qpos as before with explicit dtype control
        pose_mean = torch.tensor(self.norm_stats["qpos_mean"], dtype=torch.float32)
        pose_std = torch.tensor(self.norm_stats["qpos_std"], dtype=torch.float32)
        pose_data = (pose_data - pose_mean) / pose_std

        return metadata, obstacle_data, pose_data, action_data


def get_jd_and_njs(metadata):
    return metadata[1] * 30, metadata[0] * 30


def get_obs_window(obstacles, jd, njs, anchor):
    window = []
    spawn = anchor + jd / (2 * njs)

    for obstacle in obstacles:
        start = obstacle[0]
        end = obstacle[27]
        # print(start, end)
        # print(start, end, anchor, spawn)

        # Early stopping on assumption obstacles are ordered by start time
        if start > spawn or start < anchor and end < anchor:
            break

        # Never true
        if (
            (anchor <= start <= spawn)
            or (anchor <= end <= spawn)
            or (start <= anchor and end >= spawn)
        ):
            obstacle[0] = 0 if start <= anchor else start - anchor
            window.append(obstacle[:-1])

    return np.array(window)  # Shape 0,


def read_poses(replay_path):
    with h5py.File(replay_path, "r") as root:
        poses = root["/poses"][:]

    return poses


def read_replay(replay_path):
    with h5py.File(replay_path, "r") as root:
        metadata = root["/metadata"][:]
        obstacles = root["/obstacles"][:]
        poses = root["/poses"][:]
        actions = get_actions_from_poses(poses)

    return (
        metadata,
        obstacles,
        poses,
        actions,
    )


def get_norm_stats(dataset_dir, episodes):
    """Compute normalization stats over specified episodes.

    Backward compatible: if episode_ids is None, falls back to range(num_episodes).
    """
    if len(episodes) == 0:
        raise RuntimeError("Episodes of length 0 have no norm stats")

    scaler = StandardScaler()
    for episode in tqdm(episodes, desc="getting norm stats", total=len(episodes)):
        path = os.path.join(dataset_dir, episode)
        scaler.partial_fit(read_poses(path))

    # normalize action data
    pose_mean = scaler.mean_
    n = scaler.n_samples_seen_
    pose_std = np.maximum(np.sqrt(scaler.var_ * n / (n - 1)), 1e-2)

    action_mean = pose_mean[1:]
    action_std = pose_std[1:]

    stats = {
        "action_mean": action_mean.squeeze(),
        "action_std": action_std.squeeze(),
        "qpos_mean": pose_mean.squeeze(),
        "qpos_std": pose_std.squeeze(),
    }

    return stats


def fits_replay_schema(dataset_dir, filename):
    """
    Returns whether the hdf5 file associated with the filename in dataset dir contains
    the appropriate replay fields
    """
    with h5py.File(os.path.join(dataset_dir, filename), "r") as f:
        k = f.keys()
        return "poses" in k and "obstacles" in k and "metadata" in k


def load_data(
    dataset_dir,
    num_episodes,
    batch_size_train,
    batch_size_val,
    num_queries,
    dummy_load=False,
):
    """Create train/val DataLoaders.

    - Default: EpisodicDataset for both splits (backward compatible).
    - Normalization stats are computed on train episodes only and reused for val.
    - tail_clip: if provided, excludes the last N timesteps of each episode in both datasets.
    """
    if dummy_load:
        episodes = get_hdf5_filenames(dataset_dir, [1])
        norm_stats = {"action_mean": 0, "action_std": 1, "qpos_mean": 0, "qpos_std": 1}
        dummy_dataset = EpisodicDataset(dataset_dir, norm_stats, num_queries, episodes)
        dummy_dataloader = DataLoader(dummy_dataset, collate_fn=collate_fn)
        return dummy_dataloader, None, None

    print(f"\nData from: {dataset_dir}\n")
    # obtain train/val split at episode level
    train_ratio = 0.8
    shuffled_indices = np.random.permutation(num_episodes)
    train_indices = shuffled_indices[: int(train_ratio * num_episodes)]
    val_indices = shuffled_indices[int(train_ratio * num_episodes) :]
    train_episodes = get_hdf5_filenames(dataset_dir, train_indices)
    val_episodes = get_hdf5_filenames(dataset_dir, val_indices)

    # obtain normalization stats from TRAIN EPISODES ONLY
    norm_stats = get_norm_stats(
        dataset_dir,
        episodes=train_episodes,
    )

    # construct datasets (fixed window length = num_queries)
    train_dataset = EpisodicDataset(
        dataset_dir, norm_stats, num_queries, train_episodes
    )
    val_dataset = EpisodicDataset(dataset_dir, norm_stats, num_queries, val_episodes)

    # DataLoader configuration
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", cfg.data.cores))
    prefetch_factor = 4  # Prefetch more batches to keep GPU busy
    print(
        f"DataLoader config: num_workers={n_workers}, prefetch_factor={prefetch_factor}"
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size_train,
        shuffle=True,
        pin_memory=True,
        num_workers=n_workers,
        prefetch_factor=prefetch_factor,
        persistent_workers=True,
        collate_fn=collate_fn,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size_val,
        shuffle=True,
        pin_memory=True,
        num_workers=n_workers,
        prefetch_factor=prefetch_factor,
        persistent_workers=True,
        collate_fn=collate_fn,
    )

    return train_dataloader, val_dataloader, norm_stats


### helper functions


def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result


def detach_dict(d):
    new_d = dict()
    for k, v in d.items():
        new_d[k] = v.detach()
    return new_d


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_hdf5_filenames(dataset_dir, indices=None):
    episodes = []
    files = [
        file
        for file in os.listdir(dataset_dir)
        if file.endswith(".hdf5") and fits_replay_schema(dataset_dir, file)
    ]
    for i, file in enumerate(files):
        if indices is None or (indices is not None and i in indices):
            episodes.append(file)

    return episodes


def get_random_sample(actions, poses, obstacles, jd, njs):
    window_len = cfg.model.chunk_size
    frame_count = actions.shape[0]

    frame_id = 0
    action_window = np.zeros((window_len, cfg.data.action_length), dtype=np.float32)
    pose_window = np.zeros((window_len, cfg.data.action_length + 1), dtype=np.float32)

    obstacle_window = None
    valid_window = False
    n_retries = 0
    while (np.all(pose_window == 0) or not valid_window) and n_retries < 100:
        # Pick random frame within replay
        frame_id = random.randint(0, frame_count - window_len)

        # Populate pose window
        for i in range(window_len):
            pose_window[i] = poses[frame_id + i]
            action_window[i] = actions[frame_id + i]

        try:
            anchor_t = poses[frame_id, 0]
            obstacle_window = get_obs_window(obstacles, jd, njs, anchor_t)
            valid_window = True
        except ValueError:
            valid_window = False
        n_retries += 1

    if n_retries == 100:
        raise RuntimeError("Exceeded get item retries")

    return obstacle_window, action_window, poses[frame_id, :]


def get_actions_from_poses(poses):
    """Converts poses to actions array, discarding time and offsetting the array"""
    return np.concatenate((poses[1:, 1:], poses[-1:, 1:]), axis=0)


def save_replay(poses, obstacles, metadata, replay_name):
    """
    Convert replays to episodic hdf5 files
    """
    # Create output directory if it doesn't exist
    os.makedirs(cfg.data.hdf5_dir, exist_ok=True)

    # Create HDF5 file for this replay
    output_file = os.path.join(cfg.data.hdf5_dir, f"{replay_name}.hdf5")

    tmp = output_file + ".tmp"
    if not (len(poses) > 0 and len(obstacles) > 0):
        raise ValueError("zero length replay state")

    with h5py.File(tmp, "w") as f:
        f.create_dataset(
            "/obstacles",
            data=obstacles.astype(np.float32),
        )

        f.create_dataset(
            "/metadata",
            data=metadata.astype(np.float32),
        )

        f.create_dataset(
            "/poses",
            data=poses.astype(np.float32),
        )
    os.replace(tmp, output_file)


def is_obstacle_valid(obstacle):
    # startTime is +ve, float
    valid_t = np.all(obstacle[0] >= 0)

    # Obstacles are either red, blue, bomb, chain, wall
    # (14:17 is 0) or (1:4 is 0) or (3&16 is 0) or (1:27=0&27: has none 0)
    is_blue = (obstacle[1:4] == 0).all() and (obstacle[27:] == 0).all()
    is_red = (obstacle[14:17] == 0).all() and (obstacle[27:] == 0).all()
    is_bomb_or_chain = (
        obstacle[3] == 0 and obstacle[16] == 0 and (obstacle[27:] == 0).all()
    )
    is_wall = (obstacle[1:27] == 0).all() and (obstacle[27:] != 0).any()

    valid_obs_type = is_red or is_blue or is_bomb_or_chain or is_wall

    # All non spatial values fit in range[0,1]
    valid_feat_ranges = (
        np.all(obstacle[4:14] >= 0)
        and np.all(obstacle[4:14] <= 1)
        and np.all(obstacle[17:27] >= 0)
        and np.all(obstacle[17:27] <= 1)
    ).all()

    finite_value = np.all(np.isfinite(obstacle))

    return valid_t and valid_feat_ranges and valid_obs_type and finite_value


def is_pose_valid(pose):
    curr_t = pose[0]
    valid_t = curr_t >= 0

    # Assert quarternion normalisation
    normalised_rotations = (
        np.isclose(np.linalg.norm(pose[4:8]), 1)
        and np.isclose(np.linalg.norm(pose[11:15]), 1)
        and np.isclose(np.linalg.norm(pose[18:22]), 1)
    )  # WARN: hardcoded rotation idxs

    finite_values = np.all(np.isfinite(pose))
    valid_magnitudes = np.all(pose[1:] <= 3) and np.all(pose[1:] >= -3)

    return valid_t and normalised_rotations and finite_values and valid_magnitudes
