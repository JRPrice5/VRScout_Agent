import os
import math
from tqdm import tqdm
import random
import h5py
import numpy as np
import torch
from act_bs.config.root import RootConfig
from act_bs.agent.custom_collate import collate_obstacles
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from scipy.spatial.transform import Rotation

cfg = OmegaConf.structured(RootConfig)


class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(
        self, dataset_dir, norm_stats, sample_indices, replay_names, rand_obs=False
    ):
        super(EpisodicDataset).__init__()
        self.cfg = OmegaConf.structured(RootConfig)
        self.dataset_dir = dataset_dir
        self.replay_names = replay_names
        self.sample_indices = sample_indices
        self.norm_stats = norm_stats
        self.rand_obs = rand_obs

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, index):
        replay_idx, frame_idx = (
            self.sample_indices[index, 0],
            self.sample_indices[index, 1],
        )
        metadata, obstacles, poses, actions = read_replay(
            replay_path=os.path.join(self.dataset_dir, self.replay_names[replay_idx]),
        )

        jd, njs = get_jd_and_njs(metadata)
        if self.rand_obs:
            anchor = get_random_anchor(poses, jd, njs)
            obs_window, _ = get_obs_window(obstacles, jd, njs, anchor)
        else:
            anchor = poses[frame_idx, 0]
            obs_window, _ = get_obs_window(obstacles, jd, njs, anchor)
        pose = poses[frame_idx, 1:]
        action_window = get_action_window(actions, cfg.model.chunk_size, frame_idx)

        metadata = torch.from_numpy(metadata).float()
        pose_data = torch.from_numpy(pose).float()
        action_data = torch.from_numpy(action_window).float()
        obstacle_data = torch.from_numpy(obs_window).float()

        # Convert numpy arrays to torch tensors and ensure float32 dtype
        action_mean = torch.tensor(self.norm_stats["action_mean"], dtype=torch.float32)
        action_std = torch.tensor(self.norm_stats["action_std"], dtype=torch.float32)

        action_data = (action_data - action_mean) / action_std

        # Normalize qpos as before with explicit dtype control
        pose_mean = torch.tensor(self.norm_stats["qpos_mean"], dtype=torch.float32)
        pose_std = torch.tensor(self.norm_stats["qpos_std"], dtype=torch.float32)
        pose_data = (pose_data - pose_mean) / pose_std

        return metadata, obstacle_data, pose_data, action_data


def get_jd_and_njs(metadata):
    return metadata[1] * 30, metadata[0] * 30


def get_action_window(actions, window_length, frame):
    if frame + window_length >= len(actions):
        raise RuntimeError(
            "Tried to get an action window from the last few frames of a replay"
        )
    return actions[frame : frame + window_length]


def get_random_anchor(poses, jd, njs):
    window_duration = jd / (2 * njs)
    song_duration = poses[-1, 0]
    anchor = np.random.choice(poses[:, 0])
    while anchor + window_duration > song_duration:
        anchor = np.random.choice(poses[:, 0])
    return anchor


def get_obs_window(obstacles, jd, njs, anchor, start_idx=0):
    window = []
    duration = jd / (2 * njs)
    spawn = anchor + duration
    despawn = anchor - duration
    indices = []

    for i in range(start_idx, len(obstacles)):
        obstacle = obstacles[i]
        start = obstacle[0]
        end = obstacle[1]

        # Early stopping on assumption obstacles are ordered by start time
        if start > spawn:
            break

        if (
            (despawn <= start <= spawn)
            or (anchor <= end <= spawn)
            or (start <= despawn and end >= spawn)
        ):
            indices.append(i)
            rel_start = (start - anchor) / duration
            rel_end = max((end - anchor) / duration, 0)
            window.append(
                np.concatenate((np.array([rel_start, rel_end]), obstacle[2:]))
            )

    if not window:
        window = np.zeros((0, cfg.data.obstacle_length))
    return np.array(window), indices[0]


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


def get_norm_stats(dataset_dir, replay_names, indices):
    """Compute normalization stats over specified episodes."""
    if len(indices) == 0:
        raise RuntimeError("Training data of length 0 have no norm stats")

    pose_scaler = StandardScaler()
    action_scaler = StandardScaler()
    # Assumption: indices is list of tuples
    # Reality: sometimes it is a numpy int64 array
    # Possible causes: replay or frame idx not being populated? Something else?
    for replay_idx, frame_idx in tqdm(
        indices, desc="getting norm stats", total=len(indices)
    ):
        replay_name = replay_names[replay_idx]
        path = os.path.join(dataset_dir, replay_name)
        _, _, poses, actions = read_replay(path)
        pose_scaler.partial_fit(np.expand_dims(poses[frame_idx, 1:], axis=0))
        action_window = get_action_window(actions, cfg.model.chunk_size, frame_idx)
        for action in action_window:
            action_scaler.partial_fit(np.expand_dims(action, axis=0))

    pose_mean = pose_scaler.mean_
    n = pose_scaler.n_samples_seen_
    pose_std = np.maximum(np.sqrt(pose_scaler.var_ * n / (n - 1)), 1e-2)

    action_mean = action_scaler.mean_
    n = action_scaler.n_samples_seen_
    action_std = np.maximum(np.sqrt(action_scaler.var_ * n / (n - 1)), 1e-2)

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


def get_sample_idxs(replay_names, sample_ratio):
    sample_locations = []
    sample_idx = 0
    for replay_idx, replay in tqdm(
        enumerate(replay_names), desc="getting sample idxs", total=len(replay_names)
    ):
        dataset_path = os.path.join(cfg.data.hdf5_dir, replay)
        _, _, _, actions = read_replay(dataset_path)

        for i in tqdm(
            range(math.floor(sample_ratio * len(actions))),
            desc="getting random samples",
            total=math.floor(sample_ratio * len(actions)),
        ):
            sample_locations.append((replay_idx, get_random_frame_idx(actions)))
            sample_idx += 1

    return np.array(sample_locations)


def load_data(dataset_dir, num_replays, all_replay_names, rand_obs=False):
    """Create train/val DataLoaders.

    - Default: EpisodicDataset for both splits (backward compatible).
    - Normalization stats are computed on train episodes only and reused for val.
    - tail_clip: if provided, excludes the last N timesteps of each episode in both datasets.
    """
    batch_size_train = cfg.training.batch_size
    batch_size_val = cfg.validation.batch_size
    print(all_replay_names)
    replay_names = np.random.choice(all_replay_names, size=num_replays)
    sample_idxs = get_sample_idxs(replay_names, cfg.training.sample_ratio)
    if num_replays == 1:
        # construct datasets
        dummy_norm_stats = {
            "qpos_mean": 0,
            "qpos_std": 1,
            "action_mean": 0,
            "action_std": 1,
        }
        dataset = EpisodicDataset(
            dataset_dir, dummy_norm_stats, sample_idxs, replay_names
        )

        # DataLoader configuration
        dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            pin_memory=True,
            collate_fn=collate_obstacles,
        )
        return dataloader, None, dummy_norm_stats

    print(f"\nData from: {dataset_dir}\n")
    # obtain train/val split at episode level
    shuffled_idxs = np.random.permutation(len(sample_idxs))
    train_indices = sample_idxs[
        shuffled_idxs[: int(cfg.training.train_ratio * len(sample_idxs))]
    ]
    val_indices = sample_idxs[
        shuffled_idxs[int(cfg.training.train_ratio * len(sample_idxs)) :]
    ]

    # obtain normalization stats from TRAIN EPISODES ONLY
    norm_stats = get_norm_stats(
        dataset_dir,
        replay_names,
        train_indices,
    )

    # construct datasets
    train_dataset = EpisodicDataset(
        dataset_dir, norm_stats, train_indices, replay_names
    )
    val_dataset = EpisodicDataset(
        dataset_dir, norm_stats, val_indices, replay_names, rand_obs=rand_obs
    )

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
        collate_fn=collate_obstacles,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size_val,
        shuffle=True,
        pin_memory=True,
        num_workers=n_workers,
        prefetch_factor=prefetch_factor,
        persistent_workers=True,
        collate_fn=collate_obstacles,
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


def get_random_frame_idx(actions):
    window_len = cfg.model.chunk_size
    frame_count = actions.shape[0]

    frame_id = 0

    valid = False
    while not valid:
        # Pick random frame within replay
        frame_id = random.randint(0, frame_count - window_len)

        try:
            get_action_window(actions, cfg.model.chunk_size, frame_id)
            valid = True
        except Exception:
            valid = False

    return frame_id


def get_random_sample(actions, poses, obstacles, jd, njs):
    window_len = cfg.model.chunk_size
    frame_count = actions.shape[0]

    frame_id = 0
    action_window = np.zeros((window_len, cfg.data.action_length), dtype=np.float32)

    valid = False
    while not valid:
        # Pick random frame within replay
        frame_id = random.randint(0, frame_count - window_len)

        try:
            action_window = get_action_window(actions, cfg.model.chunk_size, frame_id)
            valid = True
        except Exception:
            valid = False

    return (
        get_obs_window(obstacles, jd, njs, poses[frame_id, 0]),
        action_window,
        poses[frame_id, :],
    )


def get_actions_from_poses(poses):
    """Converts poses to actions array, discarding time and offsetting the array"""
    return np.concatenate((poses[1:, 1:], poses[-1:, 1:]), axis=0)


def save_replay(poses, obstacles, metadata, replay_name):
    """
    Convert replays to episodic hdf5 files
    """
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
    valid_t = np.all(obstacle[1] >= 0)

    # Obstacles are either red, blue, bomb, chain, wall
    is_blue = obstacle[3]
    is_red = obstacle[2]
    is_bomb_or_chain = obstacle[4]
    is_wall = not (is_blue or is_red or is_bomb_or_chain)

    valid_obs_type = is_red or is_blue or is_bomb_or_chain or is_wall

    # All non spatial values fit in range[0,1]
    valid_feat_ranges = (np.all(obstacle[2:] >= -1) and np.all(obstacle[2:] <= 1)).all()

    finite_value = np.all(np.isfinite(obstacle))

    return valid_t and valid_feat_ranges and valid_obs_type and finite_value


def normalise_rotations(action):
    try:
        for rot_idx in cfg.data.rot_idxs:
            rot_idx = torch.tensor(rot_idx) - 1
            action[rot_idx] = torch.tensor(
                Rotation.from_quat(action[rot_idx]).as_quat(), dtype=torch.float
            )
        return action
    except Exception as e:
        raise RuntimeError(f"Error in action rotation normalising: {e}")


def is_pose_valid(pose):
    curr_t = pose[0]
    valid_t = curr_t >= 0

    # Assert quarternion normalisation
    normalised_rotations = (
        np.isclose(np.linalg.norm(pose[4:8]), 1)
        and np.isclose(np.linalg.norm(pose[11:15]), 1)
        and np.isclose(np.linalg.norm(pose[18:22]), 1)
    )  # WARN: hardcoded rotation idxs

    not_nan = np.all(np.isfinite(pose))
    valid_magnitudes = np.all(pose[1:] <= 3) and np.all(pose[1:] >= -3)

    return valid_t and normalised_rotations and not_nan and valid_magnitudes
