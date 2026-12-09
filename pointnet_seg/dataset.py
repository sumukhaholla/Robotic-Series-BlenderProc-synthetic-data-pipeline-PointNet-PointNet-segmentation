# Normally when we do normalization of our pointcloud for instance weights that I downloaded is from S3DIS and auther normalized x and y
# by mean of points(that is mean of x,y,z) and for z it was using min of pointcloud then normalization was done. And there it works because
# z is the room's vertical axis, and z - min means "hight above the floor". Your points are in the Camera frame, where z is depth and the camera's 
# orientation changes with every view. So "z - min" would mean "distance from the nearest point", which has no physical meaning.
# So, we can use this technique instead:
# 1. Center all three axes on the centroid. This removes where the scene happens to sit relative to the camera
# 2. Divide by a fixed constant (0.3 m), not by each sample's maximum radius. Per-sample scaling would make a scalpel look a different size in every scene,
# depending on how large the ROI was. Real size is a strong cue, so keep it consistent.

import numpy as np
import torch
from torch.utils.data import Dataset

SCALE = 0.3 # meters; keeps coordinates roughly in [-1, 1] for our ROI sizes

def make_features(xyz, rgb):
    centred = normalize(xyz)                                        # ch 0-2: centred / 0.3 m. Tells where each point sits relative to the scene centre
    loc = (xyz - xyz.min(axis=0)) / np.maximum(np.ptp(xyz, axis=0), 1e-6)   # ch 6-8: 0..1 in ROI answers: "where in the ROI box is this point", scaled 0-1
    return np.hstack([centred, rgb, loc])                           # (N, 9)

def color_jitter(rgb):
    rgb = rgb * np.random.uniform(0.7, 1.3)                         # global brightness
    rgb = rgb + np.random.normal(0, 0.02, size=rgb.shape)           # per-point noise
    return np.clip(rgb, 0, 1)

def normalize(xyz):
    xyz = xyz - xyz.mean(axis=0)
    return xyz / SCALE

def augment(xyz):
    # 1. random in-plane rotation about the camera's viewing axis (z) — a tilted camera
    a = np.random.uniform(-np.pi, np.pi)
    R = np.array([[np.cos(a), -np.sin(a), 0],
                  [np.sin(a),  np.cos(a), 0],
                  [0,          0,         1]])
    xyz = xyz @ R.T
    # 2. depth noise along the viewing ray, growing with distance (like a real ToF camera)
    r = np.linalg.norm(xyz, axis=1, keepdims=True)
    xyz = xyz + (xyz / r) * np.random.normal(0, 0.002 * r**2, size=r.shape)
    # 3. small per-point jitter
    return xyz + np.random.normal(0, 0.0005, size=xyz.shape)

class SceneSegDataset(Dataset):
    def __init__(self, files, n_points=8192, train=True):
        self.files = files
        self.n_points = n_points
        self.train = train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        data = np.load(self.files[i])                                # (N, 7)
        xyz, rgb, label = data[:, :3], data[:, 3:6], data[:, -1].astype(np.int64)

        idx = np.random.choice(len(xyz), self.n_points, replace=len(xyz) < self.n_points)
        xyz, rgb, label = xyz[idx], rgb[idx], label[idx]

        if self.train:
            xyz = augment(xyz)
            rgb = color_jitter(rgb)

        feat = make_features(xyz, rgb)
        return torch.from_numpy(feat.T).float(), torch.from_numpy(label)   # (9, N)
