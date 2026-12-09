# BlenderProc to PointNet & PointNet++: synthetic point clouds for surgical-tool segmentation

Generate labelled point clouds of surgical tools (scissors, scalpels) with **BlenderProc**, then train **PointNet** and **PointNet++** to segment them, point by point. Part of a robotic pick-and-place project in Gazebo + ROS 2.

## Folder structure

```
blenderProc_Projects/
├── bproc_assets/        # tool meshes (.ply), one folder per class
├── convert_meshes.py    # STL → PLY conversion with trimesh
├── generate_dataset.py  # BlenderProc domain randomization → labelled .npy scenes
├── npy_to_ply.py        # convert .npy crops/scenes to coloured .ply
├── view_npy.py          # Open3D viewer for .npy files
├── pointnet_seg/        # PointNet: dataset.py, model.py, train.py, test_vis.py
├── pointnetpp_seg/      # PointNet++: dataset.py, model.py, train.py, test_vis.py
└── requirements.txt
```

`dr_dataset_bproc/`, `dr_ply_bproc/`, `pn_env/` and `*.pth` weights are not committed: they are generated or downloaded locally.

## Setup

```bash
python3 -m venv pn_env && source pn_env/bin/activate
pip install -r requirements.txt
blenderproc quickstart          # first run downloads Blender
```

## Pipeline

```bash
# 1. Meshes: STL → PLY
python3 convert_meshes.py

# 2. Generate data: random scenes, 4 views each → (N, 7) x y z r g b label
blenderproc run generate_dataset.py

# 3. Inspect
python3 view_npy.py ~/blenderProc_Projects/dr_dataset_bproc/scenes --center --spread 0.3
python3 npy_to_ply.py dr_dataset_bproc dr_ply_bproc --merge

# 4. Pretrained weights (S3DIS semantic segmentation) (Also there are my fine tuned weights inside the weights/ folder)
wget -O pointnet_seg/weights/best_model.pth \
  https://github.com/yanx27/Pointnet_Pointnet2_pytorch/raw/master/log/sem_seg/pointnet_sem_seg/checkpoints/best_model.pth
wget -O pointnetpp_seg/weights/best_model.pth \
  https://github.com/yanx27/Pointnet_Pointnet2_pytorch/raw/master/log/sem_seg/pointnet2_sem_seg/checkpoints/best_model.pth

# 5. Fine-tune and test (same for pointnetpp_seg/)
cd pointnet_seg && python3 train.py && python3 test_vis.py
```

## Labels

| id | class    |
|----|----------|
| 0  | table    |
| 1  | scissors |
| 2  | scalpel  |

Input features (9 channels): centred xyz / 0.3 m, rgb (0–1), xyz normalized to the ROI box.
Metrics: per-class IoU, mIoU and F1 from a confusion matrix.

## Credits

- [BlenderProc](https://github.com/DLR-RM/BlenderProc) for synthetic data generation
- [Pointnet_Pointnet2_pytorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch) for the pretrained S3DIS weights and reference layer names