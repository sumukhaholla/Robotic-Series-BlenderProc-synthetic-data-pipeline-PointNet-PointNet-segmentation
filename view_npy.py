# python3 view_npy.py ~/blenderProc_Projects/dr_dataset_bproc/scenes/scene00000_f0.npy   # one crop
# python3 view_npy.py ~/blenderProc_Projects/dr_dataset_bproc/scenes --center --spread 0.3          # all scalpels in a row
# python3 view_npy.py ~/blenderProc_Projects/dr_dataset_bproc --web                                  # browser viewer

#!/usr/bin/env python3
"""View DR crops (.npy, Nx3). Pass files and/or folders."""
import argparse, pathlib
import numpy as np
import open3d as o3d

CLASS_COLORS = {'scissors': [0.9, 0.3, 0.25], 'scalpel': [0.25, 0.55, 0.9]}

ap = argparse.ArgumentParser()
ap.add_argument('paths', nargs='+', help='.npy files or folders')
ap.add_argument('--web', action='store_true', help='serve viewer in browser at localhost:8888')
ap.add_argument('--center', action='store_true', help='centre each crop at origin')
ap.add_argument('--spread', type=float, default=0.0,
                help='with --center: lay crops out in a row, this many metres apart')
args = ap.parse_args()

files = []
for p in map(lambda s: pathlib.Path(s).expanduser(), args.paths):
    files += sorted(p.rglob('*.npy')) if p.is_dir() else [p]

geoms = []
for i, f in enumerate(files):
    pts = np.load(f)[:, :3].astype(np.float64)
    if args.center:
        pts = pts - pts.mean(axis=0) + [i * args.spread, 0, 0]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd.paint_uniform_color(CLASS_COLORS.get(f.parent.name, [0.7, 0.7, 0.7]))
    geoms.append(pcd)
    print(f'{f.name}: {len(pts)} points')

if args.web:
    o3d.visualization.webrtc_server.enable_webrtc()
    o3d.visualization.draw(geoms)              # open http://localhost:8888
else:
    o3d.visualization.draw_geometries(geoms, window_name='DR crops')