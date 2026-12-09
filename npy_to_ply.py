# python3 npy_to_ply.py ~/bproc_env/dr_dataset_bproc ~/bproc_env/dr_ply_bproc --merge
# python3 npy_to_ply.py ~/bproc_env/dr_dataset_bproc ~/bproc_env/dr_ply_bproc

#!/usr/bin/env python3
"""Convert DR dataset crops (.npy, Nx3) to coloured .ply files."""
import argparse
import pathlib
import numpy as np

CLASS_COLORS = {
    'scissors': (230, 80, 60),
    'scalpel':  (60, 140, 230),
}
DEFAULT_COLOR = (200, 200, 200)


def write_ply(path, pts, rgb):
    cols = np.tile(np.array(rgb), (len(pts), 1))
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, 'w') as f:
        f.write(header)
        np.savetxt(f, np.hstack([pts[:, :3], cols]), fmt='%.6f %.6f %.6f %d %d %d')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', help='e.g. ~/dr_dataset')
    ap.add_argument('out', help='output folder for .ply files')
    ap.add_argument('--merge', action='store_true',
                    help='also write one .ply per episode with all objects together')
    args = ap.parse_args()

    root = pathlib.Path(args.dataset).expanduser()
    out = pathlib.Path(args.out).expanduser()
    episodes = {}                                     # 'ep00012' -> [(pts, color), ...]

    for npy in sorted(root.glob('*/*.npy')):
        cls = npy.parent.name                         # folder name = class label
        pts = np.load(npy)
        color = CLASS_COLORS.get(cls, DEFAULT_COLOR)

        (out / cls).mkdir(parents=True, exist_ok=True)
        write_ply(out / cls / f'{npy.stem}.ply', pts, color)

        ep = npy.stem.split('_')[0]                   # 'ep00012_scissors_1' -> 'ep00012'
        episodes.setdefault(ep, []).append((pts, color))

    if args.merge:
        (out / 'episodes').mkdir(parents=True, exist_ok=True)
        for ep, items in episodes.items():
            pts = np.vstack([p for p, _ in items])
            cols = np.vstack([np.tile(c, (len(p), 1)) for p, c in items])
            # write_ply takes one colour, so write merged files directly:
            with open(out / 'episodes' / f'{ep}.ply', 'w') as f:
                f.write("ply\nformat ascii 1.0\n"
                        f"element vertex {len(pts)}\n"
                        "property float x\nproperty float y\nproperty float z\n"
                        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                        "end_header\n")
                np.savetxt(f, np.hstack([pts, cols]), fmt='%.6f %.6f %.6f %d %d %d')

    print(f'Converted {sum(len(v) for v in episodes.values())} crops '
          f'from {len(episodes)} episodes → {out}')


if __name__ == '__main__':
    main()