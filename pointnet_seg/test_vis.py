import glob, os, random
import numpy as np
import torch
import matplotlib.pyplot as plt
from dataset import normalize
from dataset import make_features
from model import PointNetSeg

CLASSES = ['table', 'scissors', 'scalpel']
COLORS = np.array([[0.75, 0.75, 0.75], [0.9, 0.3, 0.25], [0.25, 0.55, 0.9]])
N_POINTS = 8192 # 4096

model = PointNetSeg(len(CLASSES), channel=9)
model.load_state_dict(torch.load('weights/finetuned_best.pth', map_location='cpu', weights_only=True))
model.eval()

f = random.choice(glob.glob(os.path.expanduser('~/blenderProc_Projects/dr_dataset_bproc/scenes/*.npy')))
data = np.load(f)
idx = np.random.choice(len(data), N_POINTS, replace=len(data) < N_POINTS)
xyz, rgb, gt = data[idx, :3], data[idx, 3:6], data[idx, -1].astype(int)

with torch.no_grad():
    inp = torch.from_numpy(make_features(xyz, rgb).T).float().unsqueeze(0)   # (1, 9, N)
    logits, _ = model(inp)
    pred = logits[0].argmax(-1).numpy()

print(f'{os.path.basename(f)}: accuracy {(pred == gt).mean():.3f}')
for name, arr in [('gt', gt), ('pred', pred)]:
    u, c = np.unique(arr, return_counts=True)
    print(name, dict(zip([CLASSES[i] for i in u], c)))

fig = plt.figure(figsize=(16, 5))
panels = [('Ground truth', COLORS[gt]),
          ('Prediction', COLORS[pred]),
          ('Errors (red)', np.where((pred != gt)[:, None], [1, 0, 0], [0.85, 0.85, 0.85]))]
for k, (title, col) in enumerate(panels, start=1):
    ax = fig.add_subplot(1, 3, k, projection='3d')
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=col, s=1)
    ax.set_title(title)
    ax.set_box_aspect(np.ptp(xyz, axis=0))       # true proportions, no axis stretching
    ax.view_init(elev=-90, azim=-90)             # look along camera z (camera's own view)
plt.tight_layout()
plt.show()