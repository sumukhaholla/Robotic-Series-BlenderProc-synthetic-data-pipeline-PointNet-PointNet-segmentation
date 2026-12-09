import glob, os, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import SceneSegDataset
from model import PointNetSeg, tnet_regularizer

DATA = os.path.expanduser('~/blenderProc_Projects/dr_dataset_bproc/scenes')
CLASSES = ['table', 'scissors', 'scalpel']
M = len(CLASSES)
EPOCHS, BATCH, LR = 300, 8, 1e-3
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load the pretrained model and compare it with our model weights key and values
# pretrained model was actually trained with 9 in_channles(x,y,z,r,g,b,normalized_x, normalized_y, normalized_z)
def load_pretrained(model, path):
    scalar = np._core.multiarray.scalar if hasattr(np, '_core') else np.core.multiarray.scalar
    safe = [(scalar, 'numpy.core.multiarray.scalar'), np.dtype]
    if hasattr(np, 'dtypes'):
        safe += [np.dtypes.Float64DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(safe):
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
    pretrained = ckpt['model_state_dict']
    own = model.state_dict()
    skipped = []
    for name, w in pretrained.items():
        if name in own and own[name].shape == w.shape:
            own[name] = w
        else:
            skipped.append(f'{name} {tuple(w.shape)}')
    model.load_state_dict(own)
    print(f'loaded {len(pretrained) - len(skipped)}/{len(pretrained)} tensors, skipped:')
    for s in skipped:
        print('  ', s)

# Split by scenes initially not by file. The four views of one scene are near-duplicates. If some views go to training and other to validation, 
# the validation score is inflated
files = sorted(glob.glob(f'{DATA}/*.npy'))
scenes = sorted({os.path.basename(f).split('_')[0] for f in files})
random.seed(0)
random.shuffle(scenes)
val_scenes = set(scenes[:len(scenes) // 5])               # 20 % of scenes
train_files = [f for f in files if os.path.basename(f).split('_')[0] not in val_scenes]
val_files   = [f for f in files if os.path.basename(f).split('_')[0] in val_scenes]

train_loader = DataLoader(SceneSegDataset(train_files, train=True), BATCH, shuffle=True, drop_last=True) # drop_last = True prevents a final batch of size 1, which crashes BatchNorm
val_loader   = DataLoader(SceneSegDataset(val_files, train=False), BATCH)

# Lets for DEBUG, count labels in the validation files. Run this inside "train.py" after the split:
# vc = np.zeros(M)
# for f in val_files:
#     vc += np.bincount(np.load(f)[:, 3].astype(int), minlength=M)
# print('val label counts:', vc)

# Now lets do class weight calculation:
# In our point-cloud dataset, different classes have different numbers of points.
# For example, table points may significantly outnumber scissors and scalpel points.
# Without class weighting, the model may become biased towards the majority class
# (e.g., predicting "table" for most points) and achieve high accuracy while failing
# to correctly identify smaller objects.
#
# To reduce this class imbalance problem, we calculate a weight for each class
# based on its frequency across all train_files loaded via SceneSegDataset.
#
# np.bincount() counts the number of points belonging to each class, and
# inverse square-root frequency (1 / sqrt(frequency)) assigns higher weights
# to less frequent classes and lower weights to more frequent classes.
#
# We use the square root instead of pure inverse frequency to avoid excessively
# large weights for rare classes, making the weighting less aggressive. But if you find certain class's values are not improving, ditch the sqaure root
# and go for pure inverse
# Finally, the weights are normalized so that their average is 1 and converted
# into a PyTorch tensor. These weights are passed to CrossEntropyLoss, ensuring
# that mistakes on underrepresented classes contribute more to the training loss.
counts = np.zeros(M)
count_loader = DataLoader(SceneSegDataset(train_files, train=False), BATCH)
for _, lbl in count_loader:
    counts += np.bincount(lbl.numpy().ravel(), minlength=M)
print('sampled label fractions:', np.round(counts / counts.sum(), 3))
# weights = 1.0 / np.sqrt(counts / counts.sum())
weights = 1.0 / (counts / counts.sum())
weights = torch.tensor(weights / weights.sum() * M, dtype=torch.float32, device=dev)
print('class weights:', weights)


# Metrics from a confusion matrix. A single matrix gives you every scores
# Here, Overall accuracy is misleading here, because the table dominates. Ignore it as headline number.
# IoU per class is standard segmentation metric: overlap + union for each class. mIoU (the mean over classes) is the single numer to report
# In simple terms IoU tells us, how much model's predicted region overlaps with the actual region of an object. 
# So higher the value the better the predictions are for each classes. Formual: IoU = ((TP)/(TP + FP + FN))
# mIoU is nothing but average IoU across all classes. Higher is better. Because every class gets equal importance, regardless of how many points it contains
# Formula: mIoU = ((IoU of one class) + (IoU of second class) + (IoU of third class) ...) / (total classes there)
# F1 per class tell you whether the scalpel is handled well. Expect the scalpel to be lowest, since its the flattest object
# In simple terms F1 score tells how well your model balances two things:
#                   1. Precision: the model predicts scalpel, how often is it correct? and 
#                   2. Recall: Out of all actual scalpel points, how many did it find?
# Fromula: F1 = 2((Precision x Recall) / (Precision + Recall))
def metrics(gt, pred):
    cm = np.zeros((M, M), dtype=np.int64)
    np.add.at(cm, (gt, pred), 1)                 # rows = true class, cols = predicted
    tp = np.diag(cm)
    fp = cm.sum(0) - tp                          # predicted as c, but wasn't
    fn = cm.sum(1) - tp                          # was c, but missed
    iou = tp / np.maximum(tp + fp + fn, 1)
    f1  = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    acc = tp.sum() / cm.sum()
    return acc, iou, f1, cm


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    gts, preds = [], []
    for pts, lbl in loader:
        logits, _ = model(pts.to(dev))
        preds.append(logits.argmax(-1).cpu().numpy().ravel())
        gts.append(lbl.numpy().ravel())
    return metrics(np.concatenate(gts), np.concatenate(preds))

# Finally, the training loop
model = PointNetSeg(M, channel=9).to(dev)
load_pretrained(model, 'weights/best_model.pth')
criterion = nn.CrossEntropyLoss(weight=weights)
opt = torch.optim.Adam(model.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)

best_miou = 0
for epoch in range(EPOCHS):
    model.train()
    total = 0
    for pts, lbl in train_loader:
        pts, lbl = pts.to(dev), lbl.to(dev)
        logits, T_feat = model(pts)                               # (B, N, M)
        # Here, for loss calculation lets add two losses, that is 
        # 1. segmentation loss(checks whether the model correctly identifies each points)
        # 2. T-Net regularization loss (Encourages the transformation matrix to remain orthogonal)
        loss = criterion(logits.reshape(-1, M), lbl.reshape(-1)) \
               + 0.001 * tnet_regularizer(T_feat)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    sched.step()

    acc, iou, f1, cm = evaluate(model, val_loader)
    miou = iou.mean()
    print(f'epoch {epoch:02d} loss {total / len(train_loader):.3f} | acc {acc:.3f} mIoU {miou:.3f} | '
          + ' '.join(f'{c}: IoU {i:.2f} F1 {f:.2f}' for c, i, f in zip(CLASSES, iou, f1)))

    if miou > best_miou:
        best_miou = miou
        torch.save(model.state_dict(), 'weights/finetuned_best.pth')
        np.save('weights/best_confusion.npy', cm)
