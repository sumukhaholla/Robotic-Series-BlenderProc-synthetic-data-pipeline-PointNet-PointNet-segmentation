import torch
import torch.nn as nn
import torch.nn.functional as F

# index_points: pick points by index. It works whether idx is (B, S) or (B, S, K)
# Where,
# B = batch size (or number of point clouds)
# S = Number of center points (selected from FPS function)
# K = Number of neighbouring points
# batch has shape (B, 1) or (B, 1, 1), so it broadcasts against idx. Element [b, s] then means "point idx[b, s] of scene b"
def index_points(points, idx):
    """ points (B, N, C), idx (B, S) or (B, S, K)  and returns (B, S, C) or (B, S, K, C)"""
    B = points.shape[0]
    batch = torch.arange(B, device=points.device).view(B, *([1] * (idx.dim() - 1)))
    return points[batch, idx]

# Furthest point sampling (FPS) chooses centers that cover the whole scene eventually
# Random picks cluster where points are dense, in our case mostly table points. But FPS spreads centers evenly over the space, 
# so small objects still get centers on them
def farthest_point_sample(xyz, npoint):
    """xyz (B, N, 3) → indices (B, npoint)"""
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    distance = torch.full((B, N), 1e10, device=xyz.device)       # distance to nearest chosen centre
    farthest = torch.randint(0, N, (B,), device=xyz.device)      # random first centre
    batch = torch.arange(B, device=xyz.device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centre = xyz[batch, farthest].unsqueeze(1)               # (B, 1, 3)
        d = ((xyz - centre) ** 2).sum(-1)                        # (B, N)
        distance = torch.minimum(distance, d)
        farthest = distance.argmax(-1)                           # next: point farthest from all centres
    return centroids

# Ball query: for each center, find up to K neighbours within the radius
# If neighbours are less around the center point, then we repeat first neighbour 
# since we know that first neighbour for every center is center point itself, so repeating it doesn't change the result
def ball_query(radius, nsample, xyz, new_xyz):
    """xyz (B, N, 3), new_xyz (B, S, 3) → neighbour indices (B, S, nsample)"""
    B, N, _ = xyz.shape
    S = new_xyz.shape[1]
    d2 = torch.cdist(new_xyz, xyz) ** 2                          # (B, S, N) squared distances
    idx = torch.arange(N, device=xyz.device).expand(B, S, N).clone()
    idx[d2 > radius ** 2] = N                                    # mark points outside the ball as N
    idx = idx.sort(dim=-1)[0][:, :, :nsample]                    # first nsample in-ball indices
    first = idx[:, :, :1].expand_as(idx)
    return torch.where(idx == N, first, idx)                     # too few neighbours? repeat the first

# Set abstraction: down-sample, group, run min-PointNet on each group
# The key line is local_xyz. Subtracting the centre makes each patch describe its own shape,
# independent of where it sits in the scene. This is the "local PointNet" that plain PointNet doesn't have. 
# The names mlp_convs and mlp_bns, and the concatenation order (local xyz first, then features), 
# match the checkpoint exactly, which is what lets the weights load.
class SetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp):
        super().__init__()
        self.npoint, self.radius, self.nsample = npoint, radius, nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last = in_channel
        for out in mlp:
            self.mlp_convs.append(nn.Conv2d(last, out, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out))
            last = out

    def forward(self, xyz, feats):                               # (B, N, 3), (B, N, D)
        centre_idx = farthest_point_sample(xyz, self.npoint)
        new_xyz = index_points(xyz, centre_idx)                  # (B, S, 3)
        group_idx = ball_query(self.radius, self.nsample, xyz, new_xyz)        # (B, S, K)

        local_xyz = index_points(xyz, group_idx) - new_xyz.unsqueeze(2)        # relative to centre
        grouped = torch.cat([local_xyz, index_points(feats, group_idx)], -1)   # (B, S, K, 3+D)

        x = grouped.permute(0, 3, 2, 1)                          # (B, 3+D, K, S) for Conv2d
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            x = F.relu(bn(conv(x)))
        x = x.max(2)[0]                                          # max over neighbours to (B, C', S)
        return new_xyz, x.permute(0, 2, 1)                       # (B, S, 3), (B, S, C')

# Feature propogation: setAbstraction() function used to reduce the points where as FeaturePropogation() takes that course points to dense points
# similar to how U-net functions
class FeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super().__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last = in_channel
        for out in mlp:
            self.mlp_convs.append(nn.Conv1d(last, out, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out))
            last = out

    def forward(self, xyz_dense, xyz_sparse, feats_dense, feats_sparse):
        d2 = torch.cdist(xyz_dense, xyz_sparse) ** 2             # (B, N, S)
        d2, idx = d2.topk(3, dim=-1, largest=False)              # 3 nearest sparse points
        w = 1.0 / (d2 + 1e-8)
        w = w / w.sum(-1, keepdim=True)                          # inverse-distance weights, sum to 1
        interp = (index_points(feats_sparse, idx) * w.unsqueeze(-1)).sum(2)    # (B, N, C)

        x = interp if feats_dense is None else torch.cat([feats_dense, interp], -1)
        x = x.permute(0, 2, 1)                                   # (B, C, N) for Conv1d
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            x = F.relu(bn(conv(x)))
        return x.permute(0, 2, 1)                                # (B, N, C')

# Now the whole network layer
# dataset.py divides coordinates by SCALE = 0.3. So, radius 0.1 is 3 cm in reality, then 6, 12, and 24 cm at the deeper levels. 
# The first level's 3cm patches are about the size of a scissors ring or a scalpel's blade tip. That's exactly the detail that settles a contact point,
# so keeping SCALE = 0.3 sounds good!
class PointNet2Seg(nn.Module):
    def __init__(self, num_classes, channel=9):
        super().__init__()
        #                         centres radius  K   in-channels      MLP
        self.sa1 = SetAbstraction(1024,   0.1,  32, channel + 3,    [32, 32, 64])
        self.sa2 = SetAbstraction(256,    0.2,  32, 64 + 3,         [64, 64, 128])
        self.sa3 = SetAbstraction(64,     0.4,  32, 128 + 3,        [128, 128, 256])
        self.sa4 = SetAbstraction(16,     0.8,  32, 256 + 3,        [256, 256, 512])
        self.fp4 = FeaturePropagation(256 + 512, [256, 256])
        self.fp3 = FeaturePropagation(128 + 256, [256, 256])
        self.fp2 = FeaturePropagation(64 + 256,  [256, 128])
        self.fp1 = FeaturePropagation(128,       [128, 128, 128])
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.conv2 = nn.Conv1d(128, num_classes, 1)

    def forward(self, x):                                        # (B, C, N), same input as PointNet
        x = x.permute(0, 2, 1)                                   # (B, N, C)
        l0_xyz, l0 = x[..., :3], x

        l1_xyz, l1 = self.sa1(l0_xyz, l0)                        # 1024 pts × 64
        l2_xyz, l2 = self.sa2(l1_xyz, l1)                        # 256 pts × 128
        l3_xyz, l3 = self.sa3(l2_xyz, l2)                        # 64 pts × 256
        l4_xyz, l4 = self.sa4(l3_xyz, l3)                        # 16 pts × 512

        l3 = self.fp4(l3_xyz, l4_xyz, l3, l4)                    # back to 64 pts × 256
        l2 = self.fp3(l2_xyz, l3_xyz, l2, l3)                    # 256 pts × 256
        l1 = self.fp2(l1_xyz, l2_xyz, l1, l2)                    # 1024 pts × 128
        l0 = self.fp1(l0_xyz, l1_xyz, None, l1)                  # all N pts × 128

        h = l0.permute(0, 2, 1)
        h = self.drop1(F.relu(self.bn1(self.conv1(h))))
        return self.conv2(h).permute(0, 2, 1)                    # (B, N, m) raw scores


if __name__ == '__main__':
    out = PointNet2Seg(3)(torch.rand(2, 9, 4096))
    print(out.shape)          # torch.Size([2, 4096, 3])