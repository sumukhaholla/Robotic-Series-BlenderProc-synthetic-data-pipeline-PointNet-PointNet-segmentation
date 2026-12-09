import torch
import torch.nn as nn
import torch.nn.functional as F

# @brief about TNet: Main goal of Transformation Network(or TNet) is to find out a kxk matrix that represents point cloud in general, 
# so it learns a matrix that can align the input cloud into a more consistent orientation. In a way, TNet learns a transformation that makes the 
# network's input representation more consistant. Also here,
# Batch normalization is done to make training faster and more stable by normalizing layer activations across each mini-batch
class TNet(nn.Module):
    """Predicts a kxk matrix that aligns its input, It's a small PointNet of its own."""
    def __init__(self, in_ch, k):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv1d(in_ch, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(1024) 
        self.bn4, self.bn5 = nn.BatchNorm1d(512), nn.BatchNorm1d(256)
    def forward(self, x): # (B, in_ch, N)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2)[0] # (B, 1024)
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x) # (B, k*k)
        I = torch.eye(self.k, device=x.device).flatten()
        return (x + I).view(-1, self.k, self.k) # starts near identity = "do nothing" and Finally with the help of .view() we are getting out put as k*k

class PointNetEncoder(nn.Module):
    def __init__(self, channel=3):
        super().__init__()
        self.stn = TNet(channel, 3)
        self.conv1 = nn.Conv1d(channel, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(1024)
        self.fstn = TNet(64, 64)
    def forward(self, x): #(B, 3, N)
        N = x.shape[2] # Get the number of dim: 2 that is size of N
        T = self.stn(x) #(B, 3, 3)
        xyz, extra = x[:, :3], x[:, 3:]
        xyz = torch.bmm(xyz.transpose(2, 1), T).transpose(2, 1)
        x = torch.cat([xyz, extra], 1)                 # back to (B, C, N)
        x = F.relu(self.bn1(self.conv1(x))) # (B, 64, N)

        T_feat = self.fstn(x) # (B, 64, 64)
        x = torch.bmm(x.transpose(2,1), T_feat).transpose(2,1) #(B, 64, N)
        point_feat = x # Local features (B, 64, N)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x)) # (B, 1024, N)
        g = torch.max(x, 2, keepdim=True)[0] # gloabl feature (B, 1024, 1)
        g = g.repeat(1, 1, N) # Copy to every point because later we need to add global feature to local feature that is (B, 1024, 1) + (B, 64, N)
                              # Here you can see that 1 and N are different dims, so we repeate (B, 1024, 1) to every N then it becomes (B, 1024, N)
        return torch.cat([g, point_feat], 1), T_feat #(B, 1088, N)
                                                     # Here we are sending T_feat because later we can do Orthogonal loss computation, to make T_feat
                                                     # close to Identity matrix. that is by ||I - T_feat(T_feat.transpose)|| where T_feat being orthogoanl
                                                     # and when we multiply T_feat(T_feat.orthogonal) it should yield Identity matrix
                                                     # By making this closer to Identity matirx, we preserve the relationships between feature dimensions rather
                                                     # than arbitrarily distorting them

class PointNetSeg(nn.Module):
    def __init__(self, num_classes, channel=3):
        super().__init__()
        self.feat = PointNetEncoder(channel)
        self.conv1 = nn.Conv1d(1088, 512, 1)
        self.conv2 = nn.Conv1d(512, 256, 1)
        self.conv3 = nn.Conv1d(256, 128, 1)
        self.conv4 = nn.Conv1d(128, num_classes, 1)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(512), nn.BatchNorm1d(256), nn.BatchNorm1d(128)

    def forward(self, x):
        x, T_feat = self.feat(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)                              # (B, m, N) raw scores
        return x.transpose(2, 1), T_feat               # (B, N, m)
                                                       # Its okay to have raw scores for now, because nn.CrossEntropyLoss applies the softmax itself,
                                                       # which is simpler and numerically stable.

# Regulizer is needed becasue 64 x 64 matrix has 4096 free numbers, and without a constraint it can distort the features badly.
# Encouraging it to be orthogonal means it can rotate features but not crush them.
def tnet_regularizer(T):
    """Push the 64x64 feature transform towards a rotation: ||I - T·Tᵀ||."""
    I = torch.eye(T.shape[1], device=T.device)
    return torch.mean(torch.norm(I - torch.bmm(T, T.transpose(2, 1)), dim=(1, 2)))

if __name__ == "__main__":
    model = PointNetSeg(3)
    out, _ = model(torch.rand(2, 3, 4096))
    print(out.shape)          # torch.Size([2, 4096, 3])
