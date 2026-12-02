import sys, time, os
import numpy as np
from scipy.linalg import eigh
import torch, torch.nn as nn
nt = int(sys.argv[1]); torch.set_num_threads(nt)
n, d, q, H = 3000, 384, 1000, 1024
rs = np.random.RandomState(0)
X = torch.tensor(rs.randn(n, d), dtype=torch.float32); Y = torch.tensor(rs.randn(n, q), dtype=torch.float32)
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln, s.fc1, s.act, s.drop, s.fc2 = nn.LayerNorm(d), nn.Linear(d, H), nn.GELU(), nn.Dropout(0.1), nn.Linear(H, q)
    def forward(s, x): return s.fc2(s.drop(s.act(s.fc1(s.ln(x)))))
net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
t0 = time.time()
for ep in range(30):
    perm = torch.randperm(n)
    for i in range(0, n, 256):
        idx = perm[i:i+256]; loss = ((Y[idx] - net(X[idx]))**2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
print('threads %d: %.3f s/epoch' % (nt, (time.time()-t0)/30), flush=True)
