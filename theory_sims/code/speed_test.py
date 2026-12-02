import time, numpy as np
from scipy.linalg import eigh
import torch, torch.nn as nn
torch.set_num_threads(4)
n, d, q, H = 3000, 384, 1000, 1024
rs = np.random.RandomState(0)
X = torch.tensor(rs.randn(n, d), dtype=torch.float32)
Y = torch.tensor(rs.randn(n, q), dtype=torch.float32)
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln, s.fc1, s.act, s.drop, s.fc2 = nn.LayerNorm(d), nn.Linear(d, H), nn.GELU(), nn.Dropout(0.1), nn.Linear(H, q)
    def hidden(s, x): return s.act(s.fc1(s.ln(x)))
    def forward(s, x): return s.fc2(s.drop(s.hidden(x)))
net = Net()
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
t0 = time.time()
for ep in range(5):
    perm = torch.randperm(n)
    for i in range(0, n, 256):
        idx = perm[i:i+256]
        loss = ((Y[idx] - net(X[idx]))**2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
t1 = time.time()
print('train s/epoch (4 threads): %.3f' % ((t1-t0)/5))
# eval-like cost: ridge refit
net.eval()
t0 = time.time()
with torch.no_grad():
    Htr = net.hidden(X)
    mh, my = Htr.mean(0), Y.mean(0)
    A, Yc = Htr - mh, Y - my
    t_a = time.time()
    w, Q = torch.linalg.eigh(A.T @ A)
    t_b = time.time()
    QtAY = Q.T @ (A.T @ Yc)
    Hev = net.hidden(X[:800])
    HQ = (Hev - mh) @ Q
    outs = torch.stack([HQ @ (QtAY / (w + lam).unsqueeze(1)) + my for lam in [1e1,1e2,1e3,1e4,1e5,1e6,1e7]])
t1 = time.time()
print('refit eval total %.3f s (eigh %.3f s)' % (t1-t0, t_b-t_a))
