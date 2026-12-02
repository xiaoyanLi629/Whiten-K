"""Tests of the reference implementation: python3 test_whitened_losses.py"""
import numpy as np
import torch

import whitened_losses as W

rng = np.random.RandomState(0)
n, q, K = 800, 40, 6
Z = rng.randn(n, q) @ np.diag(np.linspace(3.0, 0.3, q)) @ rng.randn(q, q) / np.sqrt(q)
Y = Z + 0.3 * rng.randn(n, q)

# 1. PW-K loss equals (1/K) sum_k (v_k' e)^2 / lam_k and is unchanged if the K directions are listed in another order
V, lam = W.pca_directions(Y, K)
U = W.pw_directions(Y, K)
e = torch.tensor(rng.randn(50, q), dtype=torch.float64)
ref = float(np.mean([(e.numpy() @ V[:, k]) ** 2 / lam[k] for k in range(K)]))
assert abs(float(W.directions_loss(e, U)) - ref) < 1e-10
perm = rng.permutation(K)
assert abs(float(W.directions_loss(e, U[:, perm])) - ref) < 1e-10
# the whitened coordinates of the training targets have unit variance and are uncorrelated
Zw = (Y - Y.mean(0)) @ U
assert np.allclose(np.cov(Zw.T), np.eye(K), atol=1e-8)

# 2. SNR directions solve the generalised eigenproblem and are normalised against the remainder
Yx = 0.6 * Z + 0.05 * rng.randn(n, q)
Us, mu = W.snr_directions(Y, Yx, K)
Cs, Cr = np.cov(Yx.T), np.cov((Y - Yx).T) + 1e-6 * np.eye(q)
assert np.allclose(Cs @ Us, (Cr @ Us) * mu[None, :], atol=1e-6)
assert np.allclose(Us.T @ Cr @ Us, np.eye(K), atol=1e-6)
assert np.all(np.diff(mu) <= 1e-12)

# 3. the ridge refit equals the normal-equation solution and recovers a noiseless linear map
H = rng.randn(300, 20)
B = rng.randn(20, 5)
Ytrue = H @ B + 0.7
Wr = W.ridge_refit(H, Ytrue, 1e-8)
assert np.allclose(np.concatenate([H, np.ones((300, 1))], 1) @ Wr, Ytrue, atol=1e-5)

# 4. gradient shares of Proposition 1: for lambda_k ~ k^-1 and flat predictability the top-5 / rank-21-128 share ratio is 27 under MSE and 0.040 under PW
k = np.arange(1, 129, dtype=float)
lam_k = k ** -1.0
mse_share = W.gradient_share(lam_k, np.ones(128), np.ones(128))
pw_share = W.gradient_share(lam_k, np.ones(128), 1.0 / lam_k)
r_mse = mse_share[:5].mean() / mse_share[20:128].mean()
r_pw = pw_share[:5].mean() / pw_share[20:128].mean()
assert abs(r_mse - 26.9) < 0.2 and abs(r_pw - 0.040) < 0.002, (r_mse, r_pw)
print('all tests passed (MSE ratio %.1f, PW ratio %.3f)' % (r_mse, r_pw))
