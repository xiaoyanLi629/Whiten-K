"""Reference implementation of the losses and the readout refit of the paper (anonymised for submission).

Equal-weight losses on K whitened output directions, for a model that maps inputs to q outputs:
    PW-K   the K leading principal components of the (standardised) training targets, each scaled to unit variance;
    SNR-K  the K leading generalised eigenvectors of  cov(Y_pred_from_other_subjects) v = mu cov(Y - Y_pred) v  (v' C_r v = 1),
           i.e. the directions in which the cross-subject-predictable signal stands out most against the remainder.
All losses have the form  L(e) = mean over the batch and the K directions of (u_k' e)^2  with e = y - y_hat.
The readout can be refitted after training in closed form by ridge regression on the hidden representation (all q outputs).
Everything is plain NumPy / PyTorch; nothing here depends on the experiments' code.
"""
import numpy as np
import torch


def standardise(Y_train, eps=1e-8):
    """per-output standardisation with training statistics; returns (mean, std)"""
    mu = Y_train.mean(0)
    sd = Y_train.std(0)
    return mu, np.where(sd > 1e-6 * np.median(sd), sd + eps, 1.0)


def pca_directions(Y_train, K):
    """K leading principal directions V (q, K) and eigenvalues lam (K,) of the training targets (rows = samples, columns = outputs)."""
    Yc = Y_train - Y_train.mean(0)
    _, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    lam = S ** 2 / (len(Y_train) - 1)
    return Vt[:K].T.copy(), lam[:K].copy()


def pw_directions(Y_train, K):
    """U = V / sqrt(lam): the whitened directions of PW-K, so that L = mean (U' e)^2 = (1/K) sum_k (v_k' e)^2 / lam_k"""
    V, lam = pca_directions(Y_train, K)
    return V / np.sqrt(lam)[None, :]


def snr_directions(Y_train, Y_cross, K, jitter=1e-6):
    """SNR-K directions. Y_cross is the (cross-fitted) prediction of Y_train from the other subjects' responses (same shape as Y_train).
    Solves C_s u = mu C_r u with u' C_r u = 1, C_s = cov(Y_cross), C_r = cov(Y_train - Y_cross), and returns U (q, K) and mu (K,), sorted by mu."""
    Cs = np.cov(Y_cross.T)
    Cr = np.cov((Y_train - Y_cross).T) + jitter * np.eye(Y_train.shape[1])
    L = np.linalg.cholesky(Cr)
    Li = np.linalg.inv(L)
    mu, W = np.linalg.eigh(Li @ Cs @ Li.T)
    mu, W = mu[::-1], W[:, ::-1]
    U = Li.T @ W
    return U[:, :K].copy(), mu[:K].copy()


def directions_loss(err, U):
    """equal-weight loss on the directions U (q, K): mean over the batch and the K directions of (U' e)^2.  err: torch tensor (batch, q)"""
    U = torch.as_tensor(U, dtype=err.dtype, device=err.device)
    return ((err @ U) ** 2).mean()


def mse_loss(err):
    return (err ** 2).mean()


def ridge_refit(H, Y, lam):
    """closed-form ridge readout on a hidden representation H (n, d) for all outputs Y (n, q): returns W (d + 1, q) with an unpenalised intercept."""
    Hc = np.concatenate([H, np.ones((len(H), 1))], axis=1)
    R = lam * np.eye(Hc.shape[1])
    R[-1, -1] = 0.0
    return np.linalg.solve(Hc.T @ Hc + R, Hc.T @ Y)


def ridge_refit_cv(H, Y, lams, val_fraction=0.2, seed=0):
    """choose lam on a held-out part of the training rows (the paper chooses it on an inner validation fold), then refit on all rows"""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(H))
    nv = int(len(H) * val_fraction)
    va, tr = idx[:nv], idx[nv:]
    best, best_lam = -np.inf, None
    for lam in lams:
        W = ridge_refit(H[tr], Y[tr], lam)
        P = np.concatenate([H[va], np.ones((len(va), 1))], axis=1) @ W
        r = np.mean([np.corrcoef(P[:, j], Y[va, j])[0, 1] for j in range(Y.shape[1]) if Y[va, j].std() > 0])
        if r > best:
            best, best_lam = r, lam
    return ridge_refit(H, Y, best_lam), best_lam


def gradient_share(spectrum, rho2, m):
    """first-layer gradient share of each output direction at initialisation in the two-layer linear surrogate: proportional to m_k^2 rho_k^2 lambda_k (Proposition 1)"""
    s = (m ** 2) * rho2 * spectrum
    return s / s.sum()
