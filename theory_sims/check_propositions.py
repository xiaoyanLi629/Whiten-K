"""check_propositions.py: numerical checks of every statement in the theory appendix, on random problems.  NumPy only.

    python check_propositions.py

Each check prints the largest deviation between the closed form and an independent computation, and fails if it exceeds the stated tolerance."""
import numpy as np

rng = np.random.default_rng(0)
FAILED = []


def report(name, err, tol):
    ok = err <= tol
    if not ok:
        FAILED.append(name)
    print(f'{"ok  " if ok else "FAIL"} {name:78s} max deviation {err:.2e} (tolerance {tol:.0e})')


def spd(n, spread=3.0):
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    return Q @ np.diag(np.exp(rng.uniform(-spread / 2, spread / 2, n))) @ Q.T


def mpow(S, a):
    w, V = np.linalg.eigh(S)
    return (V * w ** a) @ V.T


def joint(p, q):
    """Random positive definite covariance of (x, y)."""
    S = spd(p + q, 4.0)
    return S[:p, :p], S[p:, :p], S[p:, p:]


# ---------------------------------------------------------------- Lemma: the refit depends on the representation only
H, Y = rng.standard_normal((60, 7)), rng.standard_normal((60, 5))
Q = np.linalg.qr(rng.standard_normal((7, 7)))[0]
T = rng.standard_normal((7, 7)) + 3 * np.eye(7)
ridge = lambda H_, lam: H_ @ np.linalg.solve(H_.T @ H_ + lam * np.eye(H_.shape[1]), H_.T @ Y)
report('refit: ridge predictions unchanged by an orthogonal map of the features', np.abs(ridge(H, 2.5) - ridge(H @ Q, 2.5)).max(), 1e-10)
report('refit: least-squares predictions depend only on the column space', np.abs(ridge(H, 1e-11) - ridge(H @ T, 1e-11)).max(), 1e-6)

# ---------------------------------------------------------------- Proposition 1: width-limited optimum
p, q, K, r = 9, 8, 6, 3
for trial in range(3):
    Sxx, Syx, Syy = joint(p, q)
    U = rng.standard_normal((q, K))
    C = U.T @ Syx @ mpow(Sxx, -0.5)
    P, s, Qt = np.linalg.svd(C, full_matrices=False)
    Bstar = (P[:, :r] * s[:r]) @ Qt[:r] @ mpow(Sxx, -0.5)
    loss = lambda W: 0.5 * np.trace(U.T @ (Syy - W @ Syx.T - Syx @ W.T + W @ Sxx @ W.T) @ U)
    formula = 0.5 * (np.trace(U.T @ Syy @ U) - np.sum(s[:r] ** 2))
    Wstar = U @ np.linalg.solve(U.T @ U, Bstar)
    report(f'prop 1 (trial {trial}): the stated minimiser attains the stated minimum', abs(loss(Wstar) - formula), 1e-9)
    best, bestB = np.inf, None
    for start in range(6):                                                      # alternating least squares over W2 (q x r) W1 (r x p)
        W2 = rng.standard_normal((q, r))
        M = U @ U.T
        for _ in range(3000):
            A = W2.T @ M @ W2
            W1 = np.linalg.solve(A, W2.T @ M @ Syx @ np.linalg.inv(Sxx))
            G = W1 @ Sxx @ W1.T
            W2 = Syx @ W1.T @ np.linalg.inv(G)
        val = loss(W2 @ W1)
        if val < best:
            best, bestB = val, U.T @ W2 @ W1
    report(f'prop 1 (trial {trial}): alternating least squares finds no lower loss, same value', abs(best - formula), 1e-6)
    report(f'prop 1 (trial {trial}): and the same projected map U^T W', np.abs(bestB - Bstar).max() / np.abs(Bstar).max(), 1e-3)

# aligned case: which directions are kept
q = p = 12
Vq = np.linalg.qr(rng.standard_normal((q, q)))[0]
Ap = np.linalg.qr(rng.standard_normal((p, p)))[0]
lam = np.sort(np.exp(rng.uniform(-3, 2, q)))[::-1]
rho = rng.uniform(0.05, 0.95, q)
Syx = (Vq * (rho * np.sqrt(lam))) @ Ap.T
K, r = 9, 4
for name, U, score in (('MSE keeps the largest rho^2 lambda', np.eye(q) / np.sqrt(q), rho ** 2 * lam), ('PW-K keeps the largest rho among the first K', Vq[:, :K] / np.sqrt(lam[:K] * K), np.where(np.arange(q) < K, rho ** 2, -1))):
    _, _, Qt = np.linalg.svd(U.T @ Syx, full_matrices=False)
    kept = np.argsort(score)[::-1][:r]
    proj_a = Ap[:, kept] @ Ap[:, kept].T
    proj_b = Qt[:r].T @ Qt[:r]
    report('corollary (aligned): ' + name, np.abs(proj_a - proj_b).max(), 1e-8)

# full whitening = canonical correlation analysis; no capacity limit = same solution for every loss
p, q = 7, 5
Sxx, Syx, Syy = joint(p, q)
U = mpow(Syy, -0.5) @ np.linalg.qr(rng.standard_normal((q, q)))[0]
s = np.linalg.svd(U.T @ Syx @ mpow(Sxx, -0.5), compute_uv=False)
cc = np.sqrt(np.sort(np.linalg.eigvals(np.linalg.solve(Syy, Syx @ np.linalg.solve(Sxx, Syx.T))).real)[::-1])
report('corollary: with U U^T = Syy^-1 the singular values are the canonical correlations', np.abs(s - cc).max(), 1e-9)
Wols = Syx @ np.linalg.inv(Sxx)
errs = []
for _ in range(5):
    U = rng.standard_normal((q, q))
    grad = U @ U.T @ (Wols @ Sxx - Syx)
    errs.append(np.abs(grad).max())
report('corollary: the unconstrained least-squares map is stationary for every weighting', max(errs), 1e-9)

# ---------------------------------------------------------------- Proposition 2: invariances of the bases
q = 9
Cs, Cr = spd(q), spd(q)


def snr_basis(Cs, Cr, K):
    Li = np.linalg.inv(np.linalg.cholesky(Cr))
    w, E = np.linalg.eigh(Li @ Cs @ Li.T)
    o = np.argsort(w)[::-1]
    return (Li.T @ E[:, o])[:, :K], w[o][:K]


def pw_basis(S, K):
    w, V = np.linalg.eigh(S)
    o = np.argsort(w)[::-1][:K]
    return V[:, o] / np.sqrt(w[o] * K)


e = rng.standard_normal((q, 40))
A = rng.standard_normal((q, q)) + 2 * np.eye(q)
Q = np.linalg.qr(rng.standard_normal((q, q)))[0]
Syy = spd(q)
val = lambda U, E: np.sum((U.T @ E) ** 2, 0)
for K in (3, 9):
    U1, m1 = snr_basis(Cs, Cr, K)
    U2, m2 = snr_basis(A @ Cs @ A.T, A @ Cr @ A.T, K)
    report(f'prop 2: SNR-{K} loss and ratios unchanged by an invertible map of the outputs', max(np.abs(val(U1, e) - val(U2, A @ e)).max() / val(U1, e).max(), np.abs(m1 - m2).max()), 1e-8)
    report(f'prop 2: SNR-{K} directions: U^T Cr U = I and U^T Cs U = diag(mu)', max(np.abs(U1.T @ Cr @ U1 - np.eye(K)).max(), np.abs(U1.T @ Cs @ U1 - np.diag(m1)).max()), 1e-9)
U1, _ = snr_basis(Cs, Cr, q)
report('prop 2: with K = q, U U^T = Cr^-1', np.abs(U1 @ U1.T - np.linalg.inv(Cr)).max(), 1e-9)
report('prop 2: PW-3 unchanged by a rotation and a global rescaling', np.abs(val(pw_basis(Syy, 3), e) - val(pw_basis(6.25 * Q @ Syy @ Q.T, 3), 2.5 * Q @ e)).max(), 1e-8)
report('prop 2: PW-q unchanged by every invertible map (Mahalanobis loss)', np.abs(val(pw_basis(Syy, q), e) - val(pw_basis(A @ Syy @ A.T, q), A @ e)).max() / val(pw_basis(Syy, q), e).max(), 1e-8)
diff = np.abs(val(pw_basis(Syy, 3), e) - val(pw_basis(A @ Syy @ A.T, 3), A @ e)).max() / val(pw_basis(Syy, 3), e).max()
report('prop 2: PW-3 does change under a general invertible map (counter-example)', 0.0 if diff > 1e-2 else 1.0, 0.5)

# ---------------------------------------------------------------- Proposition 3: full-width head against K-wide head
q, d, K, n = 10, 6, 4, 200
H = rng.standard_normal((d, n))
Y = rng.standard_normal((q, n))
U = rng.standard_normal((q, K))
Z = U.T @ Y
W2 = 0.1 * rng.standard_normal((q, d))
B = U.T @ W2
eta = 1e-3
gmax = 0.0
for _ in range(2000):
    gf = -U @ ((Z - U.T @ W2 @ H) @ H.T) / n                                     # full-width head
    gk = -((Z - B @ H) @ H.T) / n                                                # K-wide head, preconditioned by U^T U
    dh_full = -(U.T @ W2).T @ (Z - U.T @ W2 @ H)
    dh_k = -B.T @ (Z - B @ H)
    gmax = max(gmax, np.abs(dh_full - dh_k).max())
    W2 -= eta * gf
    B -= eta * (U.T @ U) @ gk
report('prop 3: U^T W2 follows the K-wide head preconditioned by U^T U', np.abs(U.T @ W2 - B).max(), 1e-9)
report('prop 3: same gradient with respect to the representation', gmax, 1e-8)

# ---------------------------------------------------------------- Proposition 4: gradient allocation
q, p, d, m = 14, 11, 40, 8
V = np.linalg.qr(rng.standard_normal((q, q)))[0][:, :m]
Ax = np.linalg.qr(rng.standard_normal((p, p)))[0][:, :m]
s = rng.uniform(0.1, 1.5, m)
w = rng.uniform(0.2, 2.0, m)
Syx = (V * s) @ Ax.T
M = (V * w) @ V.T
sig = 0.7
acc, exact = np.zeros(1), 0.0
tot, N = 0.0, 40000
for i in range(N):
    W2 = sig * rng.standard_normal((q, d))
    G = W2.T @ M @ Syx
    g2 = np.sum(G ** 2)
    if i < 50:
        exact = max(exact, abs(g2 - np.sum((w * s) ** 2 * np.sum((W2.T @ V) ** 2, 0))) / g2)
    tot += g2
report('prop 4: exact decomposition of the squared gradient norm over directions', exact, 1e-10)
report('prop 4: expectation sigma^2 d sum m_k^2 s_k^2 (Monte Carlo)', abs(tot / N / (sig ** 2 * d * np.sum((w * s) ** 2)) - 1), 1e-2)

# ---------------------------------------------------------------- Proposition 5: pace
m = 5
d, q, p = 12, 9, 8
V = np.linalg.qr(rng.standard_normal((q, q)))[0][:, :m]
Ax = np.linalg.qr(rng.standard_normal((p, p)))[0][:, :m]
R = np.linalg.qr(rng.standard_normal((d, d)))[0][:, :m]
s, w, u0 = rng.uniform(0.5, 1.5, m), rng.uniform(0.3, 1.5, m), 1e-3
Syx, M = (V * s) @ Ax.T, (V * w) @ V.T
W1 = (R * np.sqrt(u0)) @ Ax.T
W2 = (V * np.sqrt(u0)) @ R.T
dt, T_end = 2e-4, 4.0
for step in range(int(T_end / dt)):
    E = M @ (Syx - W2 @ W1)
    W1, W2 = W1 + dt * W2.T @ E, W2 + dt * E @ W1.T
u = np.array([V[:, k] @ W2 @ W1 @ Ax[:, k] for k in range(m)])
ulog = s / (1 + (s / u0 - 1) * np.exp(-2 * w * s * T_end))
offdiag = np.abs(V.T @ W2 @ W1 @ Ax - np.diag(u)).max()
report('prop 5: full matrix gradient flow keeps the modes decoupled', offdiag, 1e-9)
report('prop 5: each mode follows the logistic solution', np.abs(u - ulog).max(), 2e-3)
kappa = 0.8
W1 = (R * np.sqrt(kappa)) @ Ax.T
W2 = np.zeros((q, d))
for step in range(int(T_end / dt)):
    W2 = W2 + dt * M @ (Syx - W2 @ W1) @ W1.T
u = np.array([V[:, k] @ W2 @ W1 @ Ax[:, k] for k in range(m)])
report('prop 5: frozen first layer gives u_k = s_k (1 - exp(-kappa m_k t))', np.abs(u - s * (1 - np.exp(-kappa * w * T_end))).max(), 2e-3)

# ---------------------------------------------------------------- Proposition 6: finite samples
n, p, d = 80, 15, 10
X = rng.standard_normal((n, d)) @ rng.standard_normal((d, p))
beta = 0.12 * rng.standard_normal(p)
P = X @ np.linalg.pinv(X)
s2, sigma = np.sum((X @ beta) ** 2) / n, 1.3
N = 200000
eps = sigma * rng.standard_normal((n, N))
Pe = P @ eps
for nu in (0.0, 0.35, 1.0):
    mc = np.mean(np.sum(((nu - 1) * (X @ beta)[:, None] + nu * Pe) ** 2, 0)) / n
    th = (1 - nu) ** 2 * s2 + nu ** 2 * sigma ** 2 * d / n
    report(f'prop 6: excess risk at shrinkage {nu} (Monte Carlo)', abs(mc / th - 1), 1e-2)
theta = s2 / sigma ** 2
grid = np.linspace(0, 1, 100001)
risk = (1 - grid) ** 2 * s2 + grid ** 2 * sigma ** 2 * d / n
report('prop 6: optimal shrinkage n theta / (n theta + d)', abs(grid[np.argmin(risk)] - n * theta / (n * theta + d)), 1e-4)

print()
print('all checks passed' if not FAILED else f'{len(FAILED)} checks failed: {FAILED}')
raise SystemExit(1 if FAILED else 0)
