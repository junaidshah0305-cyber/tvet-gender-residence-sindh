"""Partial least squares path modelling (PLS-SEM), written to match SmartPLS 4 settings.

Settings reproduced from the authors' SmartPLS 4 report on the same file:
  - indicators standardized with the population standard deviation (divide by n);
  - initial outer weights all 1;
  - path weighting scheme for the inner proxies;
  - Mode A (reflective) outer weights;
  - stop when no outer weight changes by more than 1e-7, at most 3,000 iterations;
  - path coefficients by ordinary least squares on the standardized construct scores.

References for the algorithm: Lohmoeller (1989), Hair et al. (2022).

The functions take plain numpy arrays so that bootstrap and permutation loops stay fast.
"""

import numpy as np


class Model:
    """A path model: blocks of indicators and directed paths between constructs."""

    def __init__(self, blocks, paths):
        self.names = list(blocks)
        self.blocks = {k: list(v) for k, v in blocks.items()}
        self.paths = list(paths)
        self.J = len(self.names)
        self.pos = {n: i for i, n in enumerate(self.names)}
        self.indicators = [x for n in self.names for x in self.blocks[n]]
        self.slices = []
        start = 0
        for n in self.names:
            k = len(self.blocks[n])
            self.slices.append(slice(start, start + k))
            start += k
        D = np.zeros((self.J, self.J), dtype=bool)
        for a, b in self.paths:
            D[self.pos[a], self.pos[b]] = True
        self.D = D
        self.pred = [list(np.flatnonzero(D[:, j])) for j in range(self.J)]
        self.succ = [list(np.flatnonzero(D[j, :])) for j in range(self.J)]
        self.endog = [j for j in range(self.J) if self.pred[j]]

    def matrix(self, X):
        """Pick this model's indicator columns, in model order, from a DataFrame."""
        return X[self.indicators].to_numpy(dtype=float)


def standardize(A):
    """Centre each column and divide by its population standard deviation (ddof = 0)."""
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    if np.any(sd == 0):
        raise ValueError("an indicator has zero variance in this sample")
    return (A - mu) / sd


def fit(model, A, tol=1e-7, max_iter=3000):
    """Estimate the model; see _fit. Floating-point warnings from the BLAS library are
    silenced (numpy 2 with Apple Accelerate raises spurious ones in matmul), and every
    result is then checked to be finite instead."""
    with np.errstate(all="ignore"):
        est = _fit(model, A, tol, max_iter)
    if not (np.all(np.isfinite(est["Y"])) and np.all(np.isfinite(est["B"]))):
        raise FloatingPointError("non-finite PLS result")
    return est


def _fit(model, A, tol=1e-7, max_iter=3000):
    """Estimate the model on raw indicator matrix A (n x p, columns in model.indicators order).

    Returns a dict with outer weights W (list of arrays, for standardized indicators),
    loadings L, construct scores Y (n x J, standardized), the construct correlation
    matrix C, path coefficients B (J x J, B[i, j] = path i -> j), R2 (length J), and the
    number of iterations used.
    """
    n = A.shape[0]
    Z = standardize(A)
    S = model.slices
    W = [np.ones(s.stop - s.start) for s in S]
    W = [w / np.std(Z[:, s] @ w) for w, s in zip(W, S)]

    for iteration in range(1, max_iter + 1):
        Y = np.column_stack([Z[:, s] @ w for s, w in zip(S, W)])
        C = (Y.T @ Y) / n
        E = np.zeros((model.J, model.J))
        for j in range(model.J):
            P = model.pred[j]
            if P:
                E[P, j] = np.linalg.solve(C[np.ix_(P, P)], C[P, j])
            for k in model.succ[j]:
                E[k, j] = C[k, j]
        proxy = Y @ E
        W_new = []
        for j, s in enumerate(S):
            w = Z[:, s].T @ proxy[:, j] / n
            w = w / np.std(Z[:, s] @ w)
            W_new.append(w)
        change = max(np.max(np.abs(a - b)) for a, b in zip(W_new, W))
        W = W_new
        if change < tol:
            break
    else:
        raise RuntimeError("PLS algorithm did not converge")

    Y = np.column_stack([Z[:, s] @ w for s, w in zip(S, W)])
    C = (Y.T @ Y) / n
    L = [Z[:, s].T @ Y[:, j] / n for j, s in enumerate(S)]
    B = np.zeros((model.J, model.J))
    R2 = np.full(model.J, np.nan)
    for j in model.endog:
        P = model.pred[j]
        b = np.linalg.solve(C[np.ix_(P, P)], C[P, j])
        B[P, j] = b
        R2[j] = float(b @ C[P, j])
    return {"W": W, "L": L, "Y": Y, "C": C, "B": B, "R2": R2, "iterations": iteration, "n": n,
            "mean": A.mean(axis=0), "sd": A.std(axis=0)}


def path(model, est, a, b):
    return est["B"][model.pos[a], model.pos[b]]


# ---------------------------------------------------------------------------
# Measurement quality criteria (Hair et al., 2022; Dijkstra and Henseler, 2015;
# Henseler, Ringle and Sarstedt, 2015)
# ---------------------------------------------------------------------------

def reliability(model, A, est):
    """Cronbach's alpha, rho_A, rho_C and AVE for each construct with two or more indicators."""
    Z = standardize(A)
    R = np.corrcoef(Z, rowvar=False)
    out = {}
    for j, (name, s) in enumerate(zip(model.names, model.slices)):
        k = s.stop - s.start
        lam = est["L"][j]
        w = est["W"][j]
        Rb = R[s, s]
        if k < 2:
            out[name] = dict(alpha=np.nan, rho_A=np.nan, rho_C=np.nan, AVE=np.nan)
            continue
        mean_r = (Rb.sum() - k) / (k * (k - 1))
        alpha = k * mean_r / (1 + (k - 1) * mean_r)
        off = Rb - np.diag(np.diag(Rb))
        ww = np.outer(w, w)
        rho_A = (w @ w) ** 2 * (w @ off @ w) / (w @ (ww - np.diag(np.diag(ww))) @ w)
        rho_C = lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum())
        AVE = np.mean(lam ** 2)
        out[name] = dict(alpha=alpha, rho_A=rho_A, rho_C=rho_C, AVE=AVE)
    return out


def htmt(R, idx_a, idx_b):
    """Heterotrait-monotrait ratio from an indicator correlation matrix R."""
    het = np.mean(np.abs(R[np.ix_(idx_a, idx_b)]))

    def mono(idx):
        sub = np.abs(R[np.ix_(idx, idx)])
        k = len(idx)
        return (sub.sum() - k) / (k * (k - 1))

    return het / np.sqrt(mono(idx_a) * mono(idx_b))


def htmt_matrix(model, A):
    R = np.corrcoef(A, rowvar=False)
    idx = [list(range(s.start, s.stop)) for s in model.slices]
    out = {}
    for a in range(model.J):
        for b in range(a + 1, model.J):
            if len(idx[a]) > 1 and len(idx[b]) > 1:
                out[(model.names[a], model.names[b])] = htmt(R, idx[a], idx[b])
    return out


def outer_vif(model, A):
    R = np.corrcoef(A, rowvar=False)
    out = {}
    for name, s in zip(model.names, model.slices):
        if s.stop - s.start < 2:
            continue
        inv = np.linalg.inv(R[s, s])
        for code, v in zip(model.blocks[name], np.diag(inv)):
            out[code] = v
    return out


def inner_vif(model, est):
    C = est["C"]
    out = {}
    for j in model.endog:
        P = model.pred[j]
        if len(P) == 1:
            out[(model.names[P[0]], model.names[j])] = 1.0
            continue
        inv = np.linalg.inv(C[np.ix_(P, P)])
        for p, v in zip(P, np.diag(inv)):
            out[(model.names[p], model.names[j])] = v
    return out


def f_squared(model, est):
    C = est["C"]
    out = {}
    for j in model.endog:
        P = model.pred[j]
        r2_full = est["R2"][j]
        for p in P:
            rest = [q for q in P if q != p]
            r2_red = 0.0 if not rest else float(np.linalg.solve(C[np.ix_(rest, rest)], C[rest, j]) @ C[rest, j])
            out[(model.names[p], model.names[j])] = (r2_full - r2_red) / (1 - r2_full)
    return out


def cross_loadings(model, A, est):
    Z = standardize(A)
    with np.errstate(all="ignore"):
        out = (Z.T @ est["Y"]) / A.shape[0]
    return out


def scale_scores(model, A, est):
    """Construct scores on the 1-5 answer scale.

    The standardized weights are divided by each indicator's standard deviation and
    rescaled to sum to one, so each score is a weighted average of the raw answers.
    """
    out = np.zeros((A.shape[0], model.J))
    for j, s in enumerate(model.slices):
        u = est["W"][j] / est["sd"][s]
        u = u / u.sum()
        out[:, j] = A[:, s] @ u
    return out
