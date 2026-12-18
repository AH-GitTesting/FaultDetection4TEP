"""
Process-monitoring models for Tennessee Eastman fault detection.

All models are *one-class*: they are fitted on fault-free data only and never
see a fault label. Each model exposes

    fit(Xtrain)                  -> learn the normal-operation model
    scores(X) -> dict name: 1-D array of monitoring statistics (NaN where the
                 lag window is not yet full)

Control limits are set afterwards from independent fault-free validation data
(see `Limits`), so every statistic gets an empirical limit with the same nominal
per-sample false-alarm rate.

Models
------
PCA     static PCA, Hotelling T^2 and SPE (Q)               - Kresta et al. 1991
DPCA    PCA on time-lagged data, T^2 and Q                   - Ku et al. 1995
CVA     canonical variate analysis state-space monitor,
        Ts^2 (state), Tr^2 (residual canonical variates), Q  - Russell et al. 2000
AE      under-complete autoencoder on lagged data (ML),
        reconstruction error SPE and latent T^2
FCVA    proposed "fused CVA" detector: CVA statistics + exponentially weighted
        (EWMA) memory statistics on the canonical variates, fused into one
        normalised index with a single calibrated threshold
"""
import numpy as np


# ----------------------------------------------------------------------------- helpers
class Scaler:
    """Autoscaling; drops variables that are (almost) constant in normal data."""

    def fit(self, X, tol=1e-8):
        self.mu = X.mean(0)
        sd = X.std(0, ddof=1)
        self.keep = sd > tol * np.maximum(1.0, np.abs(self.mu))
        self.sd = np.where(self.keep, sd, 1.0)
        return self

    def transform(self, X):
        return ((X - self.mu) / self.sd)[:, self.keep]


def as_list(X):
    return list(X) if isinstance(X, (list, tuple)) else [X]


def lagged(Z, l):
    """Row t = [z_t, z_{t-1}, ..., z_{t-l+1}]; first l-1 rows are NaN."""
    n, m = Z.shape
    out = np.full((n, m * l), np.nan)
    for j in range(l):
        out[l - 1:, j * m:(j + 1) * m] = Z[l - 1 - j:n - j]
    return out


def ewma(x, lam):
    """EWMA along axis 0, started at zero (the normal mean of a centred signal).
    NaN rows (incomplete lag window) are skipped and kept NaN."""
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    m = np.zeros(x.shape[1:]) if x.ndim > 1 else 0.0
    for t in range(len(x)):
        if np.any(np.isnan(x[t])):
            continue
        m = lam * x[t] + (1 - lam) * m
        out[t] = m
    return out


def inv_sqrt(S, ridge=1e-6):
    w, V = np.linalg.eigh(S + ridge * np.trace(S) / len(S) * np.eye(len(S)))
    w = np.maximum(w, 1e-12)
    return (V / np.sqrt(w)) @ V.T, (V * np.sqrt(w)) @ V.T


# ----------------------------------------------------------------------------- PCA / DPCA
class PCAMonitor:
    name = "PCA"

    def __init__(self, lags=1, cpv=0.90):
        self.l, self.cpv = lags, cpv
        if lags > 1:
            self.name = "DPCA"

    def fit(self, X):
        X = as_list(X)
        self.sc = Scaler().fit(np.vstack(X))
        Z = np.vstack([lagged(self.sc.transform(x), self.l) for x in X])
        Z = Z[~np.isnan(Z).any(1)]
        self.mu2, self.sd2 = Z.mean(0), Z.std(0, ddof=1)        # re-centre lagged block
        Z = (Z - self.mu2) / self.sd2
        _, S, Vt = np.linalg.svd(Z, full_matrices=False)
        lam = S ** 2 / (len(Z) - 1)
        self.a = int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.cpv) + 1)
        self.P, self.lam = Vt[:self.a].T, lam[:self.a]
        return self

    def _z(self, X):
        Z = lagged(self.sc.transform(X), self.l)
        return (Z - self.mu2) / self.sd2

    def scores(self, X):
        Z = self._z(X)
        T = Z @ self.P
        E = Z - T @ self.P.T
        return {f"{self.name} T2": np.sum(T ** 2 / self.lam, 1),
                f"{self.name} Q": np.sum(E ** 2, 1)}

    def residuals(self, X):
        """Per-variable SPE contributions (for diagnosis), current-time block."""
        Z = self._z(X)
        E = Z - (Z @ self.P) @ self.P.T
        m = int(self.sc.keep.sum())
        return E[:, :m] ** 2


# ----------------------------------------------------------------------------- CVA
class CVAMonitor:
    """Canonical variate analysis monitor (Larimore 1990; Russell et al. 2000).

    past   p_t = [y_t, ..., y_{t-l+1}]       (includes the current sample, so no
    future f_t = [y_{t+1}, ..., y_{t+l}]      extra one-sample delay at run time)
    H = Spp^-1/2 Spf Sff^-1/2 = U S V';  states x_t = U_k' Spp^-1/2 p_t
    Ts2 = |x|^2,  Tr2 = |U_r' Spp^-1/2 p|^2,  Q = |p - Spp^1/2 U_k U_k' Spp^-1/2 p|^2
    """
    name = "CVA"

    def __init__(self, lags=3, order=30, energy=0.99):
        self.l, self.k, self.energy = lags, order, energy

    def fit(self, X):
        X = as_list(X)
        self.sc = Scaler().fit(np.vstack(X))
        Ps, Fs = [], []
        for x in X:                      # build past/future pairs run by run
            Y = self.sc.transform(x)
            n = len(Y)
            Ps.append(lagged(Y, self.l)[self.l - 1:n - self.l])
            Fs.append(np.hstack([Y[self.l + j:n - self.l + 1 + j] for j in range(self.l)]))
        P, F = np.vstack(Ps), np.vstack(Fs)
        self.pm = P.mean(0)
        P, F = P - self.pm, F - F.mean(0)
        N = len(P) - 1
        Spp, Sff, Spf = P.T @ P / N, F.T @ F / N, P.T @ F / N
        self.Wp, self.Sp_half = inv_sqrt(Spp)
        Wf, _ = inv_sqrt(Sff)
        U, s, _ = np.linalg.svd(self.Wp @ Spf @ Wf)
        self.cc = s
        if self.k is None:   # order: smallest k holding `energy` of sum of squared canonical correlations
            e = np.cumsum(s ** 2) / np.sum(s ** 2)
            self.k = int(np.searchsorted(e, self.energy) + 1)
        self.U = U
        self.Uk, self.Ur = U[:, :self.k], U[:, self.k:]
        return self

    def canon(self, X):
        """Whitened past vector z_t (identity covariance in normal training data)."""
        Pl = lagged(self.sc.transform(X), self.l) - self.pm
        return Pl, Pl @ self.Wp.T

    def scores(self, X):
        Pl, Zw = self.canon(X)
        xs, xr = Zw @ self.Uk, Zw @ self.Ur
        Phat = (xs @ self.Uk.T) @ self.Sp_half.T
        return {"CVA Ts2": np.sum(xs ** 2, 1), "CVA Tr2": np.sum(xr ** 2, 1),
                "CVA Q": np.sum((Pl - Phat) ** 2, 1)}


# ----------------------------------------------------------------------------- proposed FCVA
class FusedCVAMonitor(CVAMonitor):
    """Proposed detector: CVA + EWMA memory, fused into one index.

    Fast channels   : Ts2, Tr2, Q                       (abrupt faults)
    Memory channels : MEWMA of the state vector x_t       (small/slow mean shifts)
                      MEWMA of the residual variates      (small mean shifts not
                                                           seen by the states)
                      EWMA of Ts2 and of Tr2              (variance increases:
                                                           random-variation faults)
    MEWMA covariance is estimated empirically on the training data because the
    canonical states are autocorrelated (textbook lam/(2-lam) formula would be wrong).
    The fused index R_t = max_c S_c(t)/L_c is thresholded once (see Limits).
    """
    name = "FCVA"

    ALL = ("Ts2", "Tr2", "Q", "MEWMA state", "MEWMA resid", "EWMA Ts2", "EWMA Tr2")

    def __init__(self, lags=3, order=30, energy=0.99, lam=0.1, channels=ALL):
        super().__init__(lags, order, energy)
        self.lam, self.channels = lam, tuple(channels)

    def fit(self, X):
        X = as_list(X)
        super().fit(X)
        burn = int(3 / self.lam)
        XS, XR, MS, MR = [], [], [], []
        for x in X:
            _, Zw = self.canon(x)
            Zw = Zw[~np.isnan(Zw).any(1)]
            xs, xr = Zw @ self.Uk, Zw @ self.Ur
            XS.append(xs); XR.append(xr)
            MS.append(ewma(xs, self.lam)[burn:]); MR.append(ewma(xr, self.lam)[burn:])
        self.Cs = np.linalg.pinv(np.cov(np.vstack(MS).T))
        self.Cr = np.linalg.pinv(np.cov(np.vstack(MR).T), rcond=1e-8)
        self.base_Ts2 = np.mean(np.sum(np.vstack(XS) ** 2, 1))
        self.base_Tr2 = np.mean(np.sum(np.vstack(XR) ** 2, 1))
        return self

    def scores(self, X):
        Pl, Zw = self.canon(X)
        xs, xr = Zw @ self.Uk, Zw @ self.Ur
        Phat = (xs @ self.Uk.T) @ self.Sp_half.T
        Ts2, Tr2 = np.sum(xs ** 2, 1), np.sum(xr ** 2, 1)
        ms, mr = ewma(xs, self.lam), ewma(xr, self.lam)
        # EWMA of squared statistics; started at their normal mean
        eT = ewma(np.c_[Ts2 - self.base_Ts2, Tr2 - self.base_Tr2], self.lam)
        S = {"Ts2": Ts2, "Tr2": Tr2, "Q": np.sum((Pl - Phat) ** 2, 1),
                "MEWMA state": np.einsum("ij,jk,ik->i", ms, self.Cs, ms),
                "MEWMA resid": np.einsum("ij,jk,ik->i", mr, self.Cr, mr),
                "EWMA Ts2": eT[:, 0], "EWMA Tr2": eT[:, 1]}
        return {k: S[k] for k in self.channels}


# ----------------------------------------------------------------------------- autoencoder (ML)
class AEMonitor:
    """Under-complete MLP autoencoder on lagged, autoscaled data (scikit-learn).
    Statistics: reconstruction SPE and Mahalanobis T2 of the bottleneck code."""
    name = "AE"

    def __init__(self, lags=2, hidden=(64, 16, 64), seed=0):
        self.l, self.hidden, self.seed = lags, hidden, seed

    def fit(self, X):
        from sklearn.neural_network import MLPRegressor
        X = as_list(X)
        self.sc = Scaler().fit(np.vstack(X))
        Z = np.vstack([lagged(self.sc.transform(x), self.l) for x in X])
        Z = Z[~np.isnan(Z).any(1)]
        self.net = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh",
                                alpha=1e-4, learning_rate_init=1e-3, max_iter=400,
                                early_stopping=True, validation_fraction=0.15,
                                n_iter_no_change=25, random_state=self.seed).fit(Z, Z)
        C = self._code(Z)
        self.cmu, self.cinv = C.mean(0), np.linalg.pinv(np.cov(C.T))
        return self

    def _code(self, Z):
        h = Z
        for W, b in zip(self.net.coefs_[:2], self.net.intercepts_[:2]):
            h = np.tanh(h @ W + b)
        return h

    def scores(self, X):
        Z = lagged(self.sc.transform(X), self.l)
        ok = ~np.isnan(Z).any(1)
        spe, t2 = np.full(len(Z), np.nan), np.full(len(Z), np.nan)
        R = self.net.predict(Z[ok])
        spe[ok] = np.sum((Z[ok] - R) ** 2, 1)
        d = self._code(Z[ok]) - self.cmu
        t2[ok] = np.einsum("ij,jk,ik->i", d, self.cinv, d)
        return {"AE T2": t2, "AE SPE": spe}


# ----------------------------------------------------------------------------- limits
class Limits:
    """Empirical control limits from independent fault-free validation data.

    Each statistic gets the (1-alpha) quantile of its validation values.
    For a fused detector a single threshold is put on R = max_c S_c / L_c, again
    at the (1-alpha) quantile of R on validation data, so the overall per-sample
    false-alarm rate stays at alpha instead of growing with the number of channels.
    """

    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def fit(self, score_list):
        keys = score_list[0].keys()
        cat = {k: np.concatenate([s[k] for s in score_list]) for k in keys}
        self.L = {k: np.nanquantile(v, 1 - self.alpha) for k, v in cat.items()}
        R = np.nanmax(np.vstack([cat[k] / self.L[k] for k in keys]), 0)
        self.Rlim = np.nanquantile(R, 1 - self.alpha)
        return self

    def alarms(self, s):
        out = {k: v > self.L[k] for k, v in s.items()}
        R = np.nanmax(np.vstack([s[k] / self.L[k] for k in s]), 0)
        return out, R / self.Rlim
