"""Mesin Holt-Winters (Triple Exponential Smoothing) — mengikuti materi Pertemuan 10.

Inisialisasi (dua musim pertama, 2L data):
    A_L = rata-rata Y_1..Y_L
    T_L = SUM(Y_{L+i} - Y_i) / L^2
    S_i = Y_i - A_L   (aditif)   |   Y_i / A_L (multiplikatif),  i = 1..L
Iterasi dimulai pada periode L+1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class HWResult:
    model: str
    L: int
    alpha: float
    beta: float
    gamma: float
    y: np.ndarray            # data aktual (n)
    A: np.ndarray            # level   (n)  -> valid dari indeks L-1
    T: np.ndarray            # tren    (n)
    S: np.ndarray            # musiman (n)
    fitted: np.ndarray       # ramalan satu langkah, NaN untuk t <= L
    forecast: np.ndarray     # ramalan ke depan (m)
    A0: float                # A_L
    T0: float                # T_L
    S0: np.ndarray           # S_1..S_L
    mse: float
    rmse: float
    mae: float
    mape: float              # dalam persen
    naive_mse: float
    naive_mape: float
    n_eval: int

    @property
    def errors(self) -> np.ndarray:
        return self.y - self.fitted


def _run(y: np.ndarray, L: int, a: float, b: float, g: float, mult: bool, horizon: int = 0):
    n = len(y)
    A = np.full(n, np.nan)
    T = np.full(n, np.nan)
    S = np.full(n, np.nan)
    F = np.full(n, np.nan)

    A0 = y[:L].mean()
    T0 = float(np.sum(y[L:2 * L] - y[:L]) / L ** 2)
    S[:L] = y[:L] / A0 if mult else y[:L] - A0
    A[L - 1], T[L - 1] = A0, T0

    for t in range(L, n):
        F[t] = (A[t - 1] + T[t - 1]) * S[t - L] if mult else A[t - 1] + T[t - 1] + S[t - L]
        base = y[t] / S[t - L] if mult else y[t] - S[t - L]
        A[t] = a * base + (1 - a) * (A[t - 1] + T[t - 1])
        T[t] = b * (A[t] - A[t - 1]) + (1 - b) * T[t - 1]
        S[t] = g * (y[t] / A[t] if mult else y[t] - A[t]) + (1 - g) * S[t - L]

    fc = np.empty(horizon)
    for m in range(1, horizon + 1):
        s = S[n - L + (m - 1) % L]            # S_{t-L+m}, berulang tiap L periode
        lv = A[n - 1] + m * T[n - 1]
        fc[m - 1] = lv * s if mult else lv + s
    return A, T, S, F, fc, A0, T0


def _mse(y, L, a, b, g, mult):
    _, _, _, F, _, _, _ = _run(y, L, a, b, g, mult)
    e = y[L:] - F[L:]
    v = float(np.mean(e ** 2))
    return v if np.isfinite(v) else 1e18


def optimize_params(y: np.ndarray, L: int, mult: bool):
    """Cari (alpha, beta, gamma) dengan MSE terkecil: grid kasar + penghalusan L-BFGS-B."""
    grid = np.arange(0.01, 1.0, 0.1)
    best = (np.inf, 0.2, 0.1, 0.3)
    for a in grid:
        for b in grid:
            for g in grid:
                m = _mse(y, L, a, b, g, mult)
                if m < best[0]:
                    best = (m, a, b, g)
    r = minimize(lambda x: _mse(y, L, *x, mult), best[1:], bounds=[(0, 1)] * 3, method="L-BFGS-B")
    x = r.x if r.fun <= best[0] else np.array(best[1:])
    return tuple(float(round(v, 2)) for v in x)


def holt_winters(y, L: int, alpha: float, beta: float, gamma: float,
                 mult: bool = False, horizon: int = 12) -> HWResult:
    y = np.asarray(y, dtype=float)
    if len(y) < 2 * L:
        raise ValueError(f"Data minimal 2 musim penuh (2L = {2 * L} data); tersedia {len(y)}.")
    if mult and np.any(y <= 0):
        raise ValueError("Model multiplikatif membutuhkan semua nilai data > 0.")

    A, T, S, F, fc, A0, T0 = _run(y, L, alpha, beta, gamma, mult, horizon)
    e = y[L:] - F[L:]
    n_eval = len(e)
    mse = float(np.mean(e ** 2))
    mape = float(np.mean(np.abs(e) / y[L:]) * 100)
    naive_e = y[L:] - y[:-L]
    return HWResult(
        model="Multiplikatif" if mult else "Aditif", L=L, alpha=alpha, beta=beta, gamma=gamma,
        y=y, A=A, T=T, S=S, fitted=F, forecast=fc, A0=A0, T0=T0, S0=(y[:L] / A0 if mult else y[:L] - A0),
        mse=mse, rmse=float(np.sqrt(mse)), mae=float(np.mean(np.abs(e))), mape=mape,
        naive_mse=float(np.mean(naive_e ** 2)),
        naive_mape=float(np.mean(np.abs(naive_e) / y[L:]) * 100),
        n_eval=n_eval,
    )


def lewis_label(mape: float) -> str:
    """Kriteria MAPE (Lewis, 1982) sesuai materi."""
    if mape < 10:
        return "Sangat baik"
    if mape < 20:
        return "Baik"
    if mape < 50:
        return "Cukup"
    return "Buruk"
