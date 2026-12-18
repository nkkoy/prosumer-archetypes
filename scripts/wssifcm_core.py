"""Weighted semi-supervised intuitionistic fuzzy c-means (wssIFCM) and related utilities."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

EPS = 1e-10 # to avoid zero division or logarithm


def simple_fcm(X, c, m=2.0, max_iter=300, tol=1e-6, seed=42):
    rng = np.random.RandomState(seed)
    N, d = X.shape
    idx = rng.choice(N, c, replace=False)
    V = X[idx].copy() + rng.randn(c, d) * 0.01
    exp = 1.0 / (m - 1.0)
    for _ in range(max_iter):
        D_sq = ((X[:, None, :] - V[None, :, :]) ** 2).sum(axis=2)
        Dp = D_sq + EPS
        ratio = Dp[:, :, None] / Dp[:, None, :]
        U = 1.0 / ((ratio ** exp).sum(axis=2) + EPS)
        U /= U.sum(axis=1, keepdims=True) + EPS
        Um = U ** m
        V_new = (Um.T @ X) / (Um.sum(axis=0)[:, None] + EPS)
        if np.linalg.norm(V_new - V) < tol:
            V = V_new
            break
        V = V_new
    return V, U


def partition_coefficient(U):
    return float(np.sum(U ** 2) / U.shape[0])


def partition_entropy(U, eps=EPS):
    return float(-np.sum(U * np.log(U + eps)) / U.shape[0])


def modified_partition_coefficient(U):
    c = U.shape[1]
    return float(1.0 - c / (c - 1.0) * (1.0 - partition_coefficient(U)))


def scaled_partition_entropy(U, eps=EPS):
    return float(partition_entropy(U, eps) / np.log(U.shape[1]))


def xie_beni_index(X, U, V, W_mat, m=2.0):
    w = np.diag(W_mat)
    N, c_v = U.shape
    numer = sum(np.sum((U[:, j] ** m) * np.sum(w * (X - V[j]) ** 2, axis=1))
                for j in range(c_v))
    min_d = min(np.sum(w * (V[j] - V[k]) ** 2)
                for j in range(c_v) for k in range(j + 1, c_v))
    return float(numer / (N * min_d + EPS))


def wss_ifcm(X, prototypes, pi_matrix, s_weights, W_mat,
             archetype_names=None, c=4, m=2.0, alpha=1.0,
             max_iter=500, tol=1e-6, seed=42, verbose=False,
             exact_ao=True):
    """Returns the centroids V, the plain FCM memberships U, the hesitation-softened
    memberships U_star and the objective after each iteration. exact_ao=False uses
    the fixed-exponent centroid step instead of the exact one."""
    N, d = X.shape
    P = np.asarray(prototypes, float).copy()
    w_diag = np.diag(W_mat)
    s_weights = np.asarray(s_weights, float)
    if archetype_names is None:
        archetype_names = [f"C{j}" for j in range(c)]

    rng = np.random.RandomState(seed)
    V = np.clip(P.copy() + rng.randn(c, d) * 0.05, 0, 1)
    pi_mean = np.asarray(pi_matrix, float).mean(axis=1)
    soften = (1.0 / (1.0 + pi_mean))[:, None]
    m_i = 1.0 + (m - 1.0) * (1.0 + pi_mean)
    cent_exp = m_i[:, None] if exact_ao else m
    exp = 1.0 / (m - 1.0)
    obj_history = []

    for it in range(max_iter):
        diff = X[:, None, :] - V[None, :, :]
        D_sq = (w_diag[None, None, :] * diff ** 2).sum(axis=2)
        Dp = D_sq + EPS
        ratio = Dp[:, :, None] / Dp[:, None, :]
        U = 1.0 / ((ratio ** exp).sum(axis=2) + EPS)
        U /= U.sum(axis=1, keepdims=True) + EPS
        U_star = np.clip(U, EPS, 1.0) ** soften
        U_star /= U_star.sum(axis=1, keepdims=True) + EPS
        WJ = s_weights[:, None] * (U_star ** cent_exp)
        V_new = np.clip((WJ.T @ X + alpha * P) /
                        (WJ.sum(axis=0)[:, None] + alpha + EPS), 0, 1)
        D_new = (w_diag[None, None, :] * (X[:, None, :] - V_new[None, :, :]) ** 2).sum(axis=2)
        obj = float((WJ * D_new).sum() +
                    alpha * (w_diag[None, :] * (V_new - P) ** 2).sum())
        obj_history.append(obj)
        shift = np.linalg.norm(V_new - V)
        V = V_new
        if verbose and (it < 3 or it % 50 == 0):
            dom = np.bincount(U_star.argmax(1), minlength=c)
            print(f"    iter {it+1:3d}: obj={obj:.4f} shift={shift:.2e} "
                  f"{dict(zip(archetype_names, dom))}")
        if shift < tol and it > 10:
            break
    return V, U, U_star, obj_history


def wssifcm_objective(X, V, U_star, prototypes, pi_matrix, s_weights, W_mat,
                      m=2.0, alpha=1.0):
    w_diag = np.diag(W_mat)
    m_i = 1.0 + (m - 1.0) * (1.0 + np.asarray(pi_matrix, float).mean(axis=1))
    D_sq = (w_diag[None, None, :] * (X[:, None, :] - V[None, :, :]) ** 2).sum(axis=2)
    fit = (np.asarray(s_weights, float)[:, None] * U_star ** m_i[:, None] * D_sq).sum()
    return float(fit + alpha * (w_diag[None, :] * (V - prototypes) ** 2).sum())


def wss_ifcm_multistart(X, prototypes, pi_matrix, s_weights, W_mat,
                        n_starts=20, seed=42, **kwargs):
    seeds = [seed] + [s for s in range(n_starts + 1) if s != seed][:n_starts - 1]
    m, alpha = kwargs.get('m', 2.0), kwargs.get('alpha', 1.0)
    best, finals = None, []
    for s in seeds:
        out = wss_ifcm(X, prototypes, pi_matrix, s_weights, W_mat, seed=s, **kwargs)
        J = wssifcm_objective(X, out[0], out[2], np.asarray(prototypes, float),
                              pi_matrix, s_weights, W_mat, m=m, alpha=alpha)
        finals.append(J)
        if best is None or J < best[0] - 1e-9:
            best = (J, out)
    return best[1] + (finals,)


def ahp_weights(saaty_matrix):
    A = np.asarray(saaty_matrix, float)
    n = A.shape[0]
    g = np.prod(A, axis=1) ** (1 / n)
    w = g / g.sum()
    lam = float(np.max(np.real(np.linalg.eigvals(A))))
    CI = (lam - n) / (n - 1)
    RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32,
          8: 1.41, 9: 1.45}.get(n, 1.32)
    CR = CI / RI if RI > 0 else 0.0
    return w, float(CR)


def topsis(X, weights, fpis, fnis):
    w = np.asarray(weights, float)
    d_plus = np.sqrt((w * (X - fpis) ** 2).sum(axis=1))
    d_minus = np.sqrt((w * (X - fnis) ** 2).sum(axis=1))
    cc = d_minus / (d_plus + d_minus + EPS)
    return cc, d_plus, d_minus


def kmeans_ari_baseline(X, prototypes, weights, hard_labels, archetype_names, seed=0):
    w = np.asarray(weights, float)
    Xw = X * np.sqrt(w)
    Pw = np.asarray(prototypes, float) * np.sqrt(w)
    c = len(archetype_names)
    km = KMeans(n_clusters=c, random_state=seed, n_init=10).fit(Xw)
    cost = cdist(km.cluster_centers_, Pw, metric='euclidean')
    r, col = linear_sum_assignment(cost)
    mp = {r[i]: archetype_names[col[i]] for i in range(c)}
    km_arch = np.array([mp[l] for l in km.labels_])
    ari = adjusted_rand_score(km_arch, hard_labels)
    sil_km = (silhouette_score(Xw, km.labels_)
              if len(np.unique(km.labels_)) >= 2 else float('nan'))
    fcm_int = pd.Series(hard_labels).astype('category').cat.codes.values
    sil_fcm = (silhouette_score(Xw, fcm_int)
               if len(np.unique(fcm_int)) >= 2 else float('nan'))
    return float(ari), float(sil_km), float(sil_fcm), km_arch
