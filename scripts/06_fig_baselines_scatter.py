"""Plot the households under each clustering method (Fig. 7 of the manuscript)."""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIG, FEATURES, ARCH, SAATY, PROTO, ALPHA, M, read_ifs, rel
from wssifcm_core import wss_ifcm, simple_fcm, ahp_weights

FIG.mkdir(exist_ok=True)
P = PROTO
B = 100

ifs = read_ifs()
X, PIM = ifs['mu'][FEATURES].values, ifs['pi'][FEATURES].values
N = len(X)
w = ahp_weights(SAATY)[0]; W = np.diag(w); Weq = np.diag(np.ones(7)/7)
Xw = X*np.sqrt(w)
P_rand = np.random.RandomState(0).uniform(0,1,(4,7))

def ifcm_chaira(Xs, c=4, m=2.0, lam=1.0, max_iter=300, tol=1e-5, seed=0):
    rng = np.random.RandomState(seed); U = rng.dirichlet(np.ones(c), size=len(Xs))
    for _ in range(max_iter):
        nu = (1-U)/(1+lam*U); p = np.clip(1-U-nu,0,None); um = (U+p)**m
        V = (um.T@Xs)/(um.sum(0)[:,None]+1e-12)
        D = np.linalg.norm(Xs[:,None,:]-V[None,:,:],axis=2)+1e-12
        Un = 1.0/np.sum((D[:,:,None]/D[:,None,:])**(2/(m-1)),axis=2)
        if np.linalg.norm(Un-U) < tol: U = Un; break
        U = Un
    nu = (1-U)/(1+lam*U); p = np.clip(1-U-nu,0,None); Us = U+p
    return (Us/Us.sum(1,keepdims=True)).argmax(1)

def heuristic(Xs):
    ssr, cls = Xs[:,1], Xs[:,6]
    return (2*(ssr>np.median(ssr))+(cls>np.median(cls))).astype(int)

def labels_of(name, Xs, Xws, pims):
    sw = np.ones(len(Xs))
    if name=='wssIFCM (reference)':
        return wss_ifcm(Xs,P,pims,sw,W,archetype_names=ARCH,c=4,m=M,alpha=ALPHA,exact_ao=True)[2].argmax(1)
    if name=='wssIFCM (equal wt)':
        return wss_ifcm(Xs,P,pims,sw,Weq,archetype_names=ARCH,c=4,m=M,alpha=ALPHA,exact_ao=True)[2].argmax(1)
    if name=='Unsup. IFCM (ours)':
        return wss_ifcm(Xs,P_rand,pims,sw,W,archetype_names=ARCH,c=4,m=M,alpha=0.0,exact_ao=True)[2].argmax(1)
    if name=='IFCM, internal $\\pi$':      return ifcm_chaira(Xws, c=4)
    if name=='FCM (weighted)':             return simple_fcm(Xws,4)[1].argmax(1)
    if name=='GMM':                        return GaussianMixture(4,random_state=0,reg_covar=1e-4).fit(Xws).predict(Xws)
    if name=='K-means':                    return KMeans(4,n_init=10,random_state=0).fit_predict(Xws)
    if name=='Ward':                       return AgglomerativeClustering(4,linkage='ward').fit_predict(Xws)
    if name=='Binary 2x2 heuristic':       return heuristic(Xs)

METHODS = ['wssIFCM (reference)','IFCM, internal $\\pi$','Unsup. IFCM (ours)',
           'FCM (weighted)','wssIFCM (equal wt)','GMM','K-means','Ward',
           'Binary 2x2 heuristic']
lab = {m_: labels_of(m_, X, Xw, PIM) for m_ in METHODS}
ref = lab['wssIFCM (reference)']

rng = np.random.RandomState(42); stab = {m_: [] for m_ in METHODS}
for _ in range(B):
    idx = np.sort(rng.choice(N, int(0.8*N), replace=False))
    for m_ in METHODS:
        try: stab[m_].append(adjusted_rand_score(lab[m_][idx], labels_of(m_, X[idx], Xw[idx], PIM[idx])))
        except Exception: pass
stab = {m_: float(np.mean(v)) if v else np.nan for m_, v in stab.items()}

pcs = PCA(n_components=2, random_state=0).fit_transform(Xw)
COL = ['#4878CF','#EE854A','#6ACC64','#D65F5F']

def align(target, reference, k=4):
    M_ = np.array([[np.sum((target == a) & (reference == b)) for b in range(k)]
                   for a in range(k)])
    r, c = linear_sum_assignment(-M_)
    mp = {int(r[i]): int(c[i]) for i in range(len(r))}
    return np.array([mp.get(int(l), int(l)) for l in target])

DISPLAY = {'Unsup. IFCM (ours)': 'IFCM, unsupervised (ours)',
           'FCM (weighted)': 'FCM, weighted (no $\\pi$)',
           'wssIFCM (equal wt)': 'wssIFCM, equal weights',
           'GMM': 'Gaussian mixture', 'Ward': 'Ward hierarchical',
           'Binary 2x2 heuristic': 'Binary $2\\times2$ heuristic'}

fig, axes = plt.subplots(3, 3, figsize=(7.1, 6.6), constrained_layout=True)
for ax, m_ in zip(axes.ravel(), METHODS):
    L = align(lab[m_], ref)
    for k in range(4):
        s = L == k
        ax.scatter(pcs[s,0], pcs[s,1], s=6, color=COL[k], linewidths=0, alpha=0.85)
    if m_ == 'wssIFCM (reference)':
        ttl = f"$\\bf{{wssIFCM}}$ (reference)\nstability = {stab[m_]:.2f}"
    else:
        ttl = (f"{DISPLAY.get(m_, m_)}\nARI = {adjusted_rand_score(ref, lab[m_]):.2f}   "
               f"stability = {stab[m_]:.2f}")
    ax.set_title(ttl, fontsize=7.6)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_linewidth(0.5); sp.set_color('#999999')
fig.savefig(FIG / 'fig_baselines_scatter.pdf')
print("ARIs vs wssIFCM:")
for m_ in METHODS:
    print(f"  {m_:24s} ARI={adjusted_rand_score(ref, lab[m_]):.3f}  stab={stab[m_]:.3f}")
print("wrote", rel(FIG / 'fig_baselines_scatter.pdf'))
