"""the healthy geranium of the last scene: parts/desk/green_world.npz without jar, creepers, meadow, fallen petals, moss -> parts/desk/green_clean.npz"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import numpy as np, sys; sys.path.insert(0, ROOT)
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
from film import layout as L
D = ROOT+'/parts/desk/'; z = np.load(D+'green_world.npz'); PT = np.array(L.PLANT['pos'][:2]); o = {}
for m in ('stem', 'leaf', 'petal', 'pot', 'soil'):
    P, I, U, C, w, ph, fl = [z['%s|%d' % (m, i)] for i in range(7)]; I = I.astype(np.int64)
    if m == 'pot': g = np.clip((C[:, 1]/np.maximum(C[:, 0], .01)-.62)/.12, 0, 1)[:, None]*(C[:, 2:]/np.maximum(C[:, :1], .01) < .62); l = C.mean(1, keepdims=True)/.44; C = np.clip(C*(1-g)+np.array([.66, .385, .255])*l.clip(.8, 1.15)*g, 0, 1); keep = np.ones(len(I), bool)
    elif m == 'soil': keep = np.ones(len(I), bool)
    else:
        n = len(P); k, lab = connected_components(coo_matrix((np.ones(len(I)*2), (np.r_[I[:, 0], I[:, 1]], np.r_[I[:, 1], I[:, 2]])), (n, n)), directed=False); mn = np.full((k, 3), 9.); mx = np.full((k, 3), -9.); [np.minimum.at(mn[:, a], lab, P[:, a]) or np.maximum.at(mx[:, a], lab, P[:, a]) for a in range(3)]; c = (mn+mx)/2; ok = (np.hypot(c[:, 0]-PT[0], c[:, 1]-PT[1]) < .24) & (mn[:, 2] > .062) & (mx[:, 1] < .5); keep = ok[lab[I[:, 0]]]
    I = I[keep]; u, i = np.unique(I, return_inverse=True); I = i.reshape(-1, 3).astype(np.uint32)
    for j, a in enumerate((P[u], I, U[u], C[u].astype(np.float32), w[u], ph[u], fl[u])): o['%s|%d' % (m, j)] = a
    print(m, len(z[m+'|1']), '->', len(I), P[u].min(0).round(3), P[u].max(0).round(3))
np.savez(D+'green_clean.npz', **o)
