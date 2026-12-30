"""lofts and small shapes for the train and the drones"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, numpy as np, math
sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
from lume import smooth_normals, tube, lathe, icosphere, TRS
from film.kit import bbox, bbox_n, Bag, ribbon
HERE = os.path.dirname(os.path.abspath(__file__)); _T = None
def word(w, h=1.):
    """(P, I) of a word or number, h metres high, in the xy plane"""
    global _T
    if _T is None: _T = dict(np.load(HERE+'/text.npz'))
    if w+'_P' in _T: return _T[w+'_P']*h, _T[w+'_I']
    P, I, x, k = [], [], 0, 0
    for c in w:
        if c == ' ': x += .4; continue
        q = _T[c+'_P'].copy(); q[:, 0] += x-q[:, 0].min(); x = q[:, 0].max()+.10; P.append(q); I.append(_T[c+'_I']+k); k += len(q)
    P = np.vstack(P); P[:, 0] -= x/2; return P*h, np.vstack(I)
def frame_M(p, x, y, z): M = np.eye(4); M[:3, 0] = x; M[:3, 1] = y; M[:3, 2] = z; M[:3, 3] = p; return M
def sheet(bag, X, lab, close_u=False, C=None, flip=False):
    """X (nv, nu, 3) grid of points; lab (nv-1, nu-1[+1]) material names or '' for a hole. smooth normals over the whole sheet, then split by material"""
    nv, nu = X.shape[:2]; i = np.arange(nv*nu).reshape(nv, nu); j = np.c_[i, i[:, :1]] if close_u else i; a, b, c, d = j[:-1, :-1], j[:-1, 1:], j[1:, 1:], j[1:, :-1]; T = np.stack([np.stack([a, b, c], -1), np.stack([a, c, d], -1)], 2)
    if flip: T = T[..., ::-1]
    P = X.reshape(-1, 3); N = smooth_normals(P, T.reshape(-1, 3)); lab = np.asarray(lab, object)
    for m in sorted(set(lab.ravel())):
        if not m: continue
        t = T[lab == m].reshape(-1, 3); q = P[t]; ar = np.linalg.norm(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]), axis=1); t = t[ar > 1e-9]
        if not len(t): continue
        u, inv = np.unique(t, return_inverse=True); bag.add(m, (P[u], inv.reshape(-1, 3), N[u]), C=C)
def loft(rings):
    """closed rings (n, m, 3) -> P, I, N smooth, capped ends"""
    R = np.asarray(rings, float); n, m = R.shape[:2]; P = R.reshape(-1, 3); i = np.arange(n*m).reshape(n, m); j = np.c_[i, i[:, :1]]; a, b, c, d = j[:-1, :-1], j[:-1, 1:], j[1:, 1:], j[1:, :-1]; T = np.r_[np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]; N = smooth_normals(P, T); k = len(P)
    for e, s in ((0, -1), (n-1, 1)): c0 = R[e].mean(0); q = np.r_[np.arange(m), 0]; nn = np.cross(R[e][1]-R[e][0], R[e][m//4]-c0); nn = nn/max(np.linalg.norm(nn), 1e-9); P = np.vstack([P, R[e], c0]); t = np.stack([np.full(m, k+m), k+q[:-1], k+q[1:]], 1); t = t if s > 0 else t[:, ::-1]; g = np.cross(P[t[0, 1]]-P[t[0, 0]], P[t[0, 2]]-P[t[0, 0]]); g /= max(np.linalg.norm(g), 1e-9); N = np.vstack([N, np.repeat(g[None], m+1, 0)]); T = np.r_[T, t]; k = len(P)
    return P, T, N
def ell(a, b, m=20, e=2.4, z=0.):
    """superellipse ring"""
    t = np.linspace(0, 2*np.pi, m, endpoint=False); c, s = np.cos(t), np.sin(t); return np.stack([a*np.sign(c)*abs(c)**(2/e), b*np.sign(s)*abs(s)**(2/e), np.full(m, float(z))], 1)
