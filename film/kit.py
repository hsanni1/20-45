"""Small modelling helpers shared by the builders of the city. Meshes are (P, I) or (P, I, N, UV). See lume.py for tube, lathe, grid, join, TRS, scatter_mats."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[1])
import numpy as np, math, sys
sys.path.insert(0, ROOT+'/lume')
from lume import smooth_normals, xform
def bbox(h, bevel=.05, seg=2):
    """box with half sizes h=(x,y,z), centred on 0, with rounded edges of radius bevel (0 = sharp). returns P, I with split corners: leave N out for sharp boxes, use bbox_n for smooth rounded ones"""
    h = np.asarray(h, float)
    if bevel <= 0:
        P = []; T = []
        for a in range(3):
            for s in (-1, 1):
                b, c = (a+1) % 3, (a+2) % 3; q = np.zeros((4, 3)); q[:, a] = s*h[a]; q[:, b] = np.array([-1, 1, 1, -1])*h[b]; q[:, c] = np.array([-1, -1, 1, 1])*h[c]; k = len(P)*4; P.append(q); T += [[k, k+1, k+2], [k, k+2, k+3]] if s > 0 else [[k, k+2, k+1], [k, k+3, k+2]]
        return np.vstack(P), np.array(T)
    P, I, N = bbox_n(h, bevel, seg); return P, I
def bbox_n(h, bevel=.05, seg=2):
    """rounded box with normals: P, I, N"""
    h = np.asarray(h, float); b = min(bevel, h.min()*.999); P, N, T = [], [], []; u = np.r_[-np.ones(1), np.linspace(-1, 1, 2)[1:]]; k = 0
    g = np.r_[[(-1, x) for x in np.linspace(-1, 0, seg+1)], [(1, x) for x in np.linspace(0, 1, seg+1)]]      # (side, angle fraction)
    for a in range(3):
        p, q = (a+1) % 3, (a+2) % 3
        for s in (-1, 1):
            G1, G2 = np.meshgrid(np.arange(len(g)), np.arange(len(g)), indexing='ij'); n = np.zeros((len(g), len(g), 3)); n[..., a] = s; n[..., p] = np.tan(g[G1, 1]*math.pi/4); n[..., q] = np.tan(g[G2, 1]*math.pi/4); n /= np.linalg.norm(n, axis=-1, keepdims=True); c = np.zeros_like(n); c[..., a] = s*(h[a]-b); c[..., p] = g[G1, 0]*(h[p]-b); c[..., q] = g[G2, 0]*(h[q]-b); P.append((c+n*b).reshape(-1, 3)); N.append(n.reshape(-1, 3)); m = len(g); i = np.arange(m*m).reshape(m, m)+k; k += m*m; A, B, C, D = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); T.append(np.r_[np.c_[A, B, C], np.c_[A, C, D]] if s > 0 else np.r_[np.c_[A, C, B], np.c_[A, D, C]])
    return np.vstack(P), np.vstack(T), np.vstack(N)
def ribbon(lane, prof, ds=4., s0=0., s1=None, off=0., up=0., closed=True, bank=0.):
    """sweep a profile [(right, up), ...] in metres along a layout.Lane from s0 to s1, a ring every ds metres. flat shaded across the profile, smooth along the lane. returns P, I, N, UV (u = metres across, v = metres along)"""
    s1 = lane.len if s1 is None else s1; s = np.linspace(s0, s1, max(int((s1-s0)/ds), 1)+1); p, f, r, u = lane.frame(s, bank); pr = np.asarray(prof, float)+[off, up]; m = len(pr); E = [(i, (i+1) % m) for i in range(m if closed else m-1)]; P, N, UV, T = [], [], [], []; k = 0; n = len(s); d = 0.
    for a, b in E:
        q = np.stack([pr[a], pr[b]]); e = q[1]-q[0]; l = np.hypot(*e)+1e-9; nn = np.array([-e[1], e[0]])/l
        P.append((p[:, None]+r[:, None]*q[None, :, 0, None]+u[:, None]*q[None, :, 1, None]).reshape(-1, 3)); N.append(np.repeat(r*nn[0]+u*nn[1], 2, 0)); UV.append(np.stack([np.tile([d, d+l], n), np.repeat(s, 2)], 1)); d += l; i = np.arange(n-1)*2+k; T += [np.c_[i, i+1, i+3], np.c_[i, i+3, i+2]]; k += 2*n
    return np.vstack(P).astype(np.float32), np.vstack(T).astype(np.uint32), np.vstack(N).astype(np.float32), np.vstack(UV).astype(np.float32)
class Bag:
    """collects many small meshes by material and bakes them into few big ones: b.add('glass', (P, I[, N])[, M]); b.parts({'glass': mat id}) -> list for S.proto. b.save(path, 'name') -> .npz for S.load"""
    def __init__(self): self.d = {}
    def add(self, mat, mesh, M=None, C=None, UV=None):
        P, I = np.asarray(mesh[0], float), np.asarray(mesh[1]); N = mesh[2] if len(mesh) > 2 and mesh[2] is not None and np.shape(mesh[2]) == np.shape(P) else smooth_flat(P, I)
        if N is None: P = P[I].reshape(-1, 3); I = np.arange(len(P)).reshape(-1, 3); n = np.cross(P[I[:, 1]]-P[I[:, 0]], P[I[:, 2]]-P[I[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20); N = np.repeat(n, 3, 0); C = None if C is None or np.ndim(C) == 1 else np.asarray(C)[np.asarray(mesh[1])].reshape(-1, 3); UV = None if UV is None else np.asarray(UV)[np.asarray(mesh[1])].reshape(-1, 2)
        if M is not None: M = np.asarray(M, float); P = P @ M[:3, :3].T+M[:3, 3]; N = N @ np.linalg.inv(M[:3, :3]); N = N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
        self.d.setdefault(mat, []).append((P.astype(np.float32), I.astype(np.uint32), np.asarray(N, np.float32), np.broadcast_to(np.ones(3) if C is None else np.asarray(C, float), P.shape).astype(np.float32), np.zeros((len(P), 2), np.float32) if UV is None else np.asarray(UV, np.float32)))
    def merged(self, vcol=True):
        out = []
        for m, L in self.d.items(): k = np.r_[0, np.cumsum([len(x[0]) for x in L])]; out.append(dict(P=np.concatenate([x[0] for x in L]), I=np.concatenate([x[1]+k[i] for i, x in enumerate(L)]).astype(np.uint32), N=np.concatenate([x[2] for x in L]), C=np.concatenate([x[3] for x in L]), UV=np.concatenate([x[4] for x in L]), mat=m))
        return out
    def parts(self, mats): return [{**q, 'mat': mats[q['mat']]} for q in self.merged()]
    def save(self, path, name='all'): from lume import save_asset; save_asset(path, {name: self.merged()})
def smooth_flat(P, I): return None
