"""Shapes for the roads: lofts along lanes, limbs, plates; ramps, piers and junction maths. No scene here."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np
from film import layout as L, kit
from lume import TRS, tube, lathe
R = {l.name: l for l, w in L.ROADS}; W = {l.name: w for l, w in L.ROADS}; HWY = L.HWY; G = L.GROUND
def near_s(lane, x=None, y=None, box=None):
    k = np.abs(lane.P[:, 0]-x) if x is not None else np.abs(lane.P[:, 1]-y)
    if box is not None: k = k+1e4*~((lane.P[:, 0] > box[0]) & (lane.P[:, 0] < box[1]) & (lane.P[:, 1] > box[2]) & (lane.P[:, 1] < box[3]))
    return lane.S[np.argmin(k)]
# ---------------------------------------------------------------- the two ramps. A smooth single lane, 8 m wide. they start inside the right shoulder of HWY and end inside the shoulder of the flyover
EPS = -.02
def _ramps():
    h = lambda s, o, z=EPS: HWY.at(s, o, z)
    f, r = R['far'], R['right']
    a = [h(650, 14.2), h(672, 14.8), h(694, 17.6), h(716, 22.6), h(738, 26.4, .35), (114, 391, -17.6), (124.5, 432, -13.4), (137, 478, -7.6), (152, 522, -1.6), (173, 562, 3.6)]
    s = near_s(f, x=214.); a += [f.at(s-14, 13.2, EPS-.4), f.at(s+8, 10.8, EPS), f.at(s+30, 7.6, EPS), f.at(s+54, 3.9, EPS), f.at(s+80, 3.3, EPS)]
    b = [h(240, 14.2), h(262, 14.8), h(284, 17.6), h(306, 22.6), h(328, 27, .5), (178, 118, -17.0), (161, 146, -13.2), (154, 178, -9.4)]
    s = near_s(r, y=222., box=(100, 200, 150, 300)); b += [r.at(s-12, -11.4, EPS-.3), r.at(s+8, -9.3, EPS), r.at(s+26, -6.6, EPS), r.at(s+46, -3.2, EPS), r.at(s+62, -2.8, EPS)]
    return L.Lane(a, 'ramp_a'), L.Lane(b, 'ramp_b')
RAMP_A, RAMP_B = RAMPS = _ramps()
# ---------------------------------------------------------------- where `cross` and `right` meet on one level
JS, JR = 596.275, 507.625; _pc, _fc, _, _ = R['cross'].frame(JS); _pr, _fr, _, _ = R['right'].frame(JR); JP = (_pc+_pr)/2
_g = np.linalg.solve(np.array([_fc[:2], _fr[:2]]), np.array([_fc[2], _fr[2]]))
def level(P):
    """bend surfaces into one common plane at the junction"""
    P = P.copy(); d = np.hypot(P[..., 0]-JP[0], P[..., 1]-JP[1]); near = np.abs(P[..., 2]-JP[2]) < 6; w = np.where(near, 1-L.sm(15, 30, d), 0); pl = JP[2]+(P[..., :2]-JP[:2]) @ _g; lane_z = P[..., 2]; return P, w, pl
def dist_to(lane, P): from scipy.spatial import cKDTree; return cKDTree(lane.P[:, :2]).query(np.asarray(P, float)[..., :2])
def side(lane, P):
    """signed offset (right +), s, dz (point minus road) of points"""
    d, i = dist_to(lane, P); p, f, r, u = lane.frame(lane.S[i]); q = np.asarray(P, float)-p; return (q*r).sum(-1), lane.S[i]+(q[..., :2]*f[..., :2]).sum(-1), q[..., 2]
# ---------------------------------------------------------------- lofts
def loft(lane, s, prof, vscale=1., closed=False, crease=40, uv=None, vsign=-1.):
    """prof (m,2) or (n,m,2) of (right, up), going clockwise = outside. returns P, I, N, UV (u metres along the profile, or uv(prof)->u; v = -s*vscale)"""
    s = np.asarray(s, float); n = len(s); p, f, r, u = lane.frame(s); pr = np.asarray(prof, float); pr = np.broadcast_to(pr, (n,)+pr.shape[-2:]); m = pr.shape[1]; Q = p[:, None]+r[:, None]*pr[..., :1]+u[:, None]*pr[..., 1:]
    if lane.name in ('cross', 'right'): _, w, pl = level(p[:, None]+r[:, None]*pr[..., :1]); base = p[:, None, 2]; Q[..., 2] = Q[..., 2]+w*(pl-base)
    e = np.roll(pr, -1, 1)-pr; e = e if closed else e[:, :-1]; k = e.shape[1]; l = np.linalg.norm(e, axis=2)+1e-9; nn = np.stack([-e[..., 1], e[..., 0]], -1)/l[..., None]
    c = math.cos(math.radians(crease)); prv = np.roll(nn, 1, 1); nxt = np.roll(nn, -1, 1); sp = (prv*nn).sum(-1) > c; sn = (nxt*nn).sum(-1) > c
    if not closed: sp[:, 0] = False; sn[:, -1] = False
    na = np.where(sp[..., None], prv+nn, nn); nb = np.where(sn[..., None], nxt+nn, nn); na /= np.linalg.norm(na, axis=-1, keepdims=True); nb /= np.linalg.norm(nb, axis=-1, keepdims=True); d = np.concatenate([np.zeros((n, 1)), np.cumsum(l, 1)], 1); P, N, UV, T = [], [], [], []
    for j in range(k):
        j1 = (j+1) % m; P.append(np.stack([Q[:, j], Q[:, j1]], 1).reshape(-1, 3)); N.append(np.stack([r*na[:, j, :1]+u*na[:, j, 1:], r*nb[:, j, :1]+u*nb[:, j, 1:]], 1).reshape(-1, 3)); U = d[:, j:j+2] if uv is None else np.stack([uv(pr[:, j, 0]), uv(pr[:, j1, 0])], 1); UV.append(np.stack([U.ravel(), np.repeat(vsign*s*vscale, 2)], 1)); i = np.arange(n-1)*2+j*2*n; T += [np.c_[i, i+1, i+3], np.c_[i, i+3, i+2]]
    return np.vstack(P), np.vstack(T), np.vstack(N), np.vstack(UV)
def cap(lane, s, prof, flip=False):
    """close the end of a loft with a fan"""
    p, f, r, u = lane.frame(s); q = np.asarray(prof, float); P = p+r*q[:, :1]+u*q[:, 1:]; k = len(P); T = np.array([[0, i, i+1] for i in range(1, k-1)]); return P, T if flip else T[:, ::-1]
def limb(path, A, B, xdir=(1, 0, 0), n=22, p=3.2, caps=True):
    """sculpted column: superellipse sections (half width A along xdir, half depth B) along a path; smooth"""
    P = np.asarray(path, float); m = len(P); A = np.broadcast_to(A, m); B = np.broadcast_to(B, m); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); X = np.asarray(xdir, float)-T*(T @ np.asarray(xdir, float))[:, None]; X /= np.linalg.norm(X, axis=1, keepdims=True); Y = np.cross(T, X); a = np.linspace(0, 2*np.pi, n, endpoint=False)+np.pi/n; c, s = np.cos(a), np.sin(a); e = 2/p; cx = np.sign(c)*np.abs(c)**e; sy = np.sign(s)*np.abs(s)**e
    Q = P[:, None]+X[:, None]*(A[:, None]*cx)[..., None]+Y[:, None]*(B[:, None]*sy)[..., None]; i = np.arange(m*n).reshape(m, n); a0, b0, c0, d0 = i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]; I = np.r_[np.stack([a0, b0, c0], -1).reshape(-1, 3), np.stack([a0, c0, d0], -1).reshape(-1, 3)]; Q = Q.reshape(-1, 3)
    from lume import smooth_normals; N = smooth_normals(Q, I); L0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; UV = np.stack([np.tile(np.arange(n)/n*(A.mean()+B.mean())*4, m), np.repeat(L0, n)], 1)
    if caps:
        for k, sg in ((0, -1), (m-1, 1)): q = Q[k*n:k*n+n]; b = len(Q); Q = np.vstack([Q, q]); N = np.vstack([N, np.tile(T[k]*sg, (n, 1))]); UV = np.vstack([UV, q[:, :2]]); f = np.array([[0, j, j+1] for j in range(1, n-1)]); I = np.vstack([I, (f if sg > 0 else f[:, ::-1])+b])
    return Q, I, N, UV
def bez(pts, n=12):
    p = np.asarray(pts, float); t = np.linspace(0, 1, n)[:, None]; k = len(p)-1; return sum(math.comb(k, i)*(1-t)**(k-i)*t**i*p[i] for i in range(k+1))
def plate(poly, th, ch=.02):
    """flat plate from a polygon in (x, z), thickness th along y, with chamfered edges. convex or star shaped about its mean"""
    q = np.asarray(poly, float); ar = .5*np.sum(q[:, 0]*np.roll(q[:, 1], -1)-np.roll(q[:, 0], -1)*q[:, 1]); q = q if ar > 0 else q[::-1]; n = len(q); e = np.roll(q, -1, 0)-q; e /= np.linalg.norm(e, axis=1, keepdims=True)+1e-9; nn = np.stack([e[:, 1], -e[:, 0]], 1); b = nn+np.roll(nn, 1, 0); b /= np.linalg.norm(b, axis=1, keepdims=True)+1e-9; c = q-b*ch; h = th/2; v = lambda a, y: np.c_[a[:, 0], np.full(n, y), a[:, 1]]; P = np.vstack([v(c, -h), v(q, -h+ch), v(q, h-ch), v(c, h), [[*c.mean(0), -h], [*c.mean(0), h]]]).reshape(-1, 3); T = []
    for k in range(3):
        for i in range(n): j = (i+1) % n; a0, b0, c0, d0 = k*n+i, k*n+j, (k+1)*n+j, (k+1)*n+i; T += [[a0, c0, b0], [a0, d0, c0]]
    for i in range(n): j = (i+1) % n; T += [[4*n, i, j], [4*n+1, 3*n+j, 3*n+i]]
    return P, np.array(T)
def rbox(c, h, b=.03, seg=1): P, I, N = kit.bbox_n(h, b, seg); return P+np.asarray(c, float), I, N
def smooth(m):
    from lume import smooth_normals; return m[0], m[1], smooth_normals(m[0], m[1])
