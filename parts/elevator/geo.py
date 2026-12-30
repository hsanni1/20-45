from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np, math
from lume import lathe, tube, smooth_normals, TRS, axis_rot, icosphere, grid, fbm, save_asset
from film.kit import bbox, bbox_n, Bag
A = np.array
def sup(n, a, b, e=4.):
    """superellipse ring with half sizes a, b, exponent e (2 = ellipse, 8 = nearly a box)"""
    t = np.linspace(0, 2*np.pi, n+1); c, s = np.cos(t), np.sin(t); return np.stack([a*np.sign(c)*np.abs(c)**(2/e), b*np.sign(s)*np.abs(s)**(2/e)], 1)
def skin(R, cap=True):
    """rings (k, n+1, 3), each closed -> smooth mesh"""
    R = np.asarray(R, float); k, m = R.shape[:2]; P = R.reshape(-1, 3); i = np.arange(k*m).reshape(k, m); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel(); I = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    N = smooth_normals(P, I).reshape(k, m, 3); s = N[:, 0]+N[:, -1]; s = s/np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9); N[:, 0] = N[:, -1] = s; N = N.reshape(-1, 3)
    if cap:
        for e, f in ((0, 1), (k-1, -1)):
            n = np.cross(R[e, m//4]-R[e, 0], R[e, m//2]-R[e, 0])*-f; n = n/max(np.linalg.norm(n), 1e-9); o = len(P); P = np.vstack([P, R[e], R[e].mean(0)[None]]); N = np.vstack([N, np.tile(n, (m+1, 1))]); j = np.arange(m-1)+o; q = np.full(m-1, o+m); I = np.vstack([I, np.c_[q, j+1, j] if f > 0 else np.c_[q, j, j+1]])
    return P, I, N
def loft_y(Y, W, H, X=0., Z=0., e=3., n=32):
    """body along y: half width W(y), half height H(y)"""
    Y, W, H, X, Z, e = np.broadcast_arrays(*[np.asarray(q, float) for q in (Y, W, H, X, Z, e)]); R = []
    for y, w, h, x, z, q in zip(Y, W, H, X, Z, e): c = sup(n, w, h, q); R.append(np.stack([x+c[:, 0], np.full(n+1, y), z+c[:, 1]], 1)[::-1])
    return skin(R)
def loft_z(Z, W, D, X=0., Y=0., e=3., n=32):
    Z, W, D, X, Y, e = np.broadcast_arrays(*[np.asarray(q, float) for q in (Z, W, D, X, Y, e)]); R = []
    for z, w, h, x, y, q in zip(Z, W, D, X, Y, e): c = sup(n, w, h, q); R.append(np.stack([x+c[:, 0], y+c[:, 1], np.full(n+1, z)], 1))
    return skin(R)
def lat(prof, n=64):
    P, I, UV = lathe(prof, n); prof = np.asarray(prof, float); d = np.diff(prof, axis=0); q = np.stack([d[:, 1], -d[:, 0]], 1); q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    # flat across the profile, smooth round it
    a = np.linspace(0, 2*np.pi, n+1); V = []; N = []; T = []; k = 0
    for i in range(len(prof)-1):
        for p in (prof[i], prof[i+1]): V.append(np.c_[np.cos(a)*p[0], np.sin(a)*p[0], np.full(n+1, p[1])]); N.append(np.c_[np.cos(a)*q[i, 0], np.sin(a)*q[i, 0], np.full(n+1, q[i, 1])])
        j = np.arange(n)+k; T += [np.c_[j, j+1, j+n+2], np.c_[j, j+n+2, j+n+1]]; k += 2*(n+1)
    return np.vstack(V), np.vstack(T), np.vstack(N)
def lats(prof, n=64): P, I, _ = lathe(prof, n); return P, I, smooth_normals(P, I)
def panes(fn, nu, nv, seed=0, lit=.07, gap=.10, dark=(.13, .20, .26)):
    """windows: fn(u, v) -> (...,3) point for u, v in 0..1; every pane its own quad and its own colour. -> mesh, colours"""
    r = np.random.default_rng(seed); u, v = np.meshgrid(np.arange(nu), np.arange(nv), indexing='ij'); u, v = u.ravel(), v.ravel(); g = gap/2; C4 = [fn((u+a)/nu, (v+b)/nv) for a, b in ((g, g*1.6), (1-g, g*1.6), (1-g, 1-g*1.6), (g, 1-g*1.6))]; P = np.stack(C4, 1).reshape(-1, 3); k = np.arange(nu*nv)*4; I = np.r_[np.c_[k, k+1, k+2], np.c_[k, k+2, k+3]]
    c = A(dark)[None]*r.uniform(.6, 1.5, (nu*nv, 1)); w = r.random(nu*nv) < lit; c[w] = A([1., .86, .62])*r.uniform(.6, 1., (w.sum(), 1)); n = np.cross(P[1::4]-P[0::4], P[2::4]-P[0::4]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); return (P, I, np.repeat(n, 4, 0)), np.repeat(c, 4, 0)
def cyl(r0, r1, z0, z1): return lambda u, v: np.stack([np.cos(u*2*np.pi)*(r0+(r1-r0)*v), np.sin(u*2*np.pi)*(r0+(r1-r0)*v), z0+(z1-z0)*v], -1)
def rod(a, b, r, n=8): P, I, _ = tube(np.array([a, b], float), r, n); return P, I, smooth_normals(P, I)
def box(h, bev=.15):
    if bev: return bbox_n(h, bev, 1)
    P, I = bbox(h, 0); n = np.cross(P[1::4]-P[0::4], P[3::4]-P[0::4]); n = n/np.linalg.norm(n, axis=1, keepdims=True); c = P.reshape(-1, 4, 3).mean(1); n *= np.sign(np.sum(n*c, 1))[:, None]; return P, I, np.repeat(n, 4, 0)
SEG = {'0': 'abcdef', '1': 'bc', '2': 'abged', '3': 'abgcd', '4': 'fgbc', '5': 'afgcd', '6': 'afgedc', '7': 'abc', '8': 'abcdefg', '9': 'abfgcd', 'A': 'abcefg', 'E': 'afged', 'H': 'fbceg', 'L': 'fed', 'P': 'abfge', 'F': 'afge', 'U': 'fbcde', 'C': 'afed', '-': 'g', 'O': 'abcdef', 'S': 'afgcd', 'I': 'bc'}
def text(s, h=1., th=.05):
    """plain capitals from strokes in the x-z plane, facing -y, origin lower left. -> mesh"""
    w, k = h*.52, h*.075; P, I = [], []; x = 0; o = 0; Q = dict(a=(w/2, h, w/2, k), g=(w/2, h/2, w/2, k), d=(w/2, 0, w/2, k), f=(0, h*.75, k, h*.25), e=(0, h*.25, k, h*.25), b=(w, h*.75, k, h*.25), c=(w, h*.25, k, h*.25))
    for ch in s:
        for g in SEG.get(ch, ''): cx, cz, a, b = Q[g]; p, i = bbox((a+k*(a > k)*.9, th, b+k*(b > k)*.9), 0); P.append(p+A([x+cx, 0, cz])); I.append(np.asarray(i)+o); o += len(p)
        x += w+h*.30
    return np.vstack(P), np.vstack(I)
