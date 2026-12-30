"""Signed distance modelling: soft product shapes with real seams. fields are functions of a (n,3) float32 array."""
import numpy as np, math
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import zoom
def smax(a, b, k=.0015): h = np.maximum(k-np.abs(a-b), 0)/k; return np.maximum(a, b)+h*h*k*.25
def smin(a, b, k=.0015): return -smax(-a, -b, k)
def ln(v): return np.sqrt((v*v).sum(-1))
def sph(p, c, r): return ln(p-np.asarray(c, np.float32))-r
def box(p, c, h, r=.002): q = np.abs(p-np.asarray(c, np.float32))-(np.asarray(h, np.float32)-r); return ln(np.maximum(q, 0))+np.minimum(q.max(-1), 0)-r
def rect2(u, v, hu, hv, r): a = np.abs(u)-(hu-r); b = np.abs(v)-(hv-r); return np.hypot(np.maximum(a, 0), np.maximum(b, 0))+np.minimum(np.maximum(a, b), 0)-r
def cap(p, a, b, ra, rb=None):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32); d = b-a; t = np.clip(((p-a) @ d)/(d @ d), 0, 1); return ln(p-a-t[:, None]*d)-(ra+((ra if rb is None else rb)-ra)*t)
def cyl(p, c, ax, r, h, k=.0015):
    """cylinder round axis ax (0,1,2), radius r, half height h, rounded rim"""
    q = p-np.asarray(c, np.float32); o = [i for i in range(3) if i != ax]; a = np.hypot(q[:, o[0]], q[:, o[1]])-(r-k); b = np.abs(q[:, ax])-(h-k); return np.hypot(np.maximum(a, 0), np.maximum(b, 0))+np.minimum(np.maximum(a, b), 0)-k
def unit(f):
    """turn any smooth implicit function into a distance near its zero (first order)"""
    def g(p):
        e = 2e-4; a = f(p); G = np.stack([f(p+np.eye(3, dtype=np.float32)[i]*e)-a for i in range(3)], -1)/e; return a/np.maximum(ln(G), 1e-3)
    return g
def loft(z, rx, yf, yb, n=2.3, cx=0., cy=0., ax=2):
    """body whose cross section at height z is a super-ellipse: half width rx, depth to the front yf, to the back yb"""
    z = np.asarray(z, float); o = np.argsort(z); f = lambda v: PchipInterpolator(z[o], np.broadcast_to(np.asarray(v, float), z.shape)[o]); zz = np.linspace(z.min(), z.max(), 600); A = [f(v)(zz).astype(np.float32) for v in (rx, yf, yb, n, cx, cy)]
    def h(p):
        t = np.clip(p[:, 2], zz[0], zz[-1]); i = lambda q: np.interp(t, zz, q).astype(np.float32); X = p[:, 0]-i(A[4]); Y = p[:, 1]-i(A[5]); m = i(A[3]); a = np.abs(X)/i(A[0])+1e-6; b = np.abs(Y)/np.where(Y > 0, i(A[1]), i(A[2]))+1e-6; return (a**m+b**m)**(1/m)-1
    return unit(h)
def ell(c, r, n=2.):
    c = np.asarray(c, np.float32); r = np.asarray(r, np.float32); return unit(lambda p: (((np.abs((p-c)/r)+1e-6)**n).sum(-1))**(1/n)-1)
def mesh(f, lo, hi, h):
    """surface of f inside the box at grid size h, evaluated only near the surface. P, I"""
    from skimage.measure import marching_cubes
    lo = np.asarray(lo, float); hi = np.asarray(hi, float); k = 6; H = h*k; n = np.ceil((hi-lo)/H).astype(int)+1; ax = [lo[i]+np.arange(n[i])*H for i in range(3)]; G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3).astype(np.float32); c = np.concatenate([f(q) for q in np.array_split(G, max(1, len(G)//400000))]).reshape(n)
    # sparse blocks: a cell of k^3 voxels is refined when the surface can be in it
    near = np.abs(c) < H*2.0; from scipy.ndimage import maximum_filter; N = (n-1)*k+1; V = np.full(N, 1., np.float32); cells = np.argwhere(np.maximum.reduce([near[i:n[0]-1+i, j:n[1]-1+j, l:n[2]-1+l] for i in (0, 1) for j in (0, 1) for l in (0, 1)]))
    up = zoom(c.astype(np.float32), [(N[i])/n[i] for i in range(3)], order=1, grid_mode=False) if np.prod(N) < 9e7 else None; V = up if up is not None and up.shape == tuple(N) else V; V = np.where(np.abs(V) < h*2, np.sign(V+1e-9)*h*2, V).astype(np.float32); o = np.stack(np.meshgrid(*[np.arange(k+1)]*3, indexing='ij'), -1).reshape(-1, 3)
    for q in np.array_split(cells, max(1, len(cells)*len(o)//500000)):
        if len(q): ijk = (q[:, None]*k+o[None]).reshape(-1, 3); V[tuple(ijk.T)] = f((lo+ijk*h).astype(np.float32))
    P, I, _, _ = marching_cubes(V, 0., spacing=(h, h, h)); return (P+lo).astype(np.float32), I[:, ::-1].astype(np.uint32)
def snap(f, P, steps=3, lim=.0012, eps=1.5e-4):
    """pull vertices on to the surface and take exact normals"""
    P = P.astype(np.float32).copy(); P0 = P.copy(); E = np.eye(3, dtype=np.float32)*eps
    for i in range(steps+1):
        G = np.stack([f(P+E[j])-f(P-E[j]) for j in range(3)], -1)/(2*eps); g = np.maximum(ln(G), 1e-6)
        if i == steps: break
        d = f(P); P = P-(np.clip(d, -4e-4, 4e-4)/np.maximum(g, .3))[:, None]*G/g[:, None]; q = P-P0; l = ln(q); P = P0+q*np.minimum(1, lim/np.maximum(l, 1e-9))[:, None]
    return P, G/g[:, None]
