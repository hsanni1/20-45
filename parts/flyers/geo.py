"""surfaces and cuts for the flyers. a mesh is (P, I, N). everything is cut along exact curves given as signed distance functions."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys; sys.path.insert(0, ROOT+'/lume')
import numpy as np, math
from scipy.interpolate import PchipInterpolator
from lume import lathe, tube, TRS, smooth_normals, axis_rot
def nrm(v): return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def compact(M): P, I, N = M; u, inv = np.unique(I, return_inverse=True); return P[u], inv.reshape(-1, 3), N[u]
def cut(M, f):
    """split a mesh exactly where f (function of P, or values) = 0 -> (f<0 side, f>0 side)"""
    P, I, N = M
    if len(I) == 0: return M, M
    d = f(P) if callable(f) else f; d = np.where(np.abs(d) < 1e-6, 1e-6, d); s = d > 0; S = s[I]; k = S.sum(1); neg, pos = I[k == 0], I[k == 3]; m = (k == 1) | (k == 2); T, Sm = I[m], S[m]
    if len(T) == 0: return (P, neg, N), (P, pos, N)
    odd = np.where((Sm.sum(1) == 1)[:, None], Sm, ~Sm).argmax(1); r = np.arange(len(T)); a, b, c = T[r, odd], T[r, (odd+1) % 3], T[r, (odd+2) % 3]; n0 = len(P); n = len(T)
    def mid(i, j): w = (d[i]/(d[i]-d[j]))[:, None]; return P[i]+(P[j]-P[i])*w, nrm(N[i]+(N[j]-N[i])*w)
    p, pn = mid(a, b); q, qn = mid(a, c); P2, N2 = np.vstack([P, p, q]), np.vstack([N, pn, qn]); ip = n0+r; iq = n0+n+r; one = np.c_[a, ip, iq]; two = np.r_[np.c_[ip, b, c], np.c_[ip, c, iq]]; up = s[a]; up2 = np.r_[up, up]
    return (P2, np.vstack([neg, one[~up], two[up2]]), N2), (P2, np.vstack([pos, one[up], two[~up2]]), N2)
def band(M, f, w):
    """-> inside (f<-w), band (|f|<w), outside"""
    a, o = cut(M, lambda P: f(P)-w); i, b = cut(a, lambda P: f(P)+w); return i, b, o
def push(M, h): return M[0]+M[2]*h, M[1], M[2]
def mv(M, X): X = np.asarray(X, float); P, I, N = M; Q = np.linalg.inv(X[:3, :3]); I = I[:, ::-1] if np.linalg.det(X[:3, :3]) < 0 else I; return P @ X[:3, :3].T+X[:3, 3], I, nrm(N @ Q)
MIR = np.diag([-1., 1, 1, 1])
def smooth_key(tab, y, s=.12):
    t = np.asarray(tab, float); t = t[np.argsort(t[:, 0])]; g = np.linspace(t[0, 0], t[-1, 0], 600); v = PchipInterpolator(t[:, 0], t[:, 1])(g); h = g[1]-g[0]; n = max(int(3*s/h), 1); n = min(n, 590); k = np.exp(-.5*(np.arange(-n, n+1)*h/s)**2); k /= k.sum(); v = np.convolve(np.r_[2*v[0]-v[n:0:-1], v, 2*v[-1]-v[-2:-n-2:-1]], k, 'valid'); return np.interp(y, g, v)
class Loft:
    """closed body along y. tables [(y, value)]: w half width, z centre line, a height above it, b depth below it, n roundness (2 = ellipse, 4 = boxy). capn/capt: how blunt nose and tail are"""
    def __init__(s, w, z, a, b, n=2.5, capn=(.35, 2.), capt=(.35, 2.), sm=.12):
        s.t = [w, z, a, b, n if np.ndim(n) else [(w[0][0], n), (w[-1][0], n)]]; ys = [q[0] for q in w]; s.y0, s.y1 = min(ys), max(ys); s.capn, s.capt, s.sm = capn, capt, sm
    def at(s, y):
        y = np.clip(y, s.y0, s.y1); w, z, a, b, n = [smooth_key(t, y, s.sm) for t in s.t]; e = np.ones_like(y)
        for (l, p), d in ((s.capn, s.y1-y), (s.capt, y-s.y0)): e = e*(1-np.clip(1-d/l, 0, 1)**p)**(1/p)
        return w*e, z, a*e, b*e, n
    def F(s, P):
        """<0 inside"""
        w, z, a, b, n = s.at(P[:, 1]); dz = P[:, 2]-z; h = np.where(dz > 0, a, b); r = (np.abs(P[:, 0])/np.maximum(w, 1e-4))**n+(np.abs(dz)/np.maximum(h, 1e-4))**n; o = (P[:, 1] <= s.y0) | (P[:, 1] >= s.y1); return np.where(o, 1., (r**(1/n)-1)*np.minimum(np.maximum(w, .02), h+.02))
    def mesh(s, ny, nu, inset=0.):
        q = np.linspace(0, 1, ny); q = q*.45+.55*(.5-.5*np.cos(np.pi*q)); y = s.y0+(s.y1-s.y0)*q; w, z, a, b, n = s.at(y); th = np.linspace(-np.pi/2, 1.5*np.pi, 361); G = np.zeros((ny, nu+1, 3)); c, si = np.cos(th), np.sin(th)
        for i in range(ny):
            k = 2/n[i]; x = np.sign(c)*np.abs(c)**k*max(w[i], 1e-3); v = np.sign(si)*np.abs(si)**k*np.where(si > 0, max(a[i], 1e-3), max(b[i], 1e-3)); l = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(v)))]
            # equal steps on each quarter so that left and right match
            g = np.concatenate([np.interp(np.linspace(l[j*90], l[(j+1)*90], nu//4, endpoint=False), l, np.arange(361)) for j in range(4)]+[[360.]]); G[i, :, 0] = np.interp(g, np.arange(361), x); G[i, :, 1] = y[i]; G[i, :, 2] = z[i]+np.interp(g, np.arange(361), v)
        E = np.concatenate([G[:, -2:-1], G, G[:, 1:2]], 1); du = (E[:, 2:]-E[:, :-2]); dv = np.gradient(G, axis=0); N = np.cross(du, -dv); N = nrm(N); N[0] = [0, -1, 0]; N[-1] = [0, 1, 0]; c0 = G.mean(1, keepdims=True); flip = np.sum(N[1:-1]*(G-c0)[1:-1]) < 0
        if flip: N[1:-1] *= -1
        if inset: G = G-N*inset
        i = np.arange(ny*(nu+1)).reshape(ny, nu+1); A, B, C, D = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); T = np.r_[np.c_[A, C, B], np.c_[A, D, C]]; P = G.reshape(-1, 3); N = N.reshape(-1, 3); g = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); T = T[np.linalg.norm(g, axis=1) > 1e-9]; g = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); T = np.where((np.sum(g*N[T].sum(1), 1) < 0)[:, None], T[:, ::-1], T); return P, T, N
# ---- distance functions
def rrect(u, v, cu, cv, hu, hv, r=.05):
    """rounded rectangle in two coordinate arrays"""
    a, b = np.abs(u-cu)-hu+r, np.abs(v-cv)-hv+r; return np.hypot(np.maximum(a, 0), np.maximum(b, 0))+np.minimum(np.maximum(a, b), 0)-r
def poly(u, v, pts, r=0.):
    """polygon, corners rounded by r"""
    c = np.asarray(pts, float); q = np.stack([u, v], -1); d = np.full(len(q), 1e9); ins = np.zeros(len(q), bool); m = c.mean(0)
    if r: e = np.roll(c, -1, 0)-c; ar = np.sum(c[:, 0]*np.roll(c[:, 1], -1)-c[:, 1]*np.roll(c[:, 0], -1)); nn = nrm(np.stack([e[:, 1], -e[:, 0]], 1))*np.sign(ar); o = np.sum(c*nn, 1)-r; k = len(c); c = np.array([np.linalg.solve(np.stack([nn[i-1], nn[i]]), [o[i-1], o[i]]) for i in range(k)])
    for i in range(len(c)):
        a, b = c[i], c[(i+1) % len(c)]; e = b-a; w = q-a; t = np.clip(w @ e/(e @ e), 0, 1); d = np.minimum(d, np.hypot(*(w-t[:, None]*e).T)); x = (a[1] > q[:, 1]) != (b[1] > q[:, 1]); ins ^= x & (q[:, 0] < (b[0]-a[0])*(q[:, 1]-a[1])/(b[1]-a[1]+1e-12)+a[0])
    return np.where(ins, -d, d)-r
# ---- hardware
def lath(prof, n, M=None):
    P, I, _ = lathe(prof, n); p = np.asarray(prof, float); t = np.gradient(p, axis=0); nn = nrm(np.stack([t[:, 1], -t[:, 0]], 1)); a = np.linspace(0, 2*np.pi, n+1); N = np.stack([np.outer(np.cos(a), nn[:, 0]), np.outer(np.sin(a), nn[:, 0]), np.tile(nn[:, 1], (n+1, 1))], -1).reshape(-1, 3); g = np.cross(P[I[:, 1]]-P[I[:, 0]], P[I[:, 2]]-P[I[:, 0]]); k = np.linalg.norm(g, axis=1) > 1e-10; I, g = I[k], g[k]; I = np.where((np.sum(g*N[I].sum(1), 1) < 0)[:, None], I[:, ::-1], I); m = (P.astype(float), I.astype(int), N); return m if M is None else mv(m, M)
def tub(path, r, n=8, M=None): P, I, _ = tube(path, r, n); m = (P.astype(float), I.astype(int), smooth_normals(P, I)); return m if M is None else mv(m, M)
def foil(c, t, n=12):
    """symmetric aerofoil outline (chordwise forward +, thickness), rounded nose, thin tail"""
    a = np.linspace(0, np.pi, n); x = .5-.5*np.cos(a); y = 5*t*(.2969*np.sqrt(x)-.126*x-.3516*x**2+.2843*x**3-.1015*x**4)+.004; X = np.r_[x, x[-2:0:-1]]; Y = np.r_[y, -y[-2:0:-1]]; return np.stack([(.5-X)*c, Y*c], 1)
def wing(st, n=10, close=True):
    """stations [(pos, chord, thickness ratio, chord direction, normal direction)] -> skin"""
    st = [s if len(s) == 5 else (*s, (0, 1, 0), (0, 0, 1)) for s in st]; R = []
    for p, c, t, cd, nd in st: f = foil(c, t, n); R.append(np.asarray(p, float)+f[:, :1]*nrm(np.asarray(cd, float))+f[:, 1:]*nrm(np.asarray(nd, float)))
    m = len(R[0]); P = np.vstack(R); i = np.arange(len(R)*m).reshape(len(R), m); A, B, C, D = i[:-1], i[1:], np.roll(i[1:], -1, 1), np.roll(i[:-1], -1, 1); T = np.r_[np.c_[A.ravel(), B.ravel(), C.ravel()], np.c_[A.ravel(), C.ravel(), D.ravel()]]
    if close:
        for e, s in ((0, 1), (len(R)-1, -1)): k = np.arange(1, m//2); l = i[e]; F = np.r_[np.c_[l[k], l[(k+1)], l[m-k-1]], np.c_[l[k], l[m-k-1], l[m-k]]]; T = np.vstack([T, F[:, ::s]])
    P0 = P; N = smooth_normals(P, T); c = P.mean(0); g = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); q = P[T].mean(1); sec = np.asarray([s[0] for s in st], float); near = sec[np.argmin(np.linalg.norm(q[:, None]-sec[None], axis=2), 1)]
    if np.sum(g*(q-near)) < 0: T = T[:, ::-1]; N = -N
    return P, T, N.astype(float)
