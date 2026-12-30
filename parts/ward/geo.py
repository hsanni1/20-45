"""the hall's own frame: x = right of the way we fly, y = along it (0 = the end where we come in), z up from the floor"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, math, numpy as np; sys.path[:0] = [ROOT, ROOT+'/lume']
import lume; from lume import TRS, tube, lathe, grid, smooth_normals; from film import layout as L, kit
_a, _b = np.array(L.WARD['a']), np.array(L.WARD['b']); LEN = float(np.linalg.norm(_b-_a)); _f = (_b-_a)/LEN; _r = np.cross(_f, [0, 0, 1.])
H = np.eye(4); H[:3, 0] = _r; H[:3, 1] = _f; H[:3, 2] = [0, 0, 1]; H[:3, 3] = _a
RIB0, BAY = .35, (LEN-.7)/12; RIBS = [RIB0+BAY*i for i in range(13)]
SCAN = TRS((-3.45, 14.1, 0), (0, 0, 76)); TAB_Z = .95                      # the scanner: +y runs from the head to the feet
SCREEN = TRS((-3.55, 20.55, 3.22), (0, 0, 9)); SCR = (4.6, 2.35)
PSIT = TRS((3.65, 20.7, 0), (0, 0, 140))                                     # patient on the bed's edge
GIRL = TRS((-1.80, 32.85, 0), (0, 0, 184)); BELL = np.array([-1.965, 32.62, 2.02])   # BELL = pivot under the bracket
def rib_path(off=0., n=9):
    """half outline of the hall (x >= 0) from the floor to the middle of the roof: points, outward normals"""
    a = np.linspace(0, math.pi/2, n); P = [(6.35, 0.), (6.35, 1.75)]+[(5.0+1.35*math.cos(q), 3.5+1.35*math.sin(q)) for q in a]+[(4.1, 4.875), (3.3, 4.895), (2.2, 4.92), (1.1, 4.935), (0, 4.94)]; N = [(1, 0), (1, 0)]+[(math.cos(q), math.sin(q)) for q in a]+[(.03, 1), (.03, 1), (.02, 1), (.01, 1), (0, 1)]; P, N = np.array(P, float), np.array(N, float); N /= np.linalg.norm(N, axis=1, keepdims=True); return P+N*off, N
def full(off=0., n=9): P, N = rib_path(off, n); return np.vstack([P*[-1, 1], P[-2::-1]]), np.vstack([N*[-1, 1], N[-2::-1]])
def sweep(P2, N2, w, d0, d1, y, bev=.012):
    """bar along a path in the xz plane. w = width along y, from d0 to d1 along the normal. smooth along, crisp across. P, I, N, UV"""
    pr = [(-w/2+bev, d0), (w/2-bev, d0), (w/2, d0+bev), (w/2, d1-bev), (w/2-bev, d1), (-w/2+bev, d1), (-w/2, d1-bev), (-w/2, d0+bev)]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))]; n = len(P2); P, N, U, T = [], [], [], []; k = 0; c = 0.
    for i in range(8):
        a, b = np.array(pr[i]), np.array(pr[(i+1) % 8]); e = b-a; l = np.hypot(*e); m = np.array([e[1], -e[0]])/l
        for q, u in ((a, c), (b, c+l)): P.append(np.c_[P2[:, 0]+N2[:, 0]*q[1], np.full(n, y+q[0]), P2[:, 1]+N2[:, 1]*q[1]]); N.append(np.c_[N2[:, 0]*m[1], np.full(n, m[0]), N2[:, 1]*m[1]]); U.append(np.c_[np.full(n, u/.6+y*.37), s/2.4+y*.21])
        j = np.arange(n-1); T += [np.c_[k+j, k+n+j, k+n+j+1], np.c_[k+j, k+n+j+1, k+j+1]]; c += l; k += 2*n
    return np.vstack(P), np.vstack(T), np.vstack(N), np.vstack(U)
def sheet(P2, N2, y0, y1):
    n = len(P2); P = np.vstack([np.c_[P2[:, 0], np.full(n, y), P2[:, 1]] for y in (y0, y1)]); N = np.vstack([np.c_[N2[:, 0], np.zeros(n), N2[:, 1]]]*2); j = np.arange(n-1); return P, np.vstack([np.c_[j, j+1, n+j+1], np.c_[j, n+j+1, n+j]]), N
def extr(prof, y0, y1):
    """closed profile [(x, z)] pulled along y, flat sides and end caps (convex)"""
    p = np.array(prof, float); m = len(p); P, T, N = [], [], []; k = 0; c = p.mean(0)
    for i in range(m):
        a, b = p[i], p[(i+1) % m]; e = b-a; nn = np.array([e[1], -e[0]])/np.hypot(*e); nn = nn if nn @ (a-c) > 0 else -nn; P += [(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], y1, b[1]), (a[0], y1, a[1])]; N += [(nn[0], 0, nn[1])]*4; T += [(k, k+1, k+2), (k, k+2, k+3)]; k += 4
    for y, s in ((y0, -1), (y1, 1)): P += [(q[0], y, q[1]) for q in p]; N += [(0, s, 0)]*m; T += [(k, k+i, k+i+1) for i in range(1, m-1)]; k += m
    return np.array(P, float), np.array(T), np.array(N, float)
class Out(kit.Bag):
    M = None
    def _m(s, M): return M if s.M is None else (s.M if M is None else s.M @ M)
    def box(s, mat, c, h, bev=.01, r=(0, 0, 0), C=None, seg=1): P, I, N = kit.bbox_n(h, bev, seg) if bev > 0 else (*kit.bbox(h, 0), None); P0 = P; s.add(mat, (P, I, N) if N is not None else (P, I), s._m(TRS(c, r)), C)
    def tube(s, mat, path, r, n=10, C=None): P, I, _ = tube(path, r, n); s.add(mat, (P, I, smooth_normals(P, I)), s._m(None), C)
    def cyl(s, mat, a, b, r, n=20, bev=.004, C=None):
        """closed cylinder with small bevels from a to b"""
        a, b = np.array(a, float), np.array(b, float); d = b-a; h = np.linalg.norm(d); z = d/h; x = np.cross((0, 1, 0) if abs(z[1]) < .9 else (1, 0, 0), z); x /= np.linalg.norm(x); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(z, x), z, a; bev = min(bev, r*.4, h*.3); s.lat(mat, [(0, 0), (r-bev, 0), (r, bev), (r, h-bev), (r-bev, h), (0, h)], M, n, C)
    def lat(s, mat, prof, M=None, n=32, C=None, smooth=False):
        P, I, UV = lathe(prof, n)
        if smooth: N = smooth_normals(P, I); a = n+1; m = len(prof); q = N.reshape(a, m, 3); q[0] = q[-1] = q[0]+q[-1]; N = q.reshape(-1, 3); N /= np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9); s.add(mat, (P, I, N), s._m(M), C); return
        pr = np.array(prof, float); a = np.linspace(0, 2*np.pi, n+1); co, si = np.cos(a), np.sin(a); Ps, Ns, Ts = [], [], []; k = 0
        for i in range(len(pr)-1):
            e = pr[i+1]-pr[i]; l = np.hypot(*e)
            if l < 1e-9: continue
            nr, nz = e[1]/l, -e[0]/l
            for q in (pr[i], pr[i+1]): Ps.append(np.c_[co*q[0], si*q[0], np.full(n+1, q[1])]); Ns.append(np.c_[co*nr, si*nr, np.full(n+1, nz)])
            j = np.arange(n); Ts += [np.c_[k+j, k+j+1, k+n+1+j+1], np.c_[k+j, k+n+1+j+1, k+n+1+j]]; k += 2*(n+1)
        s.add(mat, (np.vstack(Ps), np.vstack(Ts), np.vstack(Ns)), s._m(M), C)
    def sm(s, mat, P, I, M=None, C=None, UV=None): s.add(mat, (P, I, smooth_normals(P, I)), s._m(M), C, UV)
    def text(s, mat, z, k, h, M): P = z[k+'_P']*[h, h, h]; s.add(mat, (P, z[k+'_I']), s._m(M))
def leaf(l, w, curl=.5, fold=.25, n=6, tip=1.):
    """leaf along +y from the origin, face up, bends down with curl"""
    t = np.linspace(0, 1, n); wd = w*.5*np.sin(np.pi*np.clip(t, 0, 1)**.8)**.8*(1-t**6*.3)+.002; a = curl*t*1.4; y = np.r_[0, np.cumsum(np.cos((a[1:]+a[:-1])/2))]*l/(n-1); z = -np.r_[0, np.cumsum(np.sin((a[1:]+a[:-1])/2))]*l/(n-1); P = np.stack([np.stack([k*wd, y, z+abs(k)*wd*fold], 1) for k in (-1, 0, 1)], 1).reshape(-1, 3); i = np.arange(n*3).reshape(n, 3); q = lambda j: np.vstack([np.c_[i[:-1, j], i[:-1, j+1], i[1:, j+1]], np.c_[i[:-1, j], i[1:, j+1], i[1:, j]]]); return P, np.vstack([q(0), q(1)])
