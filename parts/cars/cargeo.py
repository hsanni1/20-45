"""surfaces for vehicles: smooth lofts, exact cuts by scalar fields, seated figures"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, math, numpy as np
sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
from lume import smooth_normals, lathe, tube, fbm, TRS
from film import kit
from scipy.interpolate import PchipInterpolator
def clean(P, N, I):
    a = np.linalg.norm(np.cross(P[I[:, 1]]-P[I[:, 0]], P[I[:, 2]]-P[I[:, 0]]), axis=1); I = I[a > 1e-10]; u, inv = np.unique(I, return_inverse=True); return P[u], N[u], inv.reshape(-1, 3)
def clip(m, f):
    """split (P,N,I) by per-vertex values f: returns the part with f<0, the part with f>0, and the cut as segments (k,2,3) with normals"""
    P, N, I = m; f = np.where(np.abs(f) < 1e-7, 1e-7, f); s = f < 0; c = s[I].sum(1); neg, pos = I[c == 3], I[c == 0]; X = I[(c == 1) | (c == 2)]
    if len(X) == 0: return (P, N, neg), (P, N, pos), (np.zeros((0, 2, 3)), np.zeros((0, 2, 3)))
    sx = s[X]; lone = np.where(sx.sum(1) == 1, np.argmax(sx, 1), np.argmin(sx, 1)); r = np.arange(len(X)); a, b, d = X[r, lone], X[r, (lone+1) % 3], X[r, (lone+2) % 3]
    def mid(i, j): t = (f[i]/(f[i]-f[j]))[:, None]; n = N[i]*(1-t)+N[j]*t; return P[i]*(1-t)+P[j]*t, n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    p1, n1 = mid(a, b); p2, n2 = mid(a, d); k = len(P); n = len(X); P2 = np.vstack([P, p1, p2]); N2 = np.vstack([N, n1, n2]); i1, i2 = np.arange(n)+k, np.arange(n)+k+n; L = np.c_[a, i1, i2]; O = np.r_[np.c_[i1, b, d], np.c_[i1, d, i2]]; ln = s[a]
    neg = np.vstack([neg, L[ln], O[np.r_[~ln, ~ln]]]); pos = np.vstack([pos, L[~ln], O[np.r_[ln, ln]]]); return (P2, N2, neg), (P2, N2, pos), (np.stack([p1, p2], 1), np.stack([n1, n2], 1))
def rrect(a, b, ca, cb, ha, hb, r):
    """signed distance to a rounded rectangle in the plane (a, b)"""
    qa, qb = np.abs(a-ca)-ha+r, np.abs(b-cb)-hb+r; return np.minimum(np.maximum(qa, qb), 0)+np.hypot(np.maximum(qa, 0), np.maximum(qb, 0))-r
def ss(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
class Loft:
    """closed body along y. knots: lists of (y normalised -1 rear .. 1 front, value). nu, nl: section exponents over and under the widest line zm. pf, pr: plan exponents of nose and tail"""
    def __init__(s, L, w, top, zm, bot, nu=2.6, nl=3.2, pf=3.2, pr=3.4, y0=0., kt=1., kb=1., disp=None):
        s.L = L; s.y0 = y0; s.nu, s.nl, s.pf, s.pr, s.kt, s.kb, s.disp = nu, nl, pf, pr, kt, kb, disp
        g = lambda k: (lambda y: np.full(np.shape(y), float(k))) if np.ndim(k) == 0 else (lambda F, a, b: lambda y: F(np.clip(y, a, b)))(PchipInterpolator(*np.array(k, float).T), k[0][0], k[-1][0]); s.w, s.top, s.zm, s.bot = g(w), g(top), g(zm), g(bot)
    def sec(s, yn):
        yn = np.clip(yn, -1, 1); p = np.where(yn > 0, s.pf, s.pr); k = np.maximum(1-np.abs(yn)**p, 0)**(1/p); m = s.zm(yn); return s.w(yn)*k, m+(s.top(yn)-m)*k**s.kt, m, m-(m-s.bot(yn))*k**s.kb
    def mesh(s, nt, nphi):
        t = np.linspace(-np.pi/2, np.pi/2, nt); p = np.where(t > 0, s.pf, s.pr); c, q = np.abs(np.cos(t)), np.abs(np.sin(t)); r = (c**p+q**p)**(-1/p); yn = np.sign(t)*q*r; yn[0], yn[-1] = -1, 1; w, zt, zm, zb = (v[:, None] for v in s.sec(yn)); a = np.linspace(0, 2*np.pi, nphi, endpoint=False)+np.pi/nphi; C, S = np.cos(a), np.sin(a); n = np.where(S > 0, s.nu, s.nl); R = (np.abs(C)**n+np.abs(S)**n)**(-1/n); X = w*(C*R); Z = zm+np.where(S > 0, zt-zm, zm-zb)*(S*R); P = np.stack([X, np.broadcast_to((yn*s.L/2+s.y0)[:, None], X.shape), Z], -1).reshape(-1, 3); i = np.arange(nt*nphi).reshape(nt, nphi); A, B, D, E = i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]; I = np.concatenate([np.stack([A, D, B], -1).reshape(-1, 3), np.stack([A, E, D], -1).reshape(-1, 3)])
        def nrm(P):
            N = smooth_normals(P, I); 
            for e, v in ((0, -1.), (-1, 1.)): N[i[e]] = (0, v, 0)
            return N
        N = nrm(P)
        if np.mean(np.sum(N*(P-[0, s.y0, float(s.zm(0.))]), 1)) < 0: I = I[:, ::-1]; N = nrm(P)
        if s.disp is not None: P = P+N*s.disp(P)[:, None]; N = nrm(P)
        return P, N, I
    def f(s, P):
        yn = (P[:, 1]-s.y0)/(s.L/2); w, zt, zm, zb = s.sec(yn); dz = P[:, 2]-zm; up = dz > 0; h = np.maximum(np.where(up, zt-zm, zm-zb), 1e-4); n = np.where(up, s.nu, s.nl); return np.where(np.abs(yn) >= 1, 1.+np.abs(yn), ((np.abs(P[:, 0])/np.maximum(w, 1e-4))**n+(np.abs(dz)/h)**n)**(1/n)-1)
    def dist(s, P):
        """signed distance, good near the surface"""
        e = 1e-3; f = s.f(P); g = np.stack([(s.f(P+d)-s.f(P-d))/(2*e) for d in np.eye(3)*e], 1); return f/np.maximum(np.linalg.norm(g, axis=1), .3)
    def side(s, y, z):
        w, zt, zm, zb = s.sec((np.asarray(y, float)-s.y0)/(s.L/2)); dz = z-zm; h = np.where(dz > 0, zt-zm, zm-zb); n = np.where(dz > 0, s.nu, s.nl); return w*np.maximum(1-np.abs(dz/h)**n, 0)**(1/n)
def topz(b, x, y):
    w, zt, zm, zb = b.sec((np.asarray(y, float)-b.y0)/(b.L/2)); return float(zm+(zt-zm)*max(1-abs(x/w)**b.nu, 0)**(1/b.nu))
class Car:
    """parts by material, cut with fields"""
    def __init__(s): s.b = kit.Bag(); s.m = {}
    def put(s, name, m):
        if len(m[2]): s.m.setdefault(name, []).append(m)
    def cut(s, src, field, new, only=None):
        """what of material src has field(P,N) < 0 becomes `new` (None = gone). returns the cut line"""
        out = []; S = []
        for m in s.m.pop(src, []):
            a, b, sg = clip(m, field(m[0], m[1])); S.append(sg); s.put(new, clean(*a)) if new and len(a[2]) else None
            if len(b[2]): out.append(clean(*b))
        s.m.setdefault(src, []).extend(out) if out else None; return np.concatenate([q[0] for q in S]) if S else np.zeros((0, 2, 3)), np.concatenate([q[1] for q in S]) if S else np.zeros((0, 2, 3))
    def line(s, src, field, w=.0035, new='gap'):
        """a dark joint of half width w along field = 0"""
        for src in ([src] if isinstance(src, str) else src):
            s.cut(src, lambda P, N: field(P, N)-w, '_t'); s.cut('_t', lambda P, N: field(P, N)+w, src); s.m[new] = s.m.get(new, [])+s.m.pop('_t', [])
    def band(s, src, sf, h, lim, new):
        """thin strip |sf|<h where lim<0, exact even when it is thinner than the mesh"""
        s.cut(src, lim, '_l'); s.cut('_l', lambda P, N: sf(P)-h, '_m'); s.cut('_m', lambda P, N: -h-sf(P), new); s.m[src] = s.m.get(src, [])+s.m.pop('_l', [])+s.m.pop('_m', [])
    def wall(s, seg, to, mat):
        """strip from a cut line (k,2,3) to to(P)"""
        if len(seg) == 0: return
        a, b = seg[:, 0], seg[:, 1]; k = len(a); s.b.add(mat, (np.vstack([a, b, to(b), to(a)]), np.r_[np.c_[np.arange(k), np.arange(k)+k, np.arange(k)+2*k], np.c_[np.arange(k), np.arange(k)+2*k, np.arange(k)+3*k]]))
    def add(s, mat, mesh, M=None, C=None, UV=None): s.b.add(mat, mesh, M, C, UV)
    def box(s, mat, c, h, bev=.02, seg=2, r=(0, 0, 0), C=None): h = np.asarray(h, float); s.b.add(mat, kit.bbox_n(h, min(bev, h.min()*.95), seg) if bev > 0 else kit.bbox(h, 0), TRS(c, r), C)
    def tube(s, mat, pts, r, n=8): q = tube(np.array(pts, float), r, n); s.b.add(mat, (q[0], q[1], smooth_normals(q[0], q[1])))
    def lathe(s, mat, prof, n, M=None, sharp=30):
        """profile split at its corners so that they stay crisp"""
        p = np.array(prof, float); d = np.diff(p, axis=0); a = np.degrees(np.arctan2(d[:, 1], d[:, 0])); cut = [0]+[i+1 for i in range(len(a)-1) if abs((a[i+1]-a[i]+180) % 360-180) > sharp]+[len(p)-1]
        for i, j in zip(cut[:-1], cut[1:]): q = lathe(p[i:j+1], n); N = smooth_normals(q[0], q[1]); m = j-i+1; e = (N[:m]+N[-m:]); e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9); N[:m] = N[-m:] = e; s.b.add(mat, (q[0], q[1], N), M)
    def done(s, dirt=(.16, .55), seed=0, dirtmats=('paint', 'dark', 'steel', 'white')):
        for k, L in s.m.items():
            for P, N, I in L:
                s.b.add(k, (P, I, N))
        s.m = {}; out = s.b.merged()
        for q in out:
            if q['mat'] in dirtmats: P = q['P']; d = (1-ss(dirt[0], dirt[1], P[:, 2]+.10*fbm(P*[3, 1.2, 3], 4, seed=seed)))*.42+.05*np.clip(fbm(P*[2, 1, 6], 4, seed=seed+3), 0, 1); q['C'] = (q['C']*(1-d[:, None]*np.array([.75, .85, 1.]))).astype(np.float32)
        return out
def wheel(c, x, y, R, W, lod=0, rimk=.70, mat='rim'):
    """tyre and a turning rim, seen as rings (spokes in motion). axle along x, outer face to the side of x"""
    M = np.eye(4); s = 1 if x > 0 else -1; M[:3, :3] = np.array([[0, 0, s], [s, 0, 0], [0, 1, 0]], float) if s > 0 else np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], float); M[:3, 3] = (x, y, R); h = W/2
    if lod: c.lathe('rubber', [(R*rimk, h*.95), (R*.97, h*.95), (R, h*.6), (R, -h)], 10, M); c.lathe(mat, [(0, h*.7), (R*rimk, h*.95)], 10, M); return
    n = 56; g = lambda r, z: (R*r, z); r = rimk
    pts = [(R*r, h*.86), (R*(r+.03), h*.97), (R*.86, h), (R*.94, h*.95), (R*.985, h*.80), (R, h*.62)]; c.lathe('rubber', pts, n, M, 60)
    for z0, z1 in ((.62, .30), (.24, -.04), (-.10, -.38), (-.44, -1.)): c.lathe('rubber', [(R*.985, h*(z0+.02)), (R, h*z0), (R, h*z1), (R*.985, h*(z1-.02))], n, M, 60)
    c.lathe(mat, [(R*(r-.045), h*.62), (R*(r-.035), h*.90), (R*(r-.01), h*.96), (R*r, h*.88), (R*r, h*.5)], n, M, 50)        # rim flange
    c.lathe('rimblur', [(R*.24, h*.70), (R*.42, h*.60), (R*(r-.045), h*.62)], n, M, 60); c.lathe(mat, [(R*.50, h*.625), (R*.515, h*.68), (R*.55, h*.68), (R*.565, h*.625)], n, M, 50)
    c.lathe(mat, [(0, h*.86), (R*.13, h*.86), (R*.16, h*.80), (R*.24, h*.68)], n//2, M, 40); c.lathe('dark', [(0, h*.88), (R*.07, h*.875), (R*.075, h*.86)], 20, M, 40)
# ---------------------------------------------------------------- people
SKIN = [(.87, .68, .56), (.55, .37, .27), (.74, .54, .41), (.36, .23, .17), (.92, .76, .66)]
def figure(pose='sit', skin=0, hair=(.10, .07, .05), top=(.2, .3, .4), legs=(.12, .13, .16), shoe=(.75, .75, .72), arms=((.14, .26, .22), (.14, .24, .24)), lean=0., head=0., h=.02, long=False, drop=.43):
    """seated on a cushion whose top is z 0, facing +y; or 'stand' with the feet on z 0. returns P, I, N, C"""
    from skimage.measure import marching_cubes
    G = []; cl = math.radians(lean); up = lambda y, z: (y*math.cos(cl)-z*math.sin(cl), z*math.cos(cl)+y*math.sin(cl)); st = pose == 'stand'; z0 = .86 if st else .0
    def cap(col, a, b, ra, rb, k=.03): G.append((col, 'c', np.array(a, float), np.array(b, float), ra, rb))
    def ell(col, c, r): G.append((col, 'e', np.array(c, float), np.array(r, float), 0, 0))
    T = lambda x, y, z: (x, up(y, z)[0], up(y, z)[1]+z0)
    for s in (-1, 1):
        if st: cap(1, (s*.09, 0, .90), (s*.095, .02, .48), .088, .062); cap(1, (s*.095, .02, .48), (s*.10, -.02, .10), .060, .045); cap(2, (s*.10, -.04, .05), (s*.12, .13, .035), .042, .036)
        elif drop < .3: e = -drop+.055; cap(1, (s*.085, .02, .085), (s*.115, .385, .165), .090, .060); cap(1, (s*.115, .385, .16), (s*.105, .66, e), .058, .043); cap(2, (s*.105, .67, e-.015), (s*.125, .79, e+.04), .040, .034)
        else: cap(1, (s*.085, .02, .085), (s*.105+.0*s, .43, .105), .090, .062); cap(1, (s*.105, .43, .10), (s*.10, .47, -.32), .058, .043); cap(2, (s*.10, .45, -.38), (s*.115, .60, -.40), .042, .034)
        cap(0, T(s*.055, 0, .10), T(s*.075, -.02, .42), .108, .100); cap(0, T(0, -.02, .49), T(s*.165, -.035, .475), .070, .062)
        w = arms[(s+1)//2]; sh = np.array(T(s*.19, -.03, .465)); wr = np.array([s*w[0], w[1], w[2]+z0]); d = wr-sh; L = np.linalg.norm(d); q = min(L, .50); d = d/L; wr = sh+d*q; hh = math.sqrt(max(.262**2-(q/2)**2, 1e-4)); o = np.array([s*.55, -.35, -1.]); o -= d*(o@d); o /= np.linalg.norm(o); el = (sh+wr)/2+o*hh; cap(0, sh, el, .058, .046); cap(0, el, el+(wr-el)*.86, .045, .036); cap(3, el+(wr-el)*.88, wr+(wr-el)*.14, .029, .030); cap(3, wr+(wr-el)*.10, wr+(wr-el)*.42+np.array([-s*.02, .02, -.01]), .033, .020)
    cap(3, T(0, -.02, .53), T(0, .0, .64), .052, .050); hc = np.array(T(0, .015, .735)); ch, sh = math.cos(head), math.sin(head); hd = lambda x, y, z: hc+np.array([x*ch-y*sh, x*sh+y*ch, z]); ell(3, hd(0, 0, 0), (.074, .092, .108)); cap(3, hd(0, .055, -.06), hd(0, .072, -.075), .040, .030); cap(3, hd(0, .088, .005), hd(0, .108, -.022), .010, .014)
    ell(4, hd(0, -.022, .028), (.086, .095, .102)); (cap(4, hd(0, -.07, .0), T(0, -.10, .50), .075, .055) if long else cap(4, hd(0, -.06, -.02), hd(0, -.05, -.05), .068, .05))
    lo = np.array([-.36, -.36, -.46 if not st else -.03]); hi = np.array([.36, .75 if not st else .60, .92+z0]); n = ((hi-lo)/h).astype(int)+1; g = np.stack(np.meshgrid(*[lo[i]+np.arange(n[i])*h for i in range(3)], indexing='ij'), -1).astype(np.float32); D = np.full(g.shape[:3], 9., np.float32); B = np.full((5,)+g.shape[:3], 9., np.float32)
    for c, ty, a, b, ra, rb in G:
        if ty == 'c': ab = b-a; t = np.clip(((g-a)@ab)/(ab@ab+1e-9), 0, 1); d = np.linalg.norm(g-a-t[..., None]*ab, axis=-1)-(ra+(rb-ra)*t)
        else: d = (np.linalg.norm((g-a)/b, axis=-1)-1)*b.min()
        if c == 4: d = np.maximum(d, ((g-hc)@np.array([-sh*1., ch, 0])-.035-.25*(g[..., 2]-hc[2])))
        k = .030 if c in (0, 1) else .014; e = np.maximum(k-np.abs(B[c]-d), 0)/k; B[c] = np.minimum(B[c], d)-e*e*k*.25
    B[1] = np.maximum(B[1], -9); D = B.min(0); P, I, _, _ = marching_cubes(D, 0., spacing=(h,)*3); P = P+lo; N = smooth_normals(P, I); 
    if np.mean(np.sum(N*(P-P.mean(0)), 1)) < 0: I = I[:, ::-1]; N = -N
    ij = np.clip(np.round((P-lo)/h).astype(int), 0, n-1); q = B[:, ij[:, 0], ij[:, 1], ij[:, 2]].argmin(0); cols = np.array([top, legs, shoe, SKIN[skin], hair], float); C = cols[q]; f = fbm(P*9., 3, seed=skin); C = np.clip(C*(1+.16*f[:, None]), 0, 1); return P.astype(np.float32), I.astype(np.uint32), N, C
