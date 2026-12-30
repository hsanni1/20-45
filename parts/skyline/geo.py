"""modelling helpers for the city: a quad/mesh bag by material, polygons, facades, roofs, trees"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, math, numpy as np
sys.path.insert(0, ROOT+'/lume')
from lume import icosphere, fbm, smooth_normals
WHITE, CONC, SAND, TERRA, TIMB, CHAR, SAGE, BLUE, ROOF = [np.array(c) for c in ((.88, .86, .82), (.70, .68, .64), (.84, .79, .70), (.74, .56, .45), (.66, .49, .33), (.24, .26, .28), (.66, .71, .66), (.62, .69, .75), (.70, .70, .68))]
class B:
    def __init__(s): s.d = {}
    def _a(s, m, P, I, N, C, UV): s.d.setdefault(m, []).append((np.asarray(P, np.float32), np.asarray(I, np.uint32), np.asarray(N, np.float32), np.broadcast_to(np.asarray(C, np.float32), np.shape(P)), np.zeros((len(P), 2), np.float32) if UV is None else np.asarray(UV, np.float32)))
    def q(s, m, Q, C=(1, 1, 1), UV=None):
        """quads (k,4,3) counter-clockwise seen from outside; C (3,) or (k,3); UV (k,4,2)"""
        Q = np.asarray(Q, float).reshape(-1, 4, 3); k = len(Q)
        if not k: return
        n = np.cross(Q[:, 2]-Q[:, 0], Q[:, 3]-Q[:, 1]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); i = np.arange(k)[:, None]*4; C = np.broadcast_to(np.asarray(C, float), (k, 3)); s._a(m, Q.reshape(-1, 3), np.concatenate([i+[0, 1, 2], i+[0, 2, 3]]), np.repeat(n, 4, 0), np.repeat(C, 4, 0), None if UV is None else np.asarray(UV).reshape(-1, 2))
    def m(s, m, P, I, N=None, C=(1, 1, 1), UV=None): s._a(m, P, I, smooth_normals(P, I) if N is None else N, C, UV)
    def add(s, o, M=None):
        for m, L in o.d.items():
            for P, I, N, C, U in L:
                if M is not None: P = (P @ M[:3, :3].T+M[:3, 3]).astype(np.float32); N = N @ M[:3, :3].T; N = (N/np.linalg.norm(N, axis=1, keepdims=True).clip(1e-9)).astype(np.float32)
                s.d.setdefault(m, []).append((P, I, N, C, U))
        return s
    def parts(s):
        out = []
        for m, L in s.d.items(): k = np.r_[0, np.cumsum([len(x[0]) for x in L])]; out.append(dict(P=np.concatenate([x[0] for x in L]), I=np.concatenate([x[1]+k[i] for i, x in enumerate(L)]).astype(np.uint32), N=np.concatenate([x[2] for x in L]), C=np.concatenate([x[3] for x in L]), UV=np.concatenate([x[4] for x in L]), mat=m))
        return out
    def tris(s): return sum(len(x[1]) for L in s.d.values() for x in L)
    # ---- shapes
    def box(s, m, c, h, yaw=0., C=(1, 1, 1), bottom=False):
        """boxes: c (n,3) centres, h (n,3) half sizes, yaw degrees"""
        c = np.atleast_2d(np.asarray(c, float)); n = len(c); h = np.broadcast_to(np.asarray(h, float), (n, 3)); a = np.radians(np.broadcast_to(yaw, n)); x = np.stack([np.cos(a), np.sin(a), 0*a], 1); y = np.stack([-np.sin(a), np.cos(a), 0*a], 1); z = np.broadcast_to([0, 0, 1.], (n, 3)); X, Y, Z = x*h[:, :1], y*h[:, 1:2], z*h[:, 2:3]
        F = [(X, Y, Z), (-X, -Y, Z), (Y, -X, Z), (-Y, X, Z), (Z, X, Y)]+([(-Z, Y, X)] if bottom else []); C = np.broadcast_to(np.asarray(C, float), (n, 3))
        s.q(m, np.concatenate([np.stack([c+o-u-v, c+o+u-v, c+o+u+v, c+o-u+v], 1) for o, u, v in F]), np.tile(C, (len(F), 1)))
    def wall(s, m, p, z0, z1, C=(1, 1, 1), uv=None, q=None, off=(0, 0)):
        """vertical (or leaning, q = polygon at the top) wall round polygon p (n,2) counter-clockwise. uv = (metres per u, metres per v)"""
        p = np.asarray(p, float); q = p if q is None else np.asarray(q, float); a, b = np.roll(p, 0, 0), np.roll(p, -1, 0); c, d = np.roll(q, -1, 0), q; z = lambda e, k: np.c_[e, np.full(len(e), k)]; Q = np.stack([z(a, z0), z(b, z0), z(c, z1), z(d, z1)], 1); U = None
        if uv is not None: l = np.linalg.norm(b-a, axis=1); L = np.r_[0, np.cumsum(l)]; u0, u1 = L[:-1]/uv[0]+off[0], L[1:]/uv[0]+off[0]; v0, v1 = z0/uv[1]+off[1], z1/uv[1]+off[1]; o = np.ones(len(a)); U = np.stack([np.stack([u0, o*v0], 1), np.stack([u1, o*v0], 1), np.stack([u1, o*v1], 1), np.stack([u0, o*v1], 1)], 1)
        s.q(m, Q, C, U)
    def cap(s, m, p, z, C=(1, 1, 1)): p = np.asarray(p, float); n = len(p); P = np.c_[np.vstack([p.mean(0), p]), np.full(n+1, z)]; s._a(m, P, np.stack([np.zeros(n, int), np.arange(n)+1, (np.arange(n)+1) % n+1], 1), np.tile([0, 0, 1.], (n+1, 1)), C, None)
    def ring(s, m, i, o, z0, z1, C=(1, 1, 1), bottom=True, inner=False):
        """flat ring between polygons i (inner) and o (outer): slab edge, parapet, balcony"""
        i, o = np.asarray(i, float), np.asarray(o, float); s.wall(m, o, z0, z1, C); z = lambda e, k: np.c_[e, np.full(len(e), k)]; r = lambda e: np.roll(e, -1, 0); s.q(m, np.stack([z(o, z1), z(r(o), z1), z(r(i), z1), z(i, z1)], 1), C)
        if bottom: s.q(m, np.stack([z(o, z0), z(i, z0), z(r(i), z0), z(r(o), z0)], 1), C)
        if inner: s.wall(m, i[::-1], z0, z1, C)
    def fins(s, m, p, z0, z1, bay, w, out, C=(1, 1, 1), ends=True, q=None):
        """upright fins on the walls of polygon p, about every `bay` metres, w wide, standing `out` proud"""
        p = np.asarray(p, float); q = p if q is None else np.asarray(q, float); A = []
        for i in range(len(p)):
            a, b, c, d = p[i], p[(i+1) % len(p)], q[i], q[(i+1) % len(p)]; l = np.linalg.norm(b-a); n = max(int(round(l/bay)), 1); f = np.linspace(0, 1, n+1); f = f if ends else f[1:-1]; f = f[:-1] if len(p) > 8 else f
            for k in f: t = (b-a)/l; k0 = min(max(k, w/2/l), 1-w/2/l); A.append(np.r_[a+(b-a)*k0, c+(d-c)*k0, t, t[1], -t[0]])
        A = np.array(A); g0 = np.c_[A[:, :2], np.full(len(A), z0)]; g1 = np.c_[A[:, 2:4], np.full(len(A), z1)]; t = np.c_[A[:, 4:6], 0*A[:, 0]]*w/2; o = np.c_[A[:, 6:8], 0*A[:, 0]]*out; e = o*.0
        s.q(m, np.concatenate([np.stack([g0+o-t, g0+o+t, g1+o+t, g1+o-t], 1), np.stack([g0+o+t, g0+e+t, g1+e+t, g1+o+t], 1), np.stack([g0+e-t, g0+o-t, g1+o-t, g1+e-t], 1)]), C)
    def bar(s, m, a, b, r, C=(1, 1, 1)):
        """square struts between points a and b (n,3)"""
        a, b = np.atleast_2d(np.asarray(a, float)), np.atleast_2d(np.asarray(b, float)); t = b-a; t /= np.linalg.norm(t, axis=1, keepdims=True); u = np.cross(t, [0, 0, 1.]); k = np.linalg.norm(u, axis=1) < 1e-3; u[k] = [1, 0, 0]; u /= np.linalg.norm(u, axis=1, keepdims=True); v = np.cross(u, t)*r; u = u*r
        s.q(m, np.concatenate([np.stack([a+p-q, a+p+q, b+p+q, b+p-q], 1) for p, q in ((u, -v), (v, u), (-u, v), (-v, -u))]), C)
def rect(cx, cy, w, d, yaw=0.): a = math.radians(yaw); P = np.array([[-w, -d], [w, -d], [w, d], [-w, d]])/2; return P @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])+[cx, cy]
def rrect(w, d, r, seg=4, c=(0, 0), yaw=0.):
    P = []
    for k, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))): a = np.linspace(k*90, k*90+90, seg+1)*math.pi/180; P.append(np.c_[x*(w/2-r)+r*np.cos(a), y*(d/2-r)+r*np.sin(a)])
    P = np.vstack(P); a = math.radians(yaw); return P @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])+c
def ell(rx, ry, n=32, c=(0, 0)): a = np.arange(n)*2*math.pi/n; return np.c_[rx*np.cos(a), ry*np.sin(a)]+c
def rot(p, deg): a = math.radians(deg); return np.asarray(p) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
def off(p, d):
    """polygon pushed outward by d (number or per corner)"""
    p = np.asarray(p, float); e = np.roll(p, -1, 0)-p; n = np.stack([e[:, 1], -e[:, 0]], 1); n /= np.linalg.norm(n, axis=1, keepdims=True); m = n+np.roll(n, 1, 0); m /= np.maximum((m*n).sum(1, keepdims=True), .3); return p+m*np.reshape(np.broadcast_to(d, len(p)), (-1, 1))
# ---------------------------------------------------------------- facades. glass sits back, the building's bones stand in front of it
def facade(b, p, z0, nf, fh, kind, col, r, col2=None, bay=3.2, glass=None):
    z1 = z0+nf*fh; o = tuple(r.integers(0, 8, 2)/8); g = glass or ('gb' if kind in ('balcony', 'frame', 'loggia') else 'ga'); b.wall(g, p, z0, z1, (1, 1, 1), (bay*8, fh*8), off=(o[0], o[1]-z0/(fh*8))); col2 = col if col2 is None else col2
    zz = z0+np.arange(nf+1)*fh
    if kind == 'frame':       # solid wall with deep window openings
        for z in zz: b.ring('matte', p, off(p, .42), max(z-.55, z0), min(z+.5, z1+.4), col)
        b.fins('matte', p, z0, z1, bay, .9, .40, col)
    elif kind == 'balcony':   # every floor steps out as a balcony with a glass rail, timber screens between flats
        w = r.uniform(1.3, 1.8)
        for z in zz[1:]: b.ring('satin', p, off(p, w), z-.30, z, col)
        for z in zz[1:-1]: b.wall('rail', off(p, w-.06), z, z+1.05, (.75, .80, .80))
        b.fins('matte', p, z0, z1, bay*2, .22, w-.25, col2)
    elif kind == 'loggia':
        for z in zz: b.ring('satin', p, off(p, .9), max(z-.25, z0), z+.12, col)
        b.fins('matte', p, z0, z1, bay, .35, .85, col2)
    elif kind == 'glass':
        for z in zz: b.ring('satin', p, off(p, .28), max(z-.22, z0), z+.16, col)
        b.fins('metal', p, z0, z1, bay/2, .10, .30, col2)
    elif kind == 'band':      # ribbon windows between pale bands
        for z in zz: b.ring('satin', p, off(p, .35), max(z-.75, z0), min(z+.65, z1+.5), col)
        b.fins('metal', p, z0, z1, bay, .12, .18, col2)
    return z1
def flyer(b, x, y, z, yaw, col):
    """a small parked air taxi"""
    P, I = icosphere(1); Q = P*[1.1, 2.4, .8]+[0, 0, 1.2]; t = B(); t.m('satin', Q, I, C=col); t.m('rail', P*[.85, 1.2, .62]+[0, .8, 1.55], I, C=(.10, .13, .16)); t.box('satin', [[0, -.4, 1.75], [0, -2.2, 1.6]], [[3.4, .35, .07], [1.6, .25, .06]], C=col); t.box('metal', [[-3.3, -.3, 1.8], [3.3, -.3, 1.8], [-1.9, .9, 1.8], [1.9, .9, 1.8]], [.18, .9, .14], C=(.15, .16, .17)); a = math.radians(yaw); M = np.eye(4); M[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]; M[:3, 3] = (x, y, z); b.add(t, M)
def pad(b, x, y, z, r, col=(.90, .55, .12), craft=None, yaw=0.):
    c = ell(r, r, 24, (x, y)); b.ring('matte', c*.0+[x, y], c, z-.5, z+.35, (.46, .47, .48), bottom=False); b.ring('matte', ell(r*.84, r*.84, 24, (x, y)), ell(r*.92, r*.92, 24, (x, y)), z+.3, z+.37, col, bottom=False); b.box('matte', [[x, y, z+.34]]*2, [[r*.42, r*.07, .04], [r*.07, r*.42, .04]], yaw, (.92, .92, .90)); a = np.arange(8)*math.pi/4; b.box('metal', np.c_[x+r*np.cos(a), y+r*np.sin(a), 0*a+z+.6], [.12, .12, .35], C=(.8, .8, .8))
    if craft is not None: flyer(b, x, y, z+.1, yaw, craft)
def roof(b, p, z, r, kind, col=ROOF):
    """a lived-in roof on polygon p: parapet, plants, solar panels, machines"""
    p = np.asarray(p, float); c = p.mean(0); e0 = p[1]-p[0]; k = np.argmax([np.linalg.norm(p[(i+1) % len(p)]-p[i]) for i in range(len(p))]); e = p[(k+1) % len(p)]-p[k]; u = e/np.linalg.norm(e); v = np.array([-u[1], u[0]]); q = (p-c); L = np.abs(q @ u).max(); W = np.abs(q @ v).max(); yaw = math.degrees(math.atan2(u[1], u[0]))
    if len(p) > 18: L *= .72; W *= .72
    b.ring('matte', off(p, -.35), off(p, .1), z-.1, z+1.0, col*1.08 if np.ndim(col) else col, bottom=False, inner=True); b.cap('green' if kind == 'garden' else 'matte', p, z+.05, (1, 1, 1) if kind == 'garden' else col)
    P = lambda a, o, h: np.r_[c+u*a+v*o, h]; T = lambda A: np.array([P(*x) for x in A])
    if kind == 'solar':
        n = max(int((W*2-2.4)/2.6), 1); m = max(int((L*2-8)/6.4), 1); X, Y = np.meshgrid((np.arange(m)-(m-1)/2)*6.4+2.5, (np.arange(n)-(n-1)/2)*2.6); C = T(np.c_[X.ravel(), Y.ravel(), 0*X.ravel()+z+.75]); C = C[r.random(len(C)) < .95]; t = .32; U3, V3 = np.r_[u, 0]*2.9, np.r_[v*math.cos(t), math.sin(t)]*1.0; b.q('solar', np.stack([C-U3-V3, C+U3-V3, C+U3+V3, C-U3+V3], 1), UV=np.tile([[0, 0], [1.45, 0], [1.45, .5], [0, .5]], (len(C), 1, 1))); b.box('matte', P(-L+3, 0, z+1.5), [1.8, min(W*.5, 3), 1.5], yaw, WHITE*.85)
    elif kind == 'garden':
        n = int(L*W/9)+3; X = r.uniform(-.85, .85, (n, 2))*[L, W]
        for x in X: bush(b, *P(x[0], x[1], z), r.uniform(.6, 1.5), r)
        b.box('matte', P(0, 0, z+.08), [L*.9, .8, .06], yaw, TIMB*1.1); b.box('matte', P(L*.45, 0, z+.09), [2.6, W*.7, .06], yaw, TIMB*1.1); b.box('matte', P(-L*.55, W*.2, z+1.5), [2.2, 1.8, 1.5], yaw, WHITE*.9); b.bar('matte', T([(L*.45-2, o, z+2.7) for o in np.linspace(-W*.6, W*.6, 7)]), T([(L*.45+2, o, z+2.7) for o in np.linspace(-W*.6, W*.6, 7)]), .07, TIMB); b.bar('matte', T([(L*.45+s, o, z) for s in (-1.8, 1.8) for o in (-W*.6, W*.6)]), T([(L*.45+s, o, z+2.7) for s in (-1.8, 1.8) for o in (-W*.6, W*.6)]), .08, TIMB)
    elif kind == 'pad': R = min(W*.85, 9.); pad(b, *(c+u*(L-R-1)), z+1.2, R, craft=[WHITE, (.75, .22, .12), (.15, .42, .45)][r.integers(3)] if r.random() < .75 else None, yaw=r.uniform(0, 360)); b.box('matte', P(-L*.5, 0, z+1.6), [min(L*.3, 4), W*.5, 1.6], yaw, WHITE*.9)
    if kind in ('tech', 'pad'):
        n = 5; X = r.uniform(-.75, .1, (n, 2))*[L, 1]; X[:, 1] = r.uniform(-.7, .7, n)*W; b.box('metal', T(np.c_[X, np.full(n, z+.9)]), np.c_[r.uniform(.8, 2.2, n), r.uniform(.8, 1.4, n), r.uniform(.6, .9, n)], yaw, (.72, .73, .74)); b.box('matte', P(L*.3, 0, z+1.8), [2.6, min(3., W*.6), 1.8], yaw, col*1.1)
# ---------------------------------------------------------------- plants
_BL = None
def _blobs():
    global _BL
    if _BL is None:
        _BL = []
        for k in range(5): P, I = icosphere(1); P = P*(1+.55*fbm(P*1.4, 3, seed=k+1.))[:, None]; _BL.append((P, I))
    return _BL
def blob(b, c, s, r, col, leaves=0):
    P, I = _blobs()[r.integers(5)]; a = r.uniform(0, 6.28); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); X = P @ R.T; N = smooth_normals(X, I); s = np.asarray(s, float)*np.ones(3); C = np.clip(np.asarray(col)*(.62+.45*(X[:, 2:3]*.5+.5))*(1+.25*r.uniform(-1, 1, (len(X), 1))), 0, 1); b._a('leaf', X*s+c, I, N, C, None)
    if leaves:       # sprays of foliage that break the outline
        d = r.normal(size=(leaves, 3)); d[:, 2] = np.abs(d[:, 2])*.9-.25; d /= np.linalg.norm(d, axis=1, keepdims=True); ce = d*s*r.uniform(.92, 1.22, (leaves, 1))+c; t = np.cross(d, r.normal(size=(leaves, 3))); t /= np.linalg.norm(t, axis=1, keepdims=True); w = np.cross(d, t); k = s.mean()*r.uniform(.16, .34, (leaves, 1))*(1 if leaves < 45 else .68); tilt = d*r.uniform(-.8, .8, (leaves, 1)); A = np.stack([ce-t*k, ce+t*k*.8+w*k*.3, ce+(w+tilt)*k*1.2], 1).reshape(-1, 3); nn = np.repeat(d*.8+r.normal(size=(leaves, 3))*.35+[0, 0, .2], 3, 0); nn /= np.linalg.norm(nn, axis=1, keepdims=True); b._a('leaf', A, np.arange(3*leaves).reshape(-1, 3), nn, np.clip(np.repeat(np.asarray(col)*r.uniform(.75, 1.35, (leaves, 1)), 3, 0), 0, 1), None)
GREENS = np.array([(.27, .37, .16), (.32, .41, .18), (.22, .33, .17), (.37, .44, .21), (.29, .36, .15), (.41, .45, .19)])
def bush(b, x, y, z, s, r, col=None): blob(b, (x, y, z+s*.45), (s, s, s*.7), r, GREENS[r.integers(6)] if col is None else col, 8)
def tree(b, x, y, z, h, r, lod=0, fine=1.):
    col = GREENS[r.integers(6)]*r.uniform(.8, 1.1) if r.random() > .012 else np.array([(.62, .36, .14), (.70, .52, .56)][r.integers(2)]); R = h*r.uniform(.30, .40)
    if lod: blob(b, (x, y, z+h*.55), (R*1.1, R*1.1, h*.42), r, col, 0); return
    a = np.arange(5)*2*math.pi/5; w = .022*h; p = np.c_[np.cos(a), np.sin(a)]*w+[x, y]; b.wall('matte', p, z, z+h*.45, (.30, .24, .18)); n = 3; t = r.uniform(0, 6.28); blob(b, (x, y, z+h*.70), (R*.85, R*.85, h*.29), r, col*1.05, int(40*fine))
    for i in range(n): k = t+i*2.1+r.uniform(-.3, .3); blob(b, (x+R*.55*math.cos(k), y+R*.55*math.sin(k), z+h*r.uniform(.45, .60)), (R*.62, R*.62, h*.20), r, col*r.uniform(.85, 1.1), int(24*fine))
def person(b, x, y, z, r): c = [(.15, .17, .22), (.75, .72, .68), (.55, .20, .14), (.20, .34, .45), (.80, .62, .30), (.88, .88, .88)][r.integers(6)]; a = r.uniform(0, 360); b.box('matte', [(x, y, z+.45), (x, y, z+1.15), (x, y, z+1.62)], [(.16, .12, .45), (.23, .14, .30), (.10, .11, .13)], a, [(.16, .17, .22), c, (.45, .32, .24)])

def sprout(b, x, y, z, h, R):
    """a tall white tree of steel: ribs that open into a crown of solar leaves, climbing plants on its stem"""
    r = np.random.default_rng(3); t = np.linspace(0, 1, 12); q = 1.5+.5*(1-t)**2+(R-1.5)*t**5; n = 14; a = np.arange(n)*2*math.pi/n; P = np.stack([np.stack([x+q*math.cos(k), y+q*math.sin(k), z+h*t], 1) for k in a]); b.bar('satin', P[:, :-1].reshape(-1, 3), P[:, 1:].reshape(-1, 3), .17, WHITE)
    for i in (2, 4, 6, 8, 9, 10, 11): b.bar('satin', P[:, i], np.roll(P[:, i], -1, 0), .12, WHITE)
    u, v = a-.17, a+.17; c = lambda s, rr, dz: np.c_[x+rr*np.cos(s), y+rr*np.sin(s), 0*s+z+h+dz]; b.q('solar', np.stack([c(u, R*.35, -.9), c(u-.02, R*1.12, .6), c(v+.02, R*1.12, .6), c(v, R*.35, -.9)], 1), UV=np.tile([[0, 0], [0, 1.5], [.7, 1.5], [.7, 0]], (n, 1, 1))); b.wall('green', ell(1.35, 1.35, 10, (x, y)), z, z+h*.72)
    for _ in range(26): k, f = r.uniform(0, 6.28), r.uniform(.02, .7); blob(b, (x+1.6*math.cos(k), y+1.6*math.sin(k), z+h*f), r.uniform(.7, 1.3), r, GREENS[r.integers(6)])
