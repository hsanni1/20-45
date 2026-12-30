"""People for the part `folk`: bones, flesh made of round cones and ellipsoids, clothes from a small cloth solver, hair.
Build time only (numba). Nothing in here runs while the film renders. Figure space: x = its right, y = where it looks, z up, metres."""
import numpy as np, math
from numba import njit, prange
A = lambda *a: np.array(a, float)
NQ = 24     # one row per shape: 0 type(0 cone 1 ellipsoid 2 skirt) 1:4 a 4:7 b|radii 7 r1 8 r2 9 k 10 op 11:20 R(world->local) 20 bound radius 21:24 bound centre
# ------------------------------------------------------------------ implicit shapes
@njit(cache=True, fastmath=True)
def _one(px, py, pz, q):
    if q[0] == 0:
        ax, ay, az = q[1], q[2], q[3]; bx, by, bz = q[4]-ax, q[5]-ay, q[6]-az; r1, r2 = q[7], q[8]; px -= ax; py -= ay; pz -= az; l2 = bx*bx+by*by+bz*bz
        if l2 < 1e-9: return math.sqrt(px*px+py*py+pz*pz)-max(r1, r2)
        rr = r1-r2; a2 = l2-rr*rr; il2 = 1/l2
        if a2 <= 0: return min(math.sqrt(px*px+py*py+pz*pz)-r1, math.sqrt((px-bx)**2+(py-by)**2+(pz-bz)**2)-r2)
        y = px*bx+py*by+pz*bz; z = y-l2; cx = px*l2-bx*y; cy = py*l2-by*y; cz = pz*l2-bz*y; x2 = cx*cx+cy*cy+cz*cz; y2 = y*y*l2; z2 = z*z*l2; k = (1. if rr > 0 else -1.)*rr*rr*x2
        if (1. if z > 0 else -1.)*a2*z2 > k: return math.sqrt(x2+z2)*il2-r2
        if (1. if y > 0 else -1.)*a2*y2 < k: return math.sqrt(x2+y2)*il2-r1
        return (math.sqrt(x2*a2*il2)+y*rr)*il2-r1
    px -= q[1]; py -= q[2]; pz -= q[3]; x = q[11]*px+q[12]*py+q[13]*pz; y = q[14]*px+q[15]*py+q[16]*pz; z = q[17]*px+q[18]*py+q[19]*pz
    if q[0] == 1:
        a, b, c = x/q[4], y/q[5], z/q[6]; k0 = math.sqrt(a*a+b*b+c*c); a /= q[4]; b /= q[5]; c /= q[6]; k1 = math.sqrt(a*a+b*b+c*c)
        return k0*(k0-1)/k1 if k1 > 1e-9 else -min(q[4], min(q[5], q[6]))
    # 2: skirt. solid frustum hanging from its origin: radius q4 at z=0 to q5 at z=-q6, depth/width ratio q7, bulge q8
    h = q[6]; t = min(max(-z/h, 0.), 1.); R = q[4]+(q[5]-q[4])*(t**q[8]); r = math.sqrt(x*x+(y/q[7])**2); s = (q[5]-q[4])/h; return max((r-R)/math.sqrt(1+s*s)*min(1., .5+.5*q[7]), max(z, -h-z))
@njit(cache=True, fastmath=True)
def sdf1(px, py, pz, Q):
    d = 1e3
    for i in range(Q.shape[0]):
        q = Q[i]; k = q[9]; lb = math.sqrt((px-q[21])**2+(py-q[22])**2+(pz-q[23])**2)-q[20]
        if q[10] == 0:
            if lb > d+k: continue
            e = _one(px, py, pz, q); h = max(k-abs(d-e), 0.)/k; d = min(d, e)-h*h*k*.25
        else:
            if lb > k-d: continue
            e = -_one(px, py, pz, q); h = max(k-abs(d-e), 0.)/k; d = max(d, e)+h*h*k*.25
    return d
@njit(cache=True, fastmath=True, parallel=True)
def sdf(P, Q):
    o = np.empty(len(P))
    for i in prange(len(P)): o[i] = sdf1(P[i, 0], P[i, 1], P[i, 2], Q)
    return o
@njit(cache=True, fastmath=True)
def _grad(x, y, z, Q, e): gx = sdf1(x+e, y, z, Q)-sdf1(x-e, y, z, Q); gy = sdf1(x, y+e, z, Q)-sdf1(x, y-e, z, Q); gz = sdf1(x, y, z+e, Q)-sdf1(x, y, z-e, Q); l = math.sqrt(gx*gx+gy*gy+gz*gz)+1e-12; return gx/l, gy/l, gz/l
@njit(cache=True, fastmath=True, parallel=True)
def grad(P, Q, e=.0007):
    o = np.empty((len(P), 3))
    for i in prange(len(P)): o[i, 0], o[i, 1], o[i, 2] = _grad(P[i, 0], P[i, 1], P[i, 2], Q, e)
    return o
@njit(cache=True, fastmath=True, parallel=True)
def project(P, Q, off, lim, it):
    """slide points onto the skin at distance off, at most lim metres away"""
    o = P.copy()
    for i in prange(len(P)):
        x, y, z = P[i, 0], P[i, 1], P[i, 2]
        for _ in range(it):
            d = sdf1(x, y, z, Q)-off
            if abs(d) < 1e-5 or abs(d) > lim: break
            a, b, c = _grad(x, y, z, Q, .0007); x -= a*d; y -= b*d; z -= c*d
        o[i, 0] = x; o[i, 1] = y; o[i, 2] = z
    return o
@njit(cache=True, fastmath=True, parallel=True)
def _grid(o, h, nx, ny, nz, Q):
    D = np.empty((nx, ny, nz), np.float32)
    for i in prange(nx):
        for j in range(ny):
            k = 0
            while k < nz:
                d = sdf1(o[0]+i*h, o[1]+j*h, o[2]+k*h, Q); D[i, j, k] = d; n = int(min(abs(d)*.8/h-1.5, 40.))       # skip through empty space
                for m in range(n):
                    k += 1
                    if k >= nz: break
                    D[i, j, k] = d
                k += 1
    return D
def nets(Q, h, pad=2, relax=8, lo=None, hi=None, off=0.):
    """closed quad mesh of the surface sdf = off, even cells of size h"""
    if lo is None: u = Q[Q[:, 10] == 0]; lo = (u[:, 21:24]-u[:, 20:21]).min(0); hi = (u[:, 21:24]+u[:, 20:21]).max(0)
    lo = np.asarray(lo, float)-pad*h-off; n = np.ceil((np.asarray(hi, float)+pad*h+off-lo)/h).astype(int)+1; D = _grid(lo, h, n[0], n[1], n[2], Q)-off; s = D < 0; c = sum(s[a:n[0]-1+a, b:n[1]-1+b, e:n[2]-1+e].astype(np.int8) for a in (0, 1) for b in (0, 1) for e in (0, 1)); act = (c > 0) & (c < 8); I = np.argwhere(act); idx = np.full(act.shape, -1); idx[act] = np.arange(len(I)); K = [(a, b, e) for a in (0, 1) for b in (0, 1) for e in (0, 1)]; V = [D[I[:, 0]+a, I[:, 1]+b, I[:, 2]+e] for a, b, e in K]; acc = np.zeros((len(I), 3)); cnt = np.zeros(len(I))
    for p in range(8):
        for q in range(p+1, 8):
            if sum(abs(np.subtract(K[p], K[q]))) != 1: continue
            m = (V[p] < 0) != (V[q] < 0); t = V[p][m]/(V[p][m]-V[q][m]); acc[m] += np.array(K[p])+t[:, None]*np.subtract(K[q], K[p]); cnt[m] += 1
    P = lo+h*(I+acc/np.maximum(cnt, 1)[:, None]); F = []
    for ax in range(3):
        b, c = (ax+1) % 3, (ax+2) % 3; sl = [slice(None)]*3; s0 = [slice(None)]*3; s1 = [slice(None)]*3; s0[ax] = slice(0, -1); s1[ax] = slice(1, None); ch = s[tuple(s0)] != s[tuple(s1)]; g = np.argwhere(ch); g = g[(g[:, b] > 0) & (g[:, c] > 0) & (g[:, b] < n[b]-1) & (g[:, c] < n[c]-1)]; eb = np.eye(3, dtype=int)[b]; ec = np.eye(3, dtype=int)[c]; w = [idx[tuple((g-x).T)] for x in (0*eb, eb, eb+ec, ec)]; f = np.stack(w, 1); fl = s[tuple(g.T)]; f[~fl] = f[~fl][:, ::-1]; F.append(f)
    F = np.concatenate(F); F = F[(F >= 0).all(1)]; e = quad_edges(F); dg = np.bincount(e.ravel(), minlength=len(P)).astype(float)
    for _ in range(relax):
        m = np.stack([np.bincount(e[:, 0], P[e[:, 1], k], len(P))+np.bincount(e[:, 1], P[e[:, 0], k], len(P)) for k in range(3)], 1)/np.maximum(dg, 1)[:, None]; P = project(P+(m-P)*.6, Q, off, 3*h, 2)
    return P, F
def quad_edges(F): e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]), 1); return np.unique(e, axis=0)
def tris(P, F):
    """quads -> triangles over the shorter diagonal"""
    a = np.linalg.norm(P[F[:, 0]]-P[F[:, 2]], axis=1) <= np.linalg.norm(P[F[:, 1]]-P[F[:, 3]], axis=1); return np.concatenate([np.where(a[:, None], F[:, [0, 1, 2]], F[:, [0, 1, 3]]), np.where(a[:, None], F[:, [0, 2, 3]], F[:, [1, 2, 3]])])
def normals(P, T):
    n = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); N = np.stack([sum(np.bincount(T[:, k], n[:, a], len(P)) for k in range(3)) for a in range(3)], 1); return N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
def compact(P, F, *more):
    u, i = np.unique(F, return_inverse=True); return (P[u], i.reshape(F.shape))+tuple(None if m is None else m[u] for m in more)
# ------------------------------------------------------------------ small maths
def unit(v): v = np.asarray(v, float); return v/max(np.linalg.norm(v), 1e-12)
def rx(a): a = math.radians(a); c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a): a = math.radians(a); c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a): a = math.radians(a); c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def eul(p): """(forward, to its right, turn left) in degrees"""; return rz(p[2]) @ ry(p[1]) @ rx(-p[0])
def frame(o, d, ref):
    c = unit(d); b = np.asarray(ref, float); b = b-c*(b @ c)
    if np.linalg.norm(b) < 1e-6: b = np.cross(c, [1., 0, 0]) if abs(c[0]) < .9 else np.cross(c, [0, 1., 0])
    b = unit(b); M = np.eye(4); M[:3, 0] = np.cross(b, c); M[:3, 1] = b; M[:3, 2] = c; M[:3, 3] = o; return M
def rigid(o, R): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = o; return M
def ik(S, W, l1, l2, pole):
    d = np.asarray(W, float)-S; D = np.linalg.norm(d); L = min(max(D, abs(l1-l2)*1.02+1e-4), (l1+l2)*.9985); u = d/max(D, 1e-9); W = S+u*L; a = (l1*l1-l2*l2+L*L)/(2*L); h = math.sqrt(max(l1*l1-a*a, 0)); p = np.asarray(pole, float); p = p-u*(p @ u); p = unit(p) if np.linalg.norm(p) > 1e-5 else unit(np.cross(u, [1, .3, .2])); return S+u*a+p*h, W, p
BONES = ['pelvis', 'lumbar', 'chest', 'neck', 'head']+[b+s for s in 'RL' for b in ('uarm', 'farm', 'farmT', 'hand', 'f1', 'f2', 'f3', 'f4', 'g1', 'g2', 'g3', 'g4', 'th', 'thd', 'thigh', 'shank', 'foot')]
BI = {b: i for i, b in enumerate(BONES)}
ARM = {s: [BI[b+s] for b in ('uarm', 'farm', 'farmT', 'hand', 'f1', 'f2', 'f3', 'f4', 'g1', 'g2', 'g3', 'g4', 'th', 'thd')] for s in 'RL'}; LEG = {s: [BI[b+s] for b in ('thigh', 'shank', 'foot')] for s in 'RL'}
class Mouth:
    """lips along a curve. x -1..1 from corner to corner. smile 0..1, open 0..1"""
    def __init__(s, fc, cz): s.s = fc.get('smile', .3); s.o = fc.get('open', 0.)*.0062; s.lp = fc.get('lips', 1.)*.88; s.cz = cz; s.xc = (.0222+.0062*s.s)*(.5+.5*cz)*fc.get('mouth', 1.); s.z0 = -.0612*cz
    def y(s, X): return .0912+.0012*s.lp-15.5*X*X
    def z(s, x): return s.z0+(.0068*s.s-.0012)*abs(x)**1.7
    def lip(s, x, up):
        X = x*s.xc; k = 1-abs(x)**2.2; bow = 1-.16*math.exp(-(x/.16)**2) if up else 1.; r = (.0040 if up else .0050)*s.lp**.8*(.32+.68*k)*bow; z = s.z(x)+((.42*s.o*k+r*.80) if up else -(1.0*s.o*k+r*.80)); return np.array([X, s.y(X)-r*.62-(0 if up else .0012*k), z]), r
    def gap(s, x): X = x*s.xc; k = max(1-x*x, 0); r = .0006+.70*s.o*k**.6; return np.array([X, s.y(X)-.0005, s.z(x)-.28*s.o*k]), r
class Body:
    """child: 0 adult .. 1 six years old (proportions). fem 0..1, wt girth, face: small overrides"""
    def __init__(s, H=1.72, child=0., fem=0., wt=1., fingers=True, belly=0., face=None, neck=1., seed=0):
        s.H = H; s.ch = c = child; s.fem = fem; s.wt = wt; s.fingers = fingers; s.seed = seed; z = lambda a, b: (a*(1-c)+b*c)*H; k = H/1.72; g = k*wt; s.k = k; s.g = g; q = np.random.default_rng(seed)
        s.hh = z(.131, .168); s.hs = hs = s.hh/.230; J = s.J = {}; J['pelvis'] = A(0, 0, z(.530, .487)); J['lumbar'] = A(0, -.004*H, z(.580, .537)); J['chest'] = A(0, -.010*H, z(.680, .632)); J['neck'] = A(0, -.014*H, z(.832, .795)); s.HC = A(0, .010*H, H-.118*hs); J['head'] = s.HC+hs*A(0, -.022, -.060)
        s.L1, s.L2, s.LH = z(.172, .160), z(.150, .138), z(.106, .098); sx = z(.1035, .095)*(1-.09*fem)*(.6+.4*wt); hx = z(.052, .048)*(1+.05*fem); a = math.radians(42)
        for n, m in (('R', 1), ('L', -1)):
            d = A(m*math.sin(a), 0, -math.cos(a)); J['uarm'+n] = A(m*sx, -.008*H, z(.812, .776)); J['farm'+n] = J['uarm'+n]+s.L1*d; J['hand'+n] = J['farm'+n]+s.L2*unit(d+A(0, .12, 0)); J['thigh'+n] = A(m*hx, 0, z(.518, .476)); J['shank'+n] = A(m*(hx+.012*H), .010*H, z(.285, .262)); J['foot'+n] = A(m*(hx+.020*H), -.008*H, .042*H)
        s.T1 = np.linalg.norm(J['shankR']-J['thighR']); s.T2 = np.linalg.norm(J['footR']-J['shankR']); s.pr = []; s.rest = s.solve(None); s.iR = {b: np.linalg.inv(M) for b, M in s.rest.items()}; s._flesh(belly, face or {}); s.Q0 = s.shapes(None)
    # --- shapes, given in the rest pose
    def cone(s, bone, a, b, r1, r2=None, k=.02, op=0, tag=''): s.pr.append((BI[bone], 0, np.asarray(a, float), np.asarray(b, float), r1, r1 if r2 is None else r2, k, op, np.eye(3), tag))
    def ell(s, bone, c, r, k=.02, R=None, op=0, tag=''): s.pr.append((BI[bone], 1, np.asarray(c, float), np.asarray(r, float)*1., 0., 0., k, op, np.eye(3) if R is None else np.asarray(R, float), tag))
    def _flesh(s, belly, fc):
        H, k, g, J, f, c = s.H, s.k, s.g, s.J, s.fem, s.ch; K = lambda x: x*k; p, l, t = J['pelvis'], J['lumbar'], J['chest']; ov = s.ov = {}
        s.ell('pelvis', p+A(0, -.006*k, .012*k), (g*(.150+.014*f), g*.106, k*.098), K(.05)); s.ell('lumbar', l+A(0, .000, .045*k), (g*(.132-.014*f), g*.094, k*.115), K(.06)); s.ell('lumbar', l+A(0, .040*k, .005*k), (g*(.100+.02*belly), g*(.066+.07*belly+.012*c), k*.095), K(.05))
        s.ell('chest', t+A(0, .004*k, .080*k), (g*(.146-.010*f), g*.107, k*.160), K(.06)); s.ell('chest', t+A(0, .018*k, .150*k), (g*(.132-.012*f), g*.082, k*.085), K(.05)); sh = J['uarmR']; y = sh[1]; zc = sh[2]
        s.cone('chest', (-sh[0]*.80, y-.006*k, zc-.004*k), (sh[0]*.80, y-.006*k, zc-.004*k), g*.050, None, K(.05))
        for m, n in ((1, 'R'), (-1, 'L')):
            s.cone('chest', A(0, -.020*k, J['neck'][2]+.018*k), A(m*sh[0]*.78, y-.010*k, zc+.008*k), g*.034, g*.024, K(.040)); s.ell('chest', t+A(m*.064*k, -.066*g, .125*k), (g*.060, g*.036, k*.085), K(.045)); s.ell('pelvis', p+A(m*.068*g, -.056*g, -.040*k), (g*(.080+.006*f), g*(.074+.012*f), k*.080), K(.04))
            if f > .3 and c < .5: s.ell('chest', t+A(m*.064*k, .088*g, .085*k), (g*.056, g*.050, k*.052), K(.03))
        N, HC, hs = J['neck'], s.HC, s.hs; jf = max(f, .5*c); nr = (.054-.009*f)*(1-c)+.047*c; s.cone('neck', N+A(0, -.004*k, -.030*k), HC+hs*A(0, -.012, -.055), nr*g*1.08, nr*g*.98, K(.035))
        # head, in units of an adult head, hs scales it. a child has a big skull and a small round face
        h = lambda x, y, z: HC+hs*A(x, y, z); e = lambda *r: tuple(hs*x for x in r); u = hs; cz = 1-.13*c; fw = fc.get('wide', 1.)
        s.ell('head', h(0, -.014, .030), e(.0745*fw, .096, .088), .02*u); s.ell('head', h(0, .034, .030), e(.060*fw, .052, .060), .03*u); s.ell('head', h(0, .034, -.030*cz), e((.057-.0045*jf)*fw, .053, .066*cz), .03*u)
        for m in (1, -1):
            s.cone('head', h(m*(.046-.0065*jf)*fw, .006, (-.056+.004*jf)*cz), h(m*(.012-.002*jf), .066, -.094*cz), (.021-.0035*jf)*u, (.017-.0025*jf)*u, .022*u); s.ell('head', h(m*.036*fw, .057, -.030*cz), e(.023, .022, .022+.004*c), .022*u); s.cone('head', h(m*.012, .080, .016), h(m*.040, .070, .016), .0105*u, .0085*u, .013*u)
        s.ell('head', h(0, .069, -.094*cz), e(.018, .016, .015), .014*u)
        for m in (1, -1): s.ell('head', h(m*.0315, .101, -.004), e(.0175, .017, .0125), .010*u, None, 1)
        ey = fc.get('eye', 1.)
        for m in (1, -1): s.ell('head', h(m*.0312, .0735, -.0046), e(.0150, .0148, .0142), .004*u); s.ell('head', h(m*.0318, .0915, -.0060), e(.0118, .0110, .0049*ey), .0012*u, ry(m*fc.get('slant', 4)), 1)
        nl = fc.get('nose', 1.)*(1-.25*c); nw = fc.get('nosew', 1.); s.cone('head', h(0, .080, .006), h(0, .088+.017*nl, -.029*cz), .0075*u, .0100*u*nw, .010*u)
        for m in (1, -1): s.ell('head', h(m*.0115*nw, .091+.004*nl, -.0345*cz), e(.0078*nw, .0095, .0072), .006*u)
        s.mouth = mo = Mouth(fc, cz); sm_ = mo.s
        for up in (1, 0):
            q = [mo.lip(x, up) for x in np.linspace(-1, 1, 11)]
            for (a, ra), (b, rb) in zip(q[:-1], q[1:]): s.cone('head', h(*a), h(*b), ra*u, rb*u, .0032*u, 0, 'lip')
        if sm_ > .3:
            for m in (1, -1): s.ell('head', h(m*.0415*fw, .0560, -.0265*cz+.004*sm_), e(.0185, .0215, .0165), .014*u)      # cheeks lifted by the smile
        for dy in (0., -.009):
            q = [mo.gap(x) for x in np.linspace(-.93, .93, 11)] if mo.o > .001 else [(A(0, .2, 0), .001)]*2
            for (a, ra), (b, rb) in zip(q[:-1], q[1:]): s.cone('head', h(a[0], a[1]+dy, a[2]), h(b[0], b[1]+dy, b[2]), ra*u, rb*u, .0012*u, 1, 'lip')
        for m in (1, -1): s.ell('head', h(m*.0775*fw, -.006, -.010), e(.0065, .0155, .0270), .006*u, rz(m*-22) @ rx(-8)); s.ell('head', h(m*.0845*fw, .000, -.010), e(.0050, .0090, .0170), .004*u, rz(m*-22), 1)
        # arms
        for m, n in ((1, 'R'), (-1, 'L')):
            S, E, W = J['uarm'+n], J['farm'+n], J['hand'+n]; d = unit(E-S); d2 = unit(W-E); th = A(0, 1, 0); th = unit(th-d2*(th @ d2)); pn = np.cross(th, d2)*m   # palm normal
            fa = 1-.12*s.fem; s.ell('uarm'+n, S+d*.030*k+A(m*.001*k, 0, .002*k), (g*.049*fa, g*.052*fa, g*.060), K(.035)); s.cone('uarm'+n, S+d*.02*k, E, g*.0440*fa, g*.0355*fa, K(.03)); s.ell('uarm'+n, S+d*s.L1*.55+A(0, .010*k, 0), (g*.038, g*.040, s.L1*.32), K(.02), frame(S, d, th)[:3, :3])
            q = E+d2*s.L2*.26; s.cone('farm'+n, E, q, g*.0385, g*.0415, K(.018)); s.cone('farm'+n, q, E+d2*s.L2*.62, g*.0415, g*.0325, K(.012)); s.cone('farmT'+n, E+d2*s.L2*.58, W, g*.0330, g*.0262, K(.012))
            q = s.LH/.182; B = frame(W, d2, th)[:3, :3]; X = lambda a, b, cc: W+q*(pn*a+th*b+d2*cc); s.ell('hand'+n, X(.002, .002, .046), (q*.0155*wt_(s.wt), q*.0415, q*.052), q*.012, B); s.ell('hand'+n, X(.010, .022, .030), (q*.014, q*.018, q*.030), q*.010, B)
            if s.fingers:
                for i, (b0, ln, r, sp) in enumerate(((.0285, .074, .0092, .10), (.0095, .083, .0094, .02), (-.0095, .077, .0090, -.06), (-.0275, .060, .0080, -.15))):
                    a0 = X(.0, b0, .086-.004*abs(i-1)); dd = unit(d2+th*sp+pn*.10); a1 = a0+dd*q*ln*.52; a2 = a1+unit(dd+pn*.18)*q*ln*.48; s.cone('f%d%s' % (i+1, n), a0-dd*q*.012, a1, q*r*1.02, q*r*.96, q*.005); s.cone('g%d%s' % (i+1, n), a1, a2, q*r*.96, q*r*.80, q*.004); s.fing = getattr(s, 'fing', {}); s.fing.setdefault(n, []).append((i, a1, a2, q*r*.8)); s.J['f%d%s' % (i+1, n)] = a0; s.J['g%d%s' % (i+1, n)] = a1; s.ell('hand'+n, a0-pn*q*.004-dd*q*.004, (q*.0085, q*.0092, q*.0105), q*.008); s.ell('g%d%s' % (i+1, n), a1-pn*q*.0015, (q*r*1.02, q*r*1.06, q*r*1.25), q*.004); s.cone('hand'+n, a0-pn*q*.0055, X(-.0105, b0*.35, .014), q*.0032, q*.0026, q*.007)
                a0 = X(.012, .030, .022); dd = unit(d2*.72+th*.70+pn*.25); a1 = a0+dd*q*.036; a2 = a1+unit(dd+d2*.3)*q*.030; s.cone('th'+n, a0, a1, q*.0125, q*.0105, q*.008); s.cone('thd'+n, a1, a2, q*.0105, q*.0088, q*.004); s.J['th'+n] = a0; s.J['thd'+n] = a1; s.fing[n].append((4, a1, a2, q*.0088)); s.hand = getattr(s, 'hand', {}); s.hand[n] = (d2, th, pn, W)
            else: s.ell('hand'+n, X(.008, -.002, .118), (q*.0125, q*.034, q*.045), q*.012, B); s.cone('hand'+n, X(.010, .030, .030), X(.016, .056, .078), q*.012, q*.009, q*.008)
            # legs
            S, E, W = J['thigh'+n], J['shank'+n], J['foot'+n]; d = unit(W-E); s.cone('thigh'+n, S+A(m*.012*k, .006*k, -.03*k), E, g*(.083+.004*f), g*.053, K(.035)); s.ell('thigh'+n, S+(E-S)*.42+A(0, .014*k, 0), (g*.068, g*.070, s.T1*.34), K(.03)); s.ell('shank'+n, E+A(0, .012*k, .002*k), (g*.047, g*.046, g*.050), K(.015))
            s.cone('shank'+n, E, E+d*s.T2*.32+A(0, -.012*k, 0), g*.050, g*.0520, K(.018)); s.cone('shank'+n, E+d*s.T2*.32+A(0, -.012*k, 0), W+A(0, 0, .02*k), g*.0520, g*.0345, K(.018)); fl = .150*H/.258; F = lambda x, yy, zz: A(W[0]+m*x*fl, W[1]+yy*fl, zz*fl)
            s.cone('foot'+n, W+A(0, .004*k, 0), F(0, -.026, .034), g*.034, fl*.031, fl*.018); s.cone('foot'+n, F(0, .010, .058), F(.004, .118, .026), fl*.035, fl*.025, fl*.02); s.ell('foot'+n, F(.004, .128, .021), (fl*.043, fl*.045, fl*.0195), fl*.015); s.ell('foot'+n, F(.008, .050, .022), (fl*.030, fl*.060, fl*.022), fl*.02)
            for i, (x, y0, y1, r) in enumerate(((-.026, .150, .186, .0125), (-.008, .156, .188, .0095), (.007, .152, .181, .0088), (.021, .146, .172, .0082), (.033, .138, .160, .0078))): s.cone('foot'+n, F(x, y0, .017), F(x, y1, r+.001), fl*r*1.05, fl*r, fl*.005)
    # --- pose -> bone matrices (figure space)
    def stand(s, **kw):
        """default pose: relaxed, arms at the sides. every value is an array so that poses can be mixed"""
        J, k = s.J, s.k; p = dict(root=J['pelvis']-A(0, 0, .006*k), rp=A(0, 0, 0), sp=A(0, 0, 0), hd=A(0, 0, 0), uR=A(0, 0, 0), uL=A(0, 0, 0)); rch = (s.L1+s.L2)
        for n, m in (('R', 1), ('L', -1)): S = J['uarm'+n]; p['h'+n] = S+A(m*.050*k, .050*k, -rch*.975); p['e'+n] = A(m*.45, -1, -.1); p['f'+n] = J['foot'+n]*A(.92, 1, 1); p['t'+n] = A(-m*9., 0, 0); p['k'+n] = A(m*.12, 1, 0); p['c'+n] = A(.35, .1); p['d'+n] = A(0, 0, 0); p['q'+n] = A(0, 0, 0); p['x'+n] = A(0.); p['b'+n] = A(0.)
        p.update({a: np.asarray(b, float) for a, b in kw.items()}); return p
    def solve(s, p):
        J = s.J; F = {}
        if p is None:
            for b in BONES[:5]: F[b] = rigid(J[b], np.eye(3))
            for n, m in (('R', 1), ('L', -1)):
                S, E, W = J['uarm'+n], J['farm'+n], J['hand'+n]; r = A(0, 1, 0); F['uarm'+n] = frame(S, E-S, r); F['farm'+n] = frame(E, W-E, r); F['farmT'+n] = frame(E, W-E, r); F['hand'+n] = frame(W, W-E, r); S, E, W = J['thigh'+n], J['shank'+n], J['foot'+n]; F['thigh'+n] = frame(S, E-S, r); F['shank'+n] = frame(E, W-E, r); F['foot'+n] = rigid(W, np.eye(3))
                for b in ('f1', 'f2', 'f3', 'f4', 'g1', 'g2', 'g3', 'g4', 'th', 'thd'): F[b+n] = F['hand'+n]
            return F
        Rp = eul(p['rp']); o = np.asarray(p['root'], float); F['pelvis'] = rigid(o, Rp); sp, hd = np.asarray(p['sp'], float), np.asarray(p['hd'], float); Rl = Rp @ eul(.45*sp); o = o+Rp @ (J['lumbar']-J['pelvis']); F['lumbar'] = rigid(o, Rl); Rc = Rl @ eul(.55*sp); oc = o+Rl @ (J['chest']-J['lumbar']); F['chest'] = rigid(oc, Rc); Rn = Rc @ eul(.4*hd); o = oc+Rc @ (J['neck']-J['chest']); F['neck'] = rigid(o, Rn); Rh = Rn @ eul(.6*hd); o = o+Rn @ (J['head']-J['neck']); F['head'] = rigid(o, Rh)
        for n, m in (('R', 1), ('L', -1)):
            S = oc+Rc @ (J['uarm'+n]-J['chest']+p['u'+n]); E, W, q = ik(S, p['h'+n], s.L1, s.L2, p['e'+n]); r = -q; F['uarm'+n] = frame(S, E-S, r); F['farm'+n] = Ff = frame(E, W-E, r); d = unit(p['d'+n]) if np.linalg.norm(p['d'+n]) > 1e-6 else unit(W-E); d = unit(d*.999+unit(W-E)*.001); th = p['q'+n] if np.linalg.norm(p['q'+n]) > 1e-6 else r; Fh = frame(W, d, th); F['hand'+n] = Fh; tw = Fh[:3, 1]-Ff[:3, 2]*(Fh[:3, 1] @ Ff[:3, 2]); F['farmT'+n] = frame(E, W-E, unit(Ff[:3, 1])+.9*unit(tw)+1e-6)
            if s.fingers:
                cu, sprd = p['c'+n]; H0 = s.rest['hand'+n] if hasattr(s, 'rest') else None; iH = np.linalg.inv(H0); T = Fh @ iH
                for i in range(4):
                    a = 95*cu*(.78+.17*i)*(1-float(np.max(p['x'+n]))*(i == 0)); spz = sprd*(1.5-i)*14; f0, g0 = J.get('f%d%s' % (i+1, n)), J.get('g%d%s' % (i+1, n));
                    if f0 is None: continue
                    lf = lambda P: iH[:3, :3] @ P+iH[:3, 3]; R1 = ry(m*a) @ rx(-spz); M1 = rigid(lf(f0), R1) @ rigid(-lf(f0), np.eye(3)); M2 = M1 @ rigid(lf(g0), ry(m*a*.95)) @ rigid(-lf(g0), np.eye(3)); F['f%d%s' % (i+1, n)] = Fh @ M1; F['g%d%s' % (i+1, n)] = Fh @ M2
                f0, g0 = J.get('th'+n), J.get('thd'+n)
                if f0 is not None: lf = lambda P: iH[:3, :3] @ P+iH[:3, 3]; R1 = ry(m*55*cu) @ rx(38*cu-16*sprd); M1 = rigid(lf(f0), R1) @ rigid(-lf(f0), np.eye(3)); M2 = M1 @ rigid(lf(g0), ry(m*30*cu) @ rx(30*cu)) @ rigid(-lf(g0), np.eye(3)); F['th'+n] = Fh @ M1; F['thd'+n] = Fh @ M2
            for b in ('f1', 'f2', 'f3', 'f4', 'g1', 'g2', 'g3', 'g4', 'th', 'thd'): F.setdefault(b+n, Fh)
            S = np.asarray(p['root'], float)+Rp @ (J['thigh'+n]-J['pelvis']); E, W, q = ik(S, p['f'+n], s.T1, s.T2, p['k'+n]); F['thigh'+n] = frame(S, E-S, q); F['shank'+n] = frame(E, W-E, q); t = p['t'+n]; F['foot'+n] = rigid(W, rz(t[0]) @ ry(t[2]) @ rx(-t[1]))
        return F
    def mats(s, p):
        """(n_bones,4,4): rest -> pose"""
        F = s.rest if p is None else s.solve(p); return np.array([F[b] @ s.iR[b] for b in BONES])
    def shapes(s, p, only=None, ease=None, kk=None, skip=()):
        """rows for sdf(). only: bone names. ease: {bone prefix: metres} makes everything fatter (clothes)"""
        M = s.mats(p) if p is None or isinstance(p, dict) else p; o = []
        for b, ty, a, c, r1, r2, k, op, R, tag in s.pr:
            n = BONES[b]
            if only is not None and n not in only or tag in skip and tag: continue
            e = 0. if ease is None else ease.get(n, ease.get(n[:-1], ease.get('*', 0.))); T = M[b]; q = np.zeros(NQ); q[0] = ty; q[9] = max(k if kk is None else max(k, kk), 1e-4); q[10] = op; q[1:4] = T[:3, :3] @ a+T[:3, 3]
            if ty == 0: q[4:7] = T[:3, :3] @ c+T[:3, 3]; q[7] = r1+e; q[8] = r2+e; q[21:24] = (q[1:4]+q[4:7])/2; q[20] = np.linalg.norm(q[4:7]-q[1:4])/2+max(q[7], q[8])
            else: q[4:7] = c+e; q[11:20] = (T[:3, :3] @ R).T.ravel(); q[21:24] = q[1:4]; q[20] = q[4:7].max()
            o.append(q)
        return np.array(o)
def wt_(w): return .7+.3*w
def weights(P, B, only=None, s=.016):
    """skin weights from how near each bone's flesh is (rest pose). returns (n, bones)"""
    W = np.zeros((len(P), len(BONES))); D = []; bi = []
    for i, q in enumerate(B.shapes(None)):
        if q[10]: continue
        b = [x for x in B.pr][i][0]
        if only is not None and BONES[b] not in only: continue
        D.append(sdf(P, _solo(q))); bi.append(b)
    D = np.array(D); m = D.min(0); E = np.exp(-(D-m)/(s*max(B.k, .55)))
    for b, e in zip(bi, E): W[:, b] = np.maximum(W[:, b], e)
    W[W < .02] = 0; return W/W.sum(1, keepdims=True)
def _solo(q): q = q.copy(); q[9] = 1e-4; return q[None]
def skin(P, W, M):
    o = np.zeros_like(P, dtype=float)
    if len(P) == 0: return o
    for b in np.flatnonzero(W.max(0) > 0): w = W[:, b]; i = np.flatnonzero(w); o[i] += w[i, None]*(P[i] @ M[b, :3, :3].T+M[b, :3, 3])
    return o
def mix(a, b, k): return {n: a[n]*(1-k)+b[n]*k for n in a}
# ------------------------------------------------------------------ cloth
@njit(cache=True, fastmath=True)
def _cloth(x, v, w, E, L, ce, T, Qa, Qb, pin, pa, pb, soft, n, h, thick, fric, wind, drag, damp, grav, floor):
    p = x.copy(); N = np.zeros_like(x); m = len(x); cnt = np.zeros(m)
    for s in range(n):
        k = (s+1.)/n; Q = Qa*(1-k)+Qb*k; dQ = (Qb-Qa)/n/h
        if s % 4 == 0:
            N[:] = 0
            for t in range(len(T)):
                a, b, c = T[t]; ux, uy, uz = x[b, 0]-x[a, 0], x[b, 1]-x[a, 1], x[b, 2]-x[a, 2]; vx, vy, vz = x[c, 0]-x[a, 0], x[c, 1]-x[a, 1], x[c, 2]-x[a, 2]; nx, ny, nz = uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx
                for i in (a, b, c): N[i, 0] += nx; N[i, 1] += ny; N[i, 2] += nz
            for i in range(m): l = math.sqrt(N[i, 0]**2+N[i, 1]**2+N[i, 2]**2)+1e-15; N[i] /= l
        for i in range(m):
            rx, ry_, rz_ = wind[i, 0]-v[i, 0], wind[i, 1]-v[i, 1], wind[i, 2]-v[i, 2]; f = drag*(rx*N[i, 0]+ry_*N[i, 1]+rz_*N[i, 2])
            v[i, 0] += h*(f*N[i, 0]+.12*drag*rx); v[i, 1] += h*(f*N[i, 1]+.12*drag*ry_); v[i, 2] += h*(f*N[i, 2]+.12*drag*rz_-grav); q = 1-damp*h; v[i] *= q
            for c in range(3): p[i, c] = x[i, c]+h*v[i, c]
        for j in range(len(pin)):
            i = pin[j]; g = soft[j]
            for c in range(3): p[i, c] += (pa[j, c]*(1-k)+pb[j, c]*k-p[i, c])*g
        for e in range(len(E)):
            i, j = E[e, 0], E[e, 1]; dx, dy, dz = p[i, 0]-p[j, 0], p[i, 1]-p[j, 1], p[i, 2]-p[j, 2]; l = math.sqrt(dx*dx+dy*dy+dz*dz)+1e-12; wi, wj = w[i], w[j]
            if wi+wj == 0: continue
            q = -(l-L[e])/(l*(wi+wj+ce[e]/(h*h))); p[i, 0] += wi*q*dx; p[i, 1] += wi*q*dy; p[i, 2] += wi*q*dz; p[j, 0] -= wj*q*dx; p[j, 1] -= wj*q*dy; p[j, 2] -= wj*q*dz
        for i in range(m):
            if w[i] == 0: continue
            d = sdf1(p[i, 0], p[i, 1], p[i, 2], Q)-thick
            if d < 0:
                a, b, c = _grad(p[i, 0], p[i, 1], p[i, 2], Q, .001); p[i, 0] -= a*d; p[i, 1] -= b*d; p[i, 2] -= c*d
                # friction against the moving skin: velocity of the nearest shape
                bd = 1e9; bj = 0
                for r in range(Q.shape[0]):
                    e = _one(p[i, 0], p[i, 1], p[i, 2], Q[r])
                    if e < bd: bd = e; bj = r
                if Q[bj, 0] == 0:
                    ex, ey, ez = Q[bj, 4]-Q[bj, 1], Q[bj, 5]-Q[bj, 2], Q[bj, 6]-Q[bj, 3]; tt = ((p[i, 0]-Q[bj, 1])*ex+(p[i, 1]-Q[bj, 2])*ey+(p[i, 2]-Q[bj, 3])*ez)/(ex*ex+ey*ey+ez*ez+1e-12); tt = min(max(tt, 0.), 1.); ux = dQ[bj, 1]*(1-tt)+dQ[bj, 4]*tt; uy = dQ[bj, 2]*(1-tt)+dQ[bj, 5]*tt; uz = dQ[bj, 3]*(1-tt)+dQ[bj, 6]*tt
                else: ux, uy, uz = dQ[bj, 1], dQ[bj, 2], dQ[bj, 3]
                sx, sy, sz = p[i, 0]-x[i, 0]-ux*h, p[i, 1]-x[i, 1]-uy*h, p[i, 2]-x[i, 2]-uz*h; sn = sx*a+sy*b+sz*c; p[i, 0] -= fric*(sx-sn*a); p[i, 1] -= fric*(sy-sn*b); p[i, 2] -= fric*(sz-sn*c)
            if p[i, 2] < floor: p[i, 2] = floor
        for i in range(m):
            for c in range(3): v[i, c] = (p[i, c]-x[i, c])/h; x[i, c] = p[i, c]
            l = math.sqrt(v[i, 0]**2+v[i, 1]**2+v[i, 2]**2)
            if l > 6: v[i] *= 6/l
class Garment:
    """a sheet around some bones. only: bones it covers, ease: slack per bone, cuts: list of
    ('plane', point, normal) keep below, ('ball', centre, r) keep outside, ('limb', 'farmR', frac) keep before frac of that bone. extra: more sdf rows (skirts)"""
    def __init__(s, B, mat, only, ease, cuts, cell=.018, kk=.03, thick=.007, stretch=(.03, .04), pins=(), extra=None, bend=2e-4, hem=.0022, fric=.35, uv=1., mass=1., soft=.2, collar=0., name=None, seed=0):
        s.B = B; s.mat = mat; s.only = only; s.thick = thick; s.fric = fric; s.hem = hem; s.cuts = cuts; s.collar = collar; s.name = name or mat; Q = B.shapes(None, only, ease, kk); Q = Q if extra is None else np.vstack([Q, extra]); s.Qg = Q; P, F = nets(Q, cell, relax=10); W = weights(P, B, only); dom = W.argmax(1); c = s.cut(P, dom); keep = c[F].mean(1) < 0; P, F, W, c, dom = compact(P, F[keep], W, c, dom); F = biggest(F, len(P)); P, F, W, c, dom = compact(P, F, W, c, dom)
        bl = boundary(F); s.loops = loops(bl); bv = np.unique(bl)
        for _ in range(3):
            q = P[bv]; e = .002; g = np.stack([(s.cut(q+np.eye(3)[k]*e, dom[bv])-s.cut(q-np.eye(3)[k]*e, dom[bv]))/(2*e) for k in range(3)], 1); n = grad(q, Q); g = g-n*np.sum(g*n, 1, keepdims=True); cc = s.cut(q, dom[bv]); l2 = np.maximum(np.sum(g*g, 1), .15); P[bv] = q-np.clip(cc/l2, -1.2*cell, 1.2*cell)[:, None]*g
            for L in s.loops: P[L] = P[L]*.5+.25*(P[np.roll(L, 1)]+P[np.roll(L, -1)])
        s.P0, s.F, s.W = P, F, W; T = s.T = tris(P, F); s.UV = np.stack([P[:, 0]+.35*P[:, 1], P[:, 2]], 1)*uv
        if 'gown' in mat: an = np.arctan2(np.abs(P[:, 0]), P[:, 1]); s.UV = np.stack([an*.19, P[:, 2]], 1)*uv       # printed cloth: wrapped round, mirrored at front and back
        for n in ('R', 'L'): # sleeves: pattern runs along the arm
            i = np.isin(dom, ARM[n]); S = B.J['uarm'+n]; d = unit(B.J['farm'+n]-S); s.UV[i] = np.stack([P[i, 1], -(P[i]-S) @ d], 1)*uv
        e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); o = np.concatenate([T[:, 2], T[:, 0], T[:, 1]]); k = np.lexsort((e[:, 1], e[:, 0])); e, o = e[k], o[k]; same = (e[1:] == e[:-1]).all(1); opp = np.stack([o[:-1][same], o[1:][same]], 1); ed = np.unique(e, axis=0); f = np.concatenate([np.full(len(ed), 0.), np.full(len(opp), 1.)]); E = np.concatenate([ed, opp]); l = np.linalg.norm(P[E[:, 0]]-P[E[:, 1]], axis=1)
        ax = np.zeros((len(P), 3)); ax[:] = (0, 0, 1)      # direction of the limb at every vertex, to give more length than width
        for n in ('R', 'L'): i = np.isin(dom, ARM[n]); ax[i] = unit(B.J['farm'+n]-B.J['uarm'+n])
        d = (P[E[:, 0]]-P[E[:, 1]])/l[:, None]; cs = np.sum(d*ax[E[:, 0]], 1)**2; L = l*(1+stretch[0]*(1-cs)+stretch[1]*cs); a = l*l; ce = np.where(f == 0, 2e-9, bend*2e-3)/mass; perm = np.random.default_rng(seed).permutation(len(E)); s.E, s.L, s.ce = E[perm], L[perm], ce[perm]
        s.pin = []; s.soft = []
        for bone_set, crit, k in pins: i = np.flatnonzero(crit(P)); s.pin += list(i); s.soft += [k]*len(i)
        s.pin = np.array(s.pin, int); s.soft = np.array(s.soft, float); s.x = P.copy(); s.v = np.zeros_like(P)
    def cut(s, P, dom):
        c = np.full(len(P), -1e3)
        for q in s.cuts:
            if q[0] == 'plane': c = np.maximum(c, (P-q[1]) @ unit(q[2]))
            elif q[0] == 'ball': c = np.maximum(c, q[2]-np.linalg.norm((P-q[1])/(q[3] if len(q) > 3 else 1.), axis=1))
            elif q[0] == 'front': _, gp, nk, zb, zt, hm, zh = q; h = gp+nk*np.clip((P[:, 2]-zb)/(zt-zb), 0, 1.3)**1.2+hm*np.clip((zb-.10-P[:, 2])/(zb-.10-zh), 0, 1.5)**2; c = np.maximum(c, np.minimum(h-np.abs(P[:, 0]), P[:, 1]-.01))
            elif q[0] == 'limb':
                b, n = q[1][:-1], q[1][-1]; a = s.B.J[q[1]]; e = s.B.J[{'uarm': 'farm', 'farm': 'hand', 'thigh': 'shank', 'shank': 'foot'}[b]+n]; d = unit(e-a); m = np.isin(dom, ARM[n] if 'arm' in b else LEG[n]); c = np.where(m, np.maximum(c, (P-a) @ d-q[2]*np.linalg.norm(e-a)), c)
        return c
    def covered(s, P, dom, margin=.03):
        """which rest points of the body are hidden under this sheet"""
        inb = np.isin(dom, [BI[b] for b in s.only]); return inb & (s.cut(P, dom) < -margin)
def biggest(F, n):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as cc
    e = quad_edges(F); k, l = cc(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False); c = np.bincount(l[F[:, 0]], minlength=k); return F[l[F[:, 0]] == c.argmax()]
def boundary(F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]) if F.shape[1] == 4 else np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); s = np.sort(e, 1); u, i, c = np.unique(s, axis=0, return_index=True, return_counts=True); return e[i[c == 1]]
def loops(e):
    nx = {}; [nx.setdefault(a, []).append(b) for a, b in e.tolist()]; out = []
    while nx:
        a = next(iter(nx)); L = [a]
        while True:
            b = nx.get(L[-1])
            if not b: break
            c = b.pop(); (not b) and nx.pop(L[-1])
            if c == a: break
            L.append(c)
            if len(L) > 5000: break
        if len(L) > 5: out.append(np.array(L))
    return out
def noise1(t, s): return math.sin(1.9*t+s*1.7)*.5+math.sin(3.7*t+s*2.9+1)*.3+math.sin(7.3*t+s*.7+2)*.2
def simulate(B, gs, pose, t0, t1, fps=30, sub=12, warm=(1.2, 1.0), wind=lambda P, t: np.zeros_like(P), grav=9.81, drag=1.1, damp=.6, floor=None, still=False, solid=None):
    """clothes gs over the body moving through pose(t), t0..t1. first `warm` seconds go from the rest pose into pose(t0), then settle. returns times and per garment (frames, n, 3)"""
    # colliders: no fingers, no toes, no face
    base = [b for b in BONES[:5]]+[b+n for n in 'RL' for b in ('uarm', 'farm', 'farmT', 'hand', 'thigh', 'shank', 'foot')]; pr = B.pr; small = [q for q in pr if q[7] == 0 and BONES[q[0]] in base and not (BONES[q[0]] == 'head' and q[1] == 1 and q[3].max() < .03*B.hs) and not (BONES[q[0]].startswith('foot') and q[4] and q[4] < .016)]
    small = [q if not BONES[q[0]].startswith('foot') else (q[0], q[1], q[2], q[3]+(.011 if q[1] else 0), q[4]+(0 if q[1] else .011), q[5]+(0 if q[1] else .011))+tuple(q[6:]) for q in small]     # room for the shoes
    rest = B.stand(); J = B.J
    for n in 'RL': rest['h'+n] = J['hand'+n]; rest['f'+n] = J['foot'+n]; rest['t'+n] = A(0, 0, 0); rest['k'+n] = A(0, 1, 0); rest['e'+n] = A(0, -1, 0)
    rest['root'] = J['pelvis']; W1, W2 = warm; nw = int(round((W1+W2)*fps)); nf = 1 if still else int(round((t1-t0)*fps))+1; p0 = pose(t0); times = []
    def body(i):
        if i <= nw: k = min(i/fps/W1, 1.); k = k*k*(3-2*k); p = mix(rest, p0, k)
        else: p = pose(t0+(i-nw)/fps)
        M = B.mats(p); s, B.pr = B.pr, small
        try: Q = B.shapes(M)
        finally: B.pr = s
        if solid is not None: so = solid.copy(); kk = min(i/fps/W1, 1.); so[:, [3, 23]] -= 1.2*max(0, 1-1.25*kk); Q = np.vstack([Q, so])
        return M, Q
    out = [np.zeros((nf,)+g.x.shape, np.float32) for g in gs]; Ma, Qa = body(0)
    for i in range(nw+nf):
        if i >= nw:
            for o, g in zip(out, gs): o[i-nw] = g.x
        if i == nw+nf-1: break
        Mb, Qb = body(i+1); tt = t0+(i-nw)/fps
        for g in gs:
            pi = g.pin; pa = skin(g.P0[pi], g.W[pi], Ma); pb = skin(g.P0[pi], g.W[pi], Mb); w = np.ones(len(g.x)); w[pi[g.soft >= 1]] = 0; _cloth(g.x, g.v, w, g.E, g.L, g.ce, g.T, Qa, Qb, pi, pa, pb, g.soft, sub, 1/fps/sub, g.thick, g.fric, wind(g.x, tt).astype(float), drag, damp if i > nw or not still else 1.5, grav, -1e3 if floor is None else floor)
        Ma, Qa = Mb, Qb
    return out
def flesh(B, cell, gs=(), margin=.03, headcell=None):
    """rest mesh of the skin without what the clothes hide. returns body dict and head dict (head is rigid on its bone)"""
    P, F = nets(B.Q0, cell, relax=6); W = weights(P, B); dom = W.argmax(1); hid = np.zeros(len(P), bool)
    for g in gs: hid |= g.covered(P, dom, margin)
    keep = ~hid[F].all(1); z = B.HC[2]-.075*B.hs; nk = (P[F].mean(1)[:, 2] > z) & (np.isin(dom[F], [BI['head'], BI['neck']]).all(1)); body = compact(P, F[keep & ~nk], W, dom); hc = headcell or cell*.55; lo = B.HC-B.hs*A(.105, .125, .125); hi = B.HC+B.hs*A(.105, .135, .125); hp, hf = nets(B.Q0, hc, lo=lo, hi=hi, relax=5); c = hp[hf].mean(1)[:, 2] > z-.03*B.hs; hp, hf = compact(hp, hf[c]); return body, (hp, hf)
