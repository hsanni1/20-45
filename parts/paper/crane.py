"""Real orizuru, folded facet by facet. Sheet coords (u,v) in -1..1 (A = top right = front wing, B = top left = neck, C = back wing, D = tail).
Fold frame: X towards the neck, Z up, front wing on -Y. bake() -> crane.npz ; pose() opens the body and moves the wings of the flat folded crane."""
import numpy as np, math, os
HERE = os.path.dirname(os.path.abspath(__file__)); H = math.sqrt(2)-1; R2 = math.sqrt(2); D = .0014
NECK, TAIL, HEAD = 57., 50., -30.; ZP = -.425; ZW = -.17
O, A, B, C, Dd = (0, 0), (1, 1), (-1, 1), (-1, -1), (1, -1)
M90, M180, M270, M0 = (0, 1), (-1, 0), (0, -1), (1, 0); e = 2-R2
E90, E180, E270, E0 = (0, e), (-e, 0), (0, -e), (e, 0)
def aff(S, T):
    """affine from sheet triangle to nD triangle: returns (n,3) matrix acting on (u,v,1)"""
    return np.linalg.solve(np.c_[np.array(S, float), np.ones(3)], np.array(T, float)).T
def ap(M, p): return np.c_[p, np.ones(len(p))] @ M.T
def clip(poly, n, c):
    """split convex polygon by line n.p=c -> (inside n.p<c, outside)"""
    d = poly @ n-c; a, b = [], []
    for i in range(len(poly)):
        j = (i+1) % len(poly); p, q = poly[i], poly[j]
        if d[i] <= 1e-9: a.append(p)
        if d[i] >= -1e-9: b.append(p)
        if d[i]*d[j] < -1e-16 and min(abs(d[i]), abs(d[j])) > 1e-9: x = p+(q-p)*(d[i]/(d[i]-d[j])); a.append(x); b.append(x)
    f = lambda L: np.array(L) if len(L) > 2 and abs(area(np.array(L))) > 1e-7 else None; return f(a), f(b)
def area(p): x, y = p.T; return .5*np.sum(x*np.roll(y, -1)-y*np.roll(x, -1))
# ---- facets of the bird base
F = []
def add(poly, kind, fb, side, sec): F.append(dict(p=np.array(poly, float), kind=kind, fb=fb, side=side, sec=sec, nar=0, leg=0, head=0))
add([A, E90, E0], 'W', 1, 0, 'Q1'); add([O, E0, E90], 'Bd', 1, 0, 'Q1'); add([A, M90, E90], 'Wm', 1, 1, 'Q1'); add([A, E0, M0], 'Wm', 1, -1, 'Q1')
add([C, E270, E180], 'W', -1, 0, 'Q3'); add([O, E180, E270], 'Bd', -1, 0, 'Q3'); add([C, E180, M180], 'Wm', -1, 1, 'Q3'); add([C, M270, E270], 'Wm', -1, -1, 'Q3')
add([B, E90, M90], 'Lm', 1, 1, 'S90'); add([O, E90, B], 'Lq', 1, 1, 'S90'); add([B, M180, E180], 'Lm', -1, 1, 'S180'); add([O, B, E180], 'Lq', -1, 1, 'S180')
add([Dd, M0, E0], 'Lm', 1, -1, 'S0'); add([O, Dd, E0], 'Lq', 1, -1, 'S0'); add([Dd, E270, M270], 'Lm', -1, -1, 'S270'); add([O, E270, Dd], 'Lq', -1, -1, 'S270')
def prelim(a):
    """vertex positions of the preliminary fold, a = 0..1"""
    al = a*math.pi/2; q = math.sqrt(.5); c = q*math.sin(al); b = q*math.cos(al); be = 2*math.atan(c/q)
    return {A: R2*np.array([0, -math.cos(al), -math.sin(al)]), C: R2*np.array([0, math.cos(al), -math.sin(al)]), B: R2*np.array([math.cos(be), 0, -math.sin(be)]), Dd: R2*np.array([-math.cos(be), 0, -math.sin(be)]), O: np.zeros(3),
            M90: np.array([q, -b, -c]), M0: np.array([-q, -b, -c]), M180: np.array([q, b, -c]), M270: np.array([-q, b, -c])}
SEC = dict(Q1=(O, M90, M0), Q3=(O, M180, M270), S90=(O, M90, B), S180=(O, M180, B), S0=(O, M0, Dd), S270=(O, M270, Dd))
def s1(f, a): v = prelim(a); T = SEC[f['sec']]; return aff(T, [v[k] for k in T])
def s2(f, thf, thb):
    fb = f['fb']; th = math.radians(180*(thf if fb > 0 else thb)); k = f['kind']; c = math.cos(th/2)
    if k in ('Bd', 'Lq'): return s1(f, 1.)
    ph = 2*math.atan2(H, max(c, 1e-9)); tip = np.array([0, -fb*math.sin(th), -H-math.cos(th)]); foot = np.array([0, 0, -R2]); ee = lambda s: np.array([s*H, 0, -H]); m = lambda s: ee(s)+H*(math.cos(ph)*np.array([s, 0, 0])+math.sin(ph)*np.array([0, -fb*math.sin(th/2), -c]))
    if k == 'W': return aff((A, E90, E0) if fb > 0 else (C, E180, E270), (tip, ee(1), ee(-1)))
    s = f['side']; Mv = {(1, 1): M90, (1, -1): M0, (-1, 1): M180, (-1, -1): M270}[(fb, s)]; Ev = {(1, 1): E90, (1, -1): E0, (-1, 1): E180, (-1, -1): E270}[(fb, s)]
    if k == 'Wm': return aff((A if fb > 0 else C, Mv, Ev), (tip, m(s), ee(s)))
    return aff((B if s > 0 else Dd, Mv, Ev), (foot, m(s), ee(s)))
rot = lambda ax, th: np.eye(3)+math.sin(th)*(K := np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]))+(1-math.cos(th))*K@K
# narrowing: split in the flat state by the line from the foot at 11.25 degrees
g = math.radians(11.25); foot = np.array([0, -R2]); G = []
for f in F:
    M = s2(f, 1, 1)[[0, 2]]
    P = [(f, f['p'])]; out = []
    for s in (1, -1):
        nx = []
        for ff, p in P:
            q = ap(M, p); n = np.array([s*math.cos(g), -math.sin(g)]); c = n @ foot; ns = M[:, :2].T @ n; cs = c-n @ M[:, 2]; a_, b_ = clip(p, ns, cs)
            if a_ is not None: nx.append((ff, a_))
            if b_ is not None: out.append(dict(ff, p=b_, nar=s))
        P = nx
    out += [dict(ff, p=p) for ff, p in P]; G += out
F = G
def nar3(X, f, t):
    s = f['nar']
    if not s: return X
    ax = np.array([s*math.sin(g), 0, math.cos(g)]); p0 = np.array([0, 0, -R2]); return (X-p0) @ rot(ax, -s*f['fb']*math.pi*t).T+p0
def mir(q, p0, ang): u = np.array([math.cos(ang), math.sin(ang)]); d = q-p0; return p0+2*np.outer(d @ u, u)-d
def flat3(f, p): return nar3(ap(s2(f, 1, 1), p), f, 1.)
# legs: which part of B side / D side lies beyond the crease of the reverse fold
def rev(side, ang):
    """pivot, crease line normal (moving side positive) in XZ"""
    l = math.radians((ang-90)/2); u = np.array([side*math.cos(l), math.sin(l)]); return np.array([0, ZP]), np.array([side*u[1], -side*u[0]]) if False else (np.array([u[1], -u[0]]) if (np.array([u[1], -u[0]]) @ np.array([0, -1])) > 0 else -np.array([u[1], -u[0]]))
def split(FL, state, sel, p0, n, tag):
    out = []
    for f in FL:
        if not sel(f): out.append(f); continue
        q = state(f, f['p']); M = aff(f['p'][:3], q[:3]); ns = M[:, :2].T @ n; cs = n @ p0-n @ M[:, 2]; a_, b_ = clip(f['p'], ns, cs)
        if a_ is not None: out.append(dict(f, p=a_))
        if b_ is not None: out.append(dict(f, p=b_, **tag))
    return out
f2 = lambda f, p: flat3(f, p)[:, [0, 2]]
for s, ang in ((1, NECK), (-1, TAIL)): p0, n = rev(s, ang); F = split(F, f2, lambda f: f['side'] == s and f['kind'] in ('Lm', 'Lq'), p0, n, dict(leg=s))
def reverse(X, p0, s, a0, a1, t, fb, wfall=.16):
    """inside reverse fold of a V trough. a0, a1: directions in degrees (measured for the right side, mirrored for s = -1). X: (n,3) state at t=0"""
    r = np.array([math.radians(a0), math.radians(a1)]); d0 = np.array([math.cos(r[0]), math.sin(r[0])]); q = X[:, [0, 2]]*[s, 1]-p0*[s, 1]; a = q @ d0; n0 = np.array([-d0[1], d0[0]])*np.sign(a1-a0+1e-9); b = q @ n0
    w = r[0]+(r[1]-r[0])*t; d = np.array([math.cos(w), math.sin(w)]); n = np.array([-d[1], d[0]])*np.sign(a1-a0+1e-9); ph = math.pi*t; z = np.outer(a, d)+np.outer(b*math.cos(ph), n)+p0*[s, 1]; Y = X.copy(); mv = np.c_[z[:, 0]*s, X[:, 1]*(1-t)-fb*np.abs(b)*math.sin(ph), z[:, 1]]
    l = (r[0]+r[1])/2; nl = np.array([math.sin(l), -math.cos(l)]); nl = nl*np.sign(nl @ d0); k = np.clip(q @ nl/wfall, 0, 1); k = k*k*(3-2*k); end = 1-(1-k)*math.sin(math.pi*t); end = end[:, None]; return X*(1-end)*1.+mv*end
def neck3(f, p, t):
    X = flat3(f, p)
    if not f['leg']: return X
    s = f['leg']; return reverse(X, np.array([0, ZP]), s, -90., NECK if s > 0 else TAIL, t, f['fb'])
# head
hd = math.radians(NECK); HP = np.array([0, ZP])+.70*np.array([math.cos(hd), math.sin(hd)]); lh = math.radians((NECK+HEAD)/2); nh = np.array([math.cos(lh+math.pi/2), math.sin(lh+math.pi/2)]); nh = nh*np.sign(nh @ np.array([math.cos(hd), math.sin(hd)]))
F = split(F, lambda f, p: neck3(f, p, 1.)[:, [0, 2]], lambda f: f['leg'] == 1, HP, nh, dict(head=1))
def head3(f, p, t):
    X = neck3(f, p, 1.)
    return reverse(X, HP, 1, NECK, HEAD, t, f['fb'], .05) if f['head'] else X
# ---- layers after each stage (front positive)
def lay(f, st):
    k, n = f['kind'], f['nar']
    if st == 0: return 0.
    if st == 1: l = 1 if k in ('Lm', 'Lq') else 2
    elif st == 2: l = dict(Lq=1, Bd=2, Lm=2, W=3, Wm=4)[k]
    else:
        l = dict(Lq=8, Bd=7, Lm=7, W=6, Wm=5)[k] if n else dict(Lq=1, Bd=2, Lm=2, W=3, Wm=4)[k]
        if st >= 4:
            if f['leg']: l = dict(Lq=4, Lm=3)[k] if not n else dict(Lq=1, Lm=2)[k]
            else: l += 4
        if st >= 5 and f['head']: l = l*.2
    return l*f['fb']
STAGES = [(lambda f, p, t: ap(s1(f, t), p)), (lambda f, p, t: ap(s2(f, *ease2(t)), p)), (lambda f, p, t: nar3(ap(s2(f, 1, 1), p), f, t)), (lambda f, p, t: neck3(f, p, t)), (lambda f, p, t: head3(f, p, t))]
def ease2(t): a = np.clip(t/.62, 0, 1); b = np.clip((t-.38)/.62, 0, 1); sm = lambda x: x*x*(3-2*x); return sm(a), sm(b)
# ---- tessellation, shared edges stay shared
def tess(h=.085):
    allv = np.vstack([f['p'] for f in F]); allv = np.unique(np.round(allv, 7), axis=0); V, T, fid = [], [], []
    for i, f in enumerate(F):
        p = f['p']; p = p if area(p) > 0 else p[::-1]; q = []
        for j in range(len(p)):
            a, b = p[j], p[(j+1) % len(p)]; L = np.linalg.norm(b-a); d = allv-a; s = d @ (b-a)/L; r = np.abs(d @ np.array([-(b-a)[1], (b-a)[0]])/L); on = (r < 1e-5) & (s > 1e-5) & (s < L-1e-5); q.append(a); q += [allv[m] for m in np.where(on)[0][np.argsort(s[on])]]
        q = np.array(q); c = q.mean(0); v = [tuple(x) for x in q]+[tuple(c)]; n = len(q); tri = [(j, (j+1) % n, n) for j in range(n)]
        while True:
            mid = {}; new = []; ch = False
            def m(a, b):
                k = (min(a, b), max(a, b))
                if k not in mid:
                    if np.hypot(v[a][0]-v[b][0], v[a][1]-v[b][1]) <= h: mid[k] = None
                    else: mid[k] = len(v); v.append(((v[a][0]+v[b][0])/2, (v[a][1]+v[b][1])/2))
                return mid[k]
            for a, b, c_ in tri:
                x, y, z = m(a, b), m(b, c_), m(c_, a); k = [w is not None for w in (x, y, z)]
                if not any(k): new.append((a, b, c_)); continue
                ch = True
                if all(k): new += [(a, x, z), (x, b, y), (z, y, c_), (x, y, z)]
                else:
                    r = [a]+([x] if k[0] else [])+[b]+([y] if k[1] else [])+[c_]+([z] if k[2] else [])
                    if len(r) == 4: j = [i_ for i_, w in enumerate(r) if w in (x, y, z) and w is not None][0]; r = r[j:]+r[:j]; new += [(r[0], r[1], r[2]), (r[0], r[2], r[3])]
                    else: j = {(True, True, False): 1, (False, True, True): 3-0, (True, False, True): 0}[tuple(k)]; ro = {(True, True, False): (a, x, b, y, c_), (False, True, True): (b, y, c_, z, a), (True, False, True): (c_, z, a, x, b)}[tuple(k)]; p0, m1, p1, m2, p2 = ro; new += [(m1, p1, m2), (p0, m1, m2), (p0, m2, p2)]
            tri = new
            if not ch: break
        o = len(fid); V += v; T += [(a+o, b+o, c_+o) for a, b, c_ in tri]; fid += [i]*len(v)
    return np.array(V), np.array(T), np.array(fid)
def bake(K=(14, 14, 10, 12, 6), h=.105):
    V, T, fid = tess(h); idx = [np.where(fid == i)[0] for i in range(len(F))]; key = np.unique(np.round(V, 5), axis=0, return_inverse=True)[1].reshape(-1); cnt = np.bincount(key)[:, None]
    def frame(st, t):
        P = np.zeros((len(V), 3)); Of = np.zeros((len(V), 3))
        for i, f in enumerate(F):
            j = idx[i]; X = STAGES[st](f, V[j], t); tr = f['p']; q = STAGES[st](f, tr[:3], t); n = np.cross(q[1]-q[0], q[2]-q[0])*np.sign(area(tr[:3])); n = n/max(np.linalg.norm(n), 1e-9)
            def sg(s_): 
                if s_ == 0: return 0.
                q = STAGES[s_-1](f, tr[:3], 1.); m = np.cross(q[1]-q[0], q[2]-q[0])*np.sign(area(tr[:3])); return -np.sign(m[1])*lay(f, s_)
            P[j] = X; Of[j] = n*D*(sg(st)*(1-t)+sg(st+1)*t)
        A_ = np.stack([np.bincount(key, Of[:, k]) for k in range(3)], 1)/cnt; edge = cnt[key, 0] > 1; Of[edge] = A_[key][edge]
        Q = np.stack([np.bincount(key, P[:, k]) for k in range(3)], 1)/cnt; P[edge] = Q[key][edge]; return P+Of
    fr = []; tm = []
    for st, k in enumerate(K):
        for i in range(k): fr.append(frame(st, i/k)); tm.append(st+i/k)
    fr.append(frame(4, 1.)); tm.append(5.); fr = np.array(fr, np.float32)
    lg = np.array([f['leg'] for f in F])[fid]; hd_ = np.array([f['head'] for f in F])[fid]; fb = np.array([f['fb'] for f in F])[fid]; wing = np.array([f['kind'] in ('W', 'Wm') for f in F])[fid]
    # tail/neck weight: distance from the crease of the reverse fold
    fl = np.zeros((len(V), 3)); 
    for i, f in enumerate(F): fl[idx[i]] = flat3(f, V[idx[i]])
    w = np.zeros(len(V))
    for s, ang in ((1, NECK), (-1, TAIL)): p0, n = rev(s, ang); k = lg == s; w[k] = np.clip((fl[k][:, [0, 2]]-p0) @ n, 0, 9)
    np.savez(HERE+'/crane.npz', V=V, T=T, fid=fid, key=key, fr=fr, tm=np.array(tm), leg=lg, head=hd_, fb=fb, wing=wing, w=w); print('facets', len(F), 'verts', len(V), 'tris', len(T), 'frames', len(fr))
class Crane:
    def __init__(s): z = np.load(HERE+'/crane.npz'); [setattr(s, k, z[k]) for k in z.files]; s.base = s.fr[-1].astype(np.float32); s.nk = int(s.key.max())+1; s.cnt = np.bincount(s.key).astype(np.float32)[:, None]
    def fold(s, u):
        """u 0 flat .. 5 flat folded crane"""
        x = np.interp(u, s.tm, np.arange(len(s.tm))); i = min(int(x), len(s.tm)-2); k = np.float32(x-i); return s.fr[i]*(1-k)+s.fr[i+1]*k
    def pose(s, f=0., b=0., open=1., bow=12., tip=0., look=0., nod=0., base=None):
        """wing elevation of the front and back wing in degrees (0 level, 90 straight up), open 0..1: body puffed, bow: droop along the wing, tip: extra lag at the tips, look/nod: head yaw and neck pitch"""
        P = (s.base if base is None else base).copy(); X, Y, Z = P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy(); ga = math.radians(12*open); leg = s.leg != 0
        dz = np.where(leg, 0, Z); k = np.where(leg, np.clip(1-s.w/.30, 0, 1)**2, 1.); lowz = np.where(leg, np.minimum(Z, -.2), Z)
        ys = -s.fb*np.abs(np.minimum(lowz, 0))*math.sin(ga)*k; P[:, 1] = Y+ys; P[:, 2] = np.where(leg, Z, np.minimum(Z, 0)*math.cos(ga)+np.maximum(Z, 0)); 
        for fb, el in ((1, f), (-1, b)):
            m = s.wing & (s.fb == fb) & (Z > ZW); q = Z[m]-ZW; L0 = .13; n = 28; S = np.linspace(0, .80, n); ch0 = -ga; ch1 = math.radians(90-el)*open+(1-open)*ch0; x = np.clip(S/L0, 0, 1); ch = ch0+(ch1-ch0)*x*x*(3-2*x)+math.radians(bow*open)*(S/.76)**1.3+math.radians(tip)*(S/.76)**2; d = S[1]-S[0]
            cy = np.r_[0, np.cumsum((np.sin(ch[1:])+np.sin(ch[:-1]))*.5*d)]; cz = np.r_[0, np.cumsum((np.cos(ch[1:])+np.cos(ch[:-1]))*.5*d)]; c = np.interp(q, S, ch); th = np.abs(Y[m]); y0 = abs(ZW)*math.sin(ga); z0 = ZW*math.cos(ga)
            P[m, 1] = -fb*(y0+np.interp(q, S, cy)+th*np.cos(c)); P[m, 2] = z0+np.interp(q, S, cz)-th*np.sin(c)
        if look or nod:
            m = s.leg == 1; k = np.clip((s.w[m]-.05)/.55, 0, 1); k = k*k*(3-2*k); a = np.radians(look)*k; q = P[m]; p0 = np.array([.12, 0, ZP+.12]); d = q-p0; h = d[:, 0]*np.cos(np.radians(nod)*k)-d[:, 2]*np.sin(np.radians(nod)*k); v = d[:, 0]*np.sin(np.radians(nod)*k)+d[:, 2]*np.cos(np.radians(nod)*k); q = np.c_[p0[0]+h*np.cos(a)-d[:, 1]*np.sin(a), h*np.sin(a)+d[:, 1]*np.cos(a), p0[2]+v]; P[m] = q
        return P
if __name__ == '__main__': bake()
