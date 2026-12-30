"""build time: finer cloth, things sewn onto cloth (bands, plackets, pockets, collars), shoes, helmets, small props"""
import numpy as np, math, figure as f
from figure import A, unit, BI, rx, ry, rz
from wear import merge, unitn
from lume import fbm, lathe, tube, icosphere, xform
from scipy.sparse import csr_matrix, coo_matrix
from scipy.spatial import cKDTree
def subdiv(F, n):
    """one Catmull-Clark step as a matrix: P2 = S @ P, F2"""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]); es = np.sort(e, 1); u, inv, cnt = np.unique(es, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); m, k = len(F), len(u); fi = np.tile(np.arange(m), 4)
    Fp = coo_matrix((np.full(4*m, .25), (np.repeat(np.arange(m), 4), F.ravel())), (m, n)).tocsr(); mid = coo_matrix((np.full(2*k, .5), (np.repeat(np.arange(k), 2), u.ravel())), (k, n)).tocsr(); ef = coo_matrix((np.ones(4*m), (inv, fi)), (k, m)).tocsr(); inn = cnt == 2
    D = lambda x: coo_matrix((x, (np.arange(len(x)), np.arange(len(x)))), (len(x), len(x))).tocsr(); Ep = D(np.where(inn, .5, 1.))@mid+D(np.where(inn, .25, 0.))@(ef@Fp)
    val = np.bincount(u.ravel(), minlength=n).astype(float); bv = np.zeros(n, bool); bv[u[~inn].ravel()] = True; nf = np.bincount(F.ravel(), minlength=n).astype(float); vf = coo_matrix((np.ones(4*m), (F.ravel(), np.repeat(np.arange(m), 4))), (n, m)).tocsr(); ve = coo_matrix((np.ones(2*k), (u.ravel(), np.repeat(np.arange(k), 2))), (n, k)).tocsr(); beb = D((~inn).astype(float))
    v1 = np.maximum(val, 1); Vi = D(1/np.maximum(nf, 1)/v1)@(vf@Fp)+D(2/v1/v1)@(ve@mid)+D((v1-3)/v1); nb = np.maximum(np.bincount(u[~inn].ravel(), minlength=n), 1).astype(float); Vb = D(.5/nb)@(ve@beb@mid)+D(np.full(n, .5)); Vp = D((~bv).astype(float))@Vi+D(bv.astype(float))@Vb
    from scipy.sparse import vstack; S = vstack([Vp, Ep, Fp]).tocsr(); i = inv.reshape(4, m).T+n; c = np.arange(m)+n+k; F2 = np.concatenate([np.stack([F[:, j], i[:, j], c, i[:, j-1]], 1) for j in range(4)]); return S, F2
class Cloth:
    """a simulated garment after refinement: rest R, frames X, normals N"""
    def __init__(s, g, x, levels=1):
        s.g = g; F = g.F; R = g.P0; X = np.asarray(x, float); UV = g.UV; W = g.W
        for _ in range(levels): S, F = subdiv(F, len(R)); R = S@R; X = np.stack([S@q for q in X]); UV = S@UV; W = S@W
        s.F = F; s.T = f.tris(R, F) if levels == 0 else np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); s.R, s.X, s.UV = R, X, UV; s.dom = np.asarray(W).argmax(1); s.N = np.stack([f.normals(q, s.T) for q in X]); s.loops = f.loops(f.boundary(F)); s.tree = cKDTree(R[s.T].mean(1)); s.drop = np.zeros(len(s.T), bool)
    def pin(s, P):
        """nearest place on the rest cloth: triangle index, barycentrics"""
        return nearest(P, s.R, s.T, s.tree)
    def ev(s, at, off=0., fr=0):
        t, w = at; T = s.T[t]; n = unitn((s.N[fr][T]*w[..., None]).sum(1)); return (s.X[fr][T]*w[..., None]).sum(1)+n*np.reshape(off, (-1, 1)), n
def nearest(P, R, T, tree=None, k=14):
    tree = tree or cKDTree(R[T].mean(1)); _, c = tree.query(P, k); q = R[T[c]]; a, b, d = q[:, :, 0], q[:, :, 1], q[:, :, 2]; e0, e1 = b-a, d-a; v = P[:, None]-a; d00 = (e0*e0).sum(-1); d01 = (e0*e1).sum(-1); d11 = (e1*e1).sum(-1); d20 = (v*e0).sum(-1); d21 = (v*e1).sum(-1); den = np.maximum(d00*d11-d01*d01, 1e-18); y = (d11*d20-d01*d21)/den; z = (d00*d21-d01*d20)/den; w = np.clip(np.stack([1-y-z, y, z], -1), 0, 1); w /= w.sum(-1, keepdims=True); D = np.linalg.norm((q*w[..., None]).sum(2)-P[:, None], axis=-1); j = D.argmin(1); i = np.arange(len(P)); return c[i, j], w[i, j]
def quads(m, k, loop=False):
    i = np.arange(m*k).reshape(m, k); a = i if loop else i[:-1]; b = np.roll(i, -1, 0) if loop else i[1:]; return np.concatenate([np.stack([a[:, :-1], b[:, :-1], b[:, 1:]], -1).reshape(-1, 3), np.stack([a[:, :-1], b[:, 1:], a[:, 1:]], -1).reshape(-1, 3)])
def ray(g, O, D, rmax=.6):
    """first way out of the garment's rest shape along D from points O inside it"""
    r = np.linspace(0, rmax, 160); P = O[:, None]+D[:, None]*r[None, :, None]; d = f.sdf(P.reshape(-1, 3), g.Qg).reshape(len(O), -1); out = d > 0; i = np.where(out.any(1), out.argmax(1), len(r)-1); return O+D*r[i][:, None]
class Sewn:
    """grid (m,k) of rest points glued to a cloth. edges go down to the cloth so that it reads as a sewn-on layer"""
    def __init__(s, c, P, mat, off=.002, loop=False, uv=1., C=None, stiff=0):
        m, k = P.shape[:2]; s.c, s.mat, s.loop = c, mat, loop; h = np.full((m, k), off); h[:, 0] = h[:, -1] = -.0015
        if not loop: h[0] = h[-1] = -.0015
        s.at = c.pin(P.reshape(-1, 3)); t_, w_ = s.at; far = np.linalg.norm((c.R[c.T[t_]]*w_[..., None]).sum(1)-P.reshape(-1, 3), axis=1) > .014; s.h = h.ravel(); s.m, s.k = m, k; q = P; s.UV = np.stack([np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, 0], axis=0), axis=1))][:, None]*np.ones((1, k)), np.broadcast_to(np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[0], axis=0), axis=1))], (m, k))], -1).reshape(-1, 2)*uv; s.T = quads(m, k, loop); s.T = s.T[~far[s.T].any(1)]; s.stiff = stiff; s.w = np.linspace(-.5, .5, k) if k < 3 else np.r_[-.5, (np.linalg.norm(P[0, 1:-1]-P[0, 0], axis=-1)/np.linalg.norm(P[0, -1]-P[0, 0])-.5), .5]; s.wd = np.linalg.norm(P[0, -1]-P[0, 0])
    def parts(s, fr): P, n = s.c.ev(s.at, s.h, fr); T = s.T; P, n = s.stiffen(P, n) if s.stiff else (P, n); return [dict(mat=s.mat, P=P, T=orient(P, T, n), UV=s.UV)]
def _smooth(a, it):
    for _ in range(it): a = np.concatenate([a[:1], .5*a[1:-1]+.25*(a[2:]+a[:-2]), a[-1:]])
    return a
def _stiffen(s, P, n):
    G = P.reshape(s.m, s.k, 3); N = n.reshape(s.m, s.k, 3); c = _smooth(G[:, 1:-1].mean(1), s.stiff); d = unitn(_smooth(unitn(G[:, -1]-G[:, 0]), 40)); u = unitn(_smooth(N.mean(1), 25)); d = unitn(d-u*(d*u).sum(1, keepdims=True)); P = c[:, None]+d[:, None]*(s.w*s.wd)[None, :, None]+u[:, None]*(s.h.reshape(s.m, s.k)[..., None]+.0035*(s.h.reshape(s.m, s.k)[..., None] > 0)-.004*(s.h.reshape(s.m, s.k)[..., None] <= 0)); return P.reshape(-1, 3), np.repeat(u, s.k, 0)
Sewn.stiffen = _stiffen
def orient(P, T, n):
    q = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); return T[:, ::-1] if len(T) and (q*n[T[:, 0]]).sum() < 0 else T
def _rows(w, k): e = min(.0025, w*.2); return np.r_[-w/2, np.linspace(-w/2+e, w/2-e, k), w/2]
def band(c, o, axis, ref, a0, a1, width, mat, off=.0025, n=96, k=3, slant=0., **kw):
    """strip round the axis through o. angles in degrees from ref"""
    axis = unit(axis); e1 = unit(np.asarray(ref, float)-axis*(axis@np.asarray(ref, float))); e2 = np.cross(axis, e1); full = abs(a1-a0) >= 359.9; a = np.radians(np.linspace(a0, a1, n, endpoint=not full)); w = _rows(width, k); K = len(w); D = np.cos(a)[:, None, None]*e1+np.sin(a)[:, None, None]*e2; D = np.broadcast_to(D, (n, K, 3)).reshape(-1, 3); O = np.asarray(o, float)+(np.broadcast_to(w[None, :], (n, K)).reshape(-1, 1)+slant*np.repeat(np.cos(a), K)[:, None])*axis; return Sewn(c, ray(c.g, O, D).reshape(n, K, 3), mat, off, full, **kw)
def limbband(c, B, limb, t, width, mat, **kw): J = B.J; a = J[limb]; e = J[{'uarm': 'farm', 'farm': 'hand', 'thigh': 'shank', 'shank': 'foot'}[limb[:-1]]+limb[-1]]; return band(c, a+(e-a)*t, e-a, A(0, 1, 0), 0, 360, width, mat, n=48, **kw)
def panel(c, x0, x1, z0, z1, mat, side=1, off=.0025, nx=10, nz=12, skew=0., long_=False, **kw):
    """pocket, flap, badge on the front (side 1) or back (-1), seen square on"""
    x = np.r_[x0, np.linspace(x0+.003, x1-.003, nx), x1]; z = np.r_[z0, np.linspace(z0+.003, z1-.003, nz), z1]; X, Z = np.meshgrid(x, z, indexing='ij'); Z = Z+skew*(X-x0); O = np.stack([X, 0*X-.005, Z], -1).reshape(-1, 3); G = ray(c.g, O, np.tile(A(0, side, 0), (len(O), 1))).reshape(X.shape+(3,)); return Sewn(c, G.transpose(1, 0, 2) if long_ else G, mat, off, **kw)
def edge_band(c, crit, width, mat, off=.003, inward=None, k=3):
    """facing along a free edge (jacket front, lapel). crit(P)->bool on rest loop points; width number or fn(P)"""
    out = []
    for L in c.loops:
        P = c.R[L]; ok = crit(P)
        if not ok.any(): continue
        i0 = np.flatnonzero(ok & ~np.roll(ok, 1))
        for i in (i0 if len(i0) else [0]):
            j = [i % len(L)]
            while len(j) < len(L) and ok[(j[-1]+1) % len(L)]: j.append((j[-1]+1) % len(L))
            if len(j) < 6: continue
            p = P[j]; d = inward(p); w = width(p) if callable(width) else np.full(len(p), width); s = np.r_[.0, np.linspace(.06, .94, k), 1.]; G = p[:, None]+d[:, None]*w[:, None, None]*s[None, :, None]; G = f.project(G.reshape(-1, 3), c.g.Qg, 0., .05, 6).reshape(G.shape); out.append(Sewn(c, G, mat, off))
    return out
class Collar:
    """around the neck. style: stand, shirt, rib, hood, lapel"""
    def __init__(s, B, c, style, mat, h=.034, fall=.045, gap=0., grow=0.):
        s.B, s.c, s.style, s.mat, s.h, s.fall, s.gap = B, c, style, mat, h*B.k, fall*B.k, gap; J = B.J['neck']; best = max(c.loops, key=lambda L: c.R[L][:, 2].max()); L = best; P = c.R[L]; ok = np.linalg.norm(P[:, :2]-J[:2], axis=1) < .16*B.k; ok &= P[:, 2] > J[2]-(.055+grow)*B.k; ang = np.degrees(np.arctan2(P[:, 0], P[:, 1]-J[1]+.02)); ok &= np.abs(ang) > gap
        i0 = np.flatnonzero(ok & ~np.roll(ok, 1)); runs = []
        for i in (i0 if len(i0) else [0]):
            j = [i]
            while len(j) < len(L) and ok[(j[-1]+1) % len(L)]: j.append((j[-1]+1) % len(L))
            runs.append(j)
        j = max(runs, key=len); s.L = L[j]; s.loop = len(j) == len(L); s.ang = ang[j]
    def parts(s, fr):
        B, c = s.B, s.c; M = s.Ms[fr]; p = c.X[fr][s.L].copy()
        for _ in range(3): q = .5*p+.25*(np.roll(p, 1, 0)+np.roll(p, -1, 0)); p = q if s.loop else np.vstack([p[:1], q[1:-1], p[-1:]])
        N = M[BI['neck']]; up = unit(.6*N[:3, 2]+.4*M[BI['chest']][:3, 2]); cen = N[:3, :3]@B.J['neck']+N[:3, 3]; u = p-cen; u = unitn(u-up*(u@up)[:, None]); h = s.h; a = np.abs(s.ang)/180; fr_ = np.clip(1-a*2.2, 0, 1)[:, None]      # 1 at the front, 0 behind
        if s.style == 'rib': prof = [(0, 0), (.45, .25), (.8, .2), (1, -.1), (.8, -.35), (.1, -.4)]; rows = [p+up*h*y-u*h*.25+u*h*.28*x for y, x in prof]
        elif s.style == 'stand': rows = [p+u*.003, p+up*h*.5-u*.002, p+up*h*.97-u*.004, p+up*h-u*.0065, p+up*h*.97-u*.009, p+up*h*.4-u*.007]
        elif s.style == 'hood': rows = [p+(up*(.040*math.sin(t)+.004)+u*(.030-.034*math.cos(t)))*B.k*(1.-.62*fr_)*1.0 for t in np.linspace(-.6, 4.9, 12)]
        else: fl = s.fall*(1+.35*fr_); rows = [p, p+up*h*.6-u*.003, p+up*h-u*.002, p+up*h*1.05+u*.004, p+up*h*.8+u*(.010), p+up*(h-fl*.55)+u*(.016+.10*fl), p+up*(h-fl)+u*(.020+.30*fl), p+up*(h-fl*1.0)+u*(.018+.28*fl)]
        P = np.stack(rows, 1); m, k = P.shape[:2]; q = P[:, 2 if s.style != 'rib' else 0:].reshape(-1, 3); Q = B.shapes(M, ['chest', 'neck', 'lumbar', 'uarmR', 'uarmL']); q = q.copy(); need = .013+.004*np.tile(np.arange(len(q)//m) < 99, m)
        for _ in range(4): d = f.sdf(q, Q)-need; g = f.grad(q, Q); q = q-np.minimum(d, 0)[:, None]*g
        P[:, 2 if s.style != 'rib' else 0:] = q.reshape(m, -1, 3); T = quads(m, k, s.loop); P = P.reshape(-1, 3); UV = np.stack([np.repeat(np.linspace(0, .42, m), k), np.tile(np.linspace(0, h*2, k), m)], 1); return [dict(mat=s.mat, P=P, T=orient(P, T, np.repeat(u, k, 0)*np.tile(np.r_[-np.ones(k//3), np.ones(k-k//3)], m)[:, None]), UV=UV)]
# ------------------------------------------------------------------ rigid things in the rest pose
def rows(L):
    o = []
    for q in L: B = q; o.append(B)
    return np.array(o)
def cone(a, b, r1, r2=None, k=.01, op=0): a, b = A(*a), A(*b); r2 = r1 if r2 is None else r2; q = np.zeros(f.NQ); q[1:4] = a; q[4:7] = b; q[7] = r1; q[8] = r2; q[9] = k; q[10] = op; q[21:24] = (a+b)/2; q[20] = np.linalg.norm(b-a)/2+max(r1, r2); return q
def ell(c, r, k=.01, op=0, R=np.eye(3)): q = np.zeros(f.NQ); q[0] = 1; q[1:4] = c; q[4:7] = r; q[9] = k; q[10] = op; q[11:20] = np.asarray(R).T.ravel(); q[21:24] = c; q[20] = max(r); return q
def shoe(B, n, style='sneaker', cell=.007, upper=(.1, .1, .1), sole=(.85, .84, .80)):
    """rest pose, ground at z = 0 minus the sole. returns part (rigid on the foot) and the sole height"""
    m = 1 if n == 'R' else -1; W = B.J['foot'+n]; fl = .150*B.H/.258; F = lambda x, y, z: A(W[0]+m*x*fl, W[1]+y*fl, z*fl); g = fl; H = dict(sneaker=.017, boot=.021, leather=.013, flat=.008, heel=.012)[style]
    q = [cone(F(0, -.030, .036), F(0, .02, .044), g*.033, g*.034, g*.02), cone(F(0, .010, .050), F(.004, .110, .029), g*.036, g*.028, g*.025), ell(F(.004, .128, .022), (g*.0445, g*.062, g*.0235), g*.02), ell(F(.006, .050, .022), (g*.037, g*.075, g*.027), g*.02)]
    if style == 'boot': q += [cone(F(0, -.012, .05), F(0, -.016, .165), g*.043, g*.049, g*.02), ell(F(.004, .132, .026), (g*.047, g*.062, g*.029), g*.012), cone(F(0, -.016, .172), F(0, -.016, .20), g*.043, g*.043, g*.004, 1)]
    elif style == 'flat': q += [ell(F(0, .050, .085), (g*.034, g*.062, g*.042), g*.012, 1)]
    else: q += [cone(F(0, -.012, .05), F(0, -.012, .080), g*.040, g*.040, g*.02), cone(F(0, -.012, .088), F(0, -.012, .12), g*.034, g*.034, g*.004, 1)]
    Q = np.array(q); P, Fq = f.nets(Q, cell, relax=6); y = (P[:, 1]-W[1])/fl; z = P[:, 2].copy(); lo = np.maximum(.004*fl-z, 0); P[:, 2] = np.where(z < .012*fl, -H+(z.clip(0)/(.012*fl))*(H+.012*fl), z); P[:, 2] = np.maximum(P[:, 2], -H); s = np.clip((.016*fl-P[:, 2])/.004, 0, 1); N = f.grad(P, Q); P[:, :2] += N[:, :2]*(s*.0035)[:, None]; P[:, 2] += .007*np.clip((y*fl-.125*fl)/(.07*fl), 0, 1)**2; arch = np.clip(1-np.abs(y-.045)/.03, 0, 1); P[:, 2] += (P[:, 2] < -H*.7)*arch*.004
    C = np.where((P[:, 2] < .013*fl)[:, None], np.asarray(sole), np.asarray(upper))*(1+.12*fbm(P*70, 3, seed=2)[:, None]); d = np.clip(1-(P[:, 2]+H)/.02, 0, 1)[:, None]*.35; C = C*(1-d)+d*A(.35, .31, .27); T = f.tris(P, Fq)
    parts = [dict(mat='shoe', P=P, T=T, C=np.clip(C, 0, 1), bone='foot'+n, toe=1)]
    if style in ('sneaker', 'boot'):   # laces
        L = []
        for i in range(5 if style == 'sneaker' else 7): v = .102-.016*i; c0 = np.array([F(x, v+(.004 if i % 2 else 0)*(x/.02), .2) for x in np.linspace(-.019, .019, 7)]); D = np.tile(A(0, -.25-.18*max(i-3, 0), -1), (7, 1)); D = unitn(D); r = np.linspace(0, .2, 200); S = f.sdf((c0[:, None]+D[:, None]*r[None, :, None]).reshape(-1, 3), Q).reshape(7, -1); j = (S < .0005).argmax(1); pt = c0+D*r[j][:, None]; p, t, _ = tube(pt, .0021, 5); L.append((p, t, np.tile(np.asarray(sole)*.95 if style == 'sneaker' else A(.12, .10, .08), (len(p), 1))))
        p, t, c = merge(L); parts.append(dict(mat='shoe', P=p, T=t, C=c, bone='foot'+n, toe=1))
    return parts, H
def helmet(B, mat='helmet', strap=True, n=64):
    """light building helmet: ribbed dome, short peak, rail, chin strap"""
    u = B.hs; O = B.HC+u*A(0, -.012, .048); Rt = rx(-4); nv = 26; a = np.arange(n)*2*np.pi/n; ca, sa = np.cos(a), np.sin(a); rowsP = []
    for i in range(nv):
        t = i/(nv-1)*math.pi/2; r = math.sin(t)**.92; z = .103*math.cos(t)**.9 if i < nv-1 else 0; x = .100*r*sa; y = .121*r*ca; rib = np.exp(-((np.abs(x)-.0)/.012)**2)*.005+np.exp(-((np.abs(x)-.036)/.006)**2)*.0035; k = math.cos(t)**.5 if i < nv-1 else 0; rowsP.append(np.stack([x*(1+.0*k), y, z+rib*k*(1-.3*t)], 1))
    fr = np.clip(ca, 0, 1)**2.2
    for d, dz in ((.004, -.006), (.011, -.012), (.014, -.0155), (.011, -.018), (.0, -.014), (-.006, -.004)): w = d*(1+fr*2.3) if d > 0 else d; rowsP.append(np.stack([(.100+w)*sa, (.121+w)*ca, np.full(n, dz)-fr*.010*(d > .003)], 1))
    P = np.concatenate(rowsP)@Rt.T*u+O; T = quads(len(rowsP), n+1); i = np.arange(n+1) % n; T = (T//(n+1))*n+(T % (n+1)) % n; out = [dict(mat=mat, P=P, T=orient(P, T, P-O), bone='head')]
    vent = [];
    if strap:
        L = []
        for m in (1, -1):
            pts = np.array([(m*.092, .030, .035), (m*.081, .034, -.02), (m*.070, .036, -.06), (m*.040, .046, -.098), (0, .052, -.108)])*u+B.HC; p, t, _ = tube(pts, .0032, 6); L.append((p, t, np.zeros((len(p), 3)))); pts = np.array([(m*.090, -.045, .030), (m*.084, -.004, -.03), (m*.072, .032, -.055)])*u+B.HC; p, t, _ = tube(pts, .0028, 6); L.append((p, t, np.zeros((len(p), 3))))
        p, t, _ = merge(L); out.append(dict(mat='strap', P=p, T=t, bone='head'))
    return out
def rbox(h, r=.004, n=3):
    """rounded slab, half sizes h"""
    sp, st = icosphere(4); d = np.sign(sp)*np.abs(sp)**.12; d /= np.abs(d).max(1, keepdims=True); return d*(np.asarray(h)-r)+sp*r, st
