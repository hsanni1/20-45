"""Facade kit for the main towers: everything is vectorised quads collected per material."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import numpy as np, math, sys
sys.path.insert(0, ROOT+'/lume')
Z = np.array([0, 0, 1.])
def nz(v): return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def c3(c):
    if isinstance(c, str): return np.array([int(c[i:i+2], 16)/255 for i in (1, 3, 5)])
    return np.asarray(c, float)
class Q:
    """quads and meshes by material, sRGB vertex colours"""
    def __init__(s): s.d = {}; s.M = None
    def quads(s, mat, V, col=(1, 1, 1), N=None, UV=None):
        V = np.asarray(V, float).reshape(-1, 4, 3); n = len(V)
        if not n: return
        col = c3(col); col = np.broadcast_to(col.reshape(-1, 3) if col.ndim > 1 else col, (n, 3)); i = np.arange(n)[:, None]*4; I = np.r_[i+[0, 1, 2], i+[0, 2, 3]]; s.mesh(mat, V.reshape(-1, 3), I, np.repeat(col, 4, 0), None if N is None else np.asarray(N).reshape(-1, 3), UV)
    def mesh(s, mat, P, I, col=(1, 1, 1), N=None, UV=None):
        P = np.asarray(P, float)
        if s.M is not None: P = P @ s.M[:3, :3].T+s.M[:3, 3]; N = None if N is None else np.asarray(N) @ s.M[:3, :3].T
        s.d.setdefault(mat, []).append((P.astype(np.float32), np.asarray(I, np.uint32), np.clip(np.broadcast_to(c3(col), P.shape)*255+.5, 0, 255).astype(np.uint8), None if N is None else np.asarray(N, np.float32), None if UV is None else np.asarray(UV, np.float32)))
    def bars(s, mat, A, B, out, w, d, col=(1, 1, 1), back=False, caps=False, d0=0.):
        """straight bars A->B, cross-section w wide, from d0 to d along `out`"""
        A, B = np.asarray(A, float).reshape(-1, 3), np.asarray(B, float).reshape(-1, 3); t = nz(B-A); o = np.broadcast_to(np.asarray(out, float), A.shape); o = nz(o-t*np.sum(o*t, 1, keepdims=True)); u = np.cross(t, o)*(w/2); f = o*d; g = o*d0; q = lambda a, b: np.stack([A+a, B+a, B+b, A+b], 1); L = [q(u+f, -u+f), q(-u+f, -u+g), q(u+g, u+f)]
        if back: L.append(q(-u+g, u+g))
        if caps: L += [np.stack([X+u+f, X-u+f, X-u+g, X+u+g], 1) for X in (A, B)]
        n = len(A); col = np.broadcast_to(c3(col), (n, 3)); s.quads(mat, np.concatenate(L), np.tile(col, (len(L), 1)))
    def box(s, mat, c, h, yaw=0., col=(1, 1, 1)):
        a = math.radians(yaw); ex = np.array([math.cos(a), math.sin(a), 0])*h[0]; ey = np.array([-math.sin(a), math.cos(a), 0])*h[1]; ez = Z*h[2]; c = np.asarray(c, float); F = []
        for u, v, w in ((ex, ey, ez), (ey, ez, ex), (ez, ex, ey)):
            for k in (-1, 1): F.append([c+w*k-u-v, c+w*k+u-v, c+w*k+u+v, c+w*k-u+v])
        s.quads(mat, F, col)
    def cap(s, mat, ring, z, col=(1, 1, 1)):
        r = np.asarray(ring, float); n = len(r); P = np.c_[np.vstack([r, r.mean(0)]), np.full(n+1, z)]; i = np.arange(n); s.mesh(mat, P, np.c_[np.full(n, n), i, (i+1) % n], col)
    def band(s, mat, r0, z0, r1, z1, col=(1, 1, 1)):
        """wall between two rings"""
        a, b = np.c_[r0, np.broadcast_to(z0, len(r0))], np.c_[r1, np.broadcast_to(z1, len(r1))]; s.quads(mat, np.stack([a, np.roll(a, -1, 0), np.roll(b, -1, 0), b], 1), col)
    def prof(s, mat, ring, pts, col=(1, 1, 1)):
        """sweep a profile [(offset, z), ...] round a ring"""
        for (a, z0), (b, z1) in zip(pts[:-1], pts[1:]): s.band(mat, off(ring, a), z0, off(ring, b), z1, col)
    def tube(s, mat, path, r, n=8, col=(1, 1, 1)):
        import lume; P, I, U = lume.tube(np.asarray(path, float), r, n); s.mesh(mat, P, I, col, lume.smooth_normals(P, I, 50) if 0 else None)
    def tris(s): return {m: sum(len(x[1]) for x in L) for m, L in s.d.items()}
    def merged(s):
        out = []
        for m, L in s.d.items():
            k = np.r_[0, np.cumsum([len(x[0]) for x in L])]; q = dict(P=np.concatenate([x[0] for x in L]), I=np.concatenate([x[1]+k[i] for i, x in enumerate(L)]).astype(np.uint32), C=np.concatenate([x[2] for x in L]), mat=m)
            if any(x[3] is not None for x in L): q['N'] = np.concatenate([x[3] if x[3] is not None else flatn(x) for x in L])
            if any(x[4] is not None for x in L): q['UV'] = np.concatenate([x[4] if x[4] is not None else np.zeros((len(x[0]), 2), np.float32) for x in L])
            out.append(q)
        return out
def flatn(x):
    P, I = x[0], x[1]; n = np.cross(P[I[:, 1]]-P[I[:, 0]], P[I[:, 2]]-P[I[:, 0]]); N = np.zeros_like(P)
    for k in range(3): N[I[:, k]] = n
    return nz(N).astype(np.float32)
# ------------------------------------------------------------ plans: (m,2) rings, counter-clockwise, one point per bay
def outline(V, rc, bay):
    """convex polygon V (ccw) with corners rounded by rc, cut in bays that end exactly at the corners"""
    V = np.asarray(V, float); n = len(V); e = nz(np.roll(V, -1, 0)-V); no = np.c_[e[:, 1], -e[:, 0]]; W = []
    for i in range(n): a, b = no[i-1], no[i]; W.append(V[i]-(a+b)*rc/(1+a @ b))
    W = np.array(W); out = []
    for i in range(n):
        a0 = math.atan2(no[i-1, 1], no[i-1, 0]); da = (math.atan2(no[i, 1], no[i, 0])-a0) % (2*math.pi); k = max(int(round(rc*da/bay)), 1)
        for x in np.arange(k)/k: out.append(W[i]+rc*np.array([math.cos(a0+da*x), math.sin(a0+da*x)]))
        p, q = W[i]+no[i]*rc, W[(i+1) % n]+no[i]*rc; k = max(int(round(np.linalg.norm(q-p)/bay)), 1); out += [p+(q-p)*x for x in np.arange(k)/k]
    return np.array(out)
def ngon(n, R, rc, bay, rot=0.):
    """regular polygon whose rounded corners reach radius R"""
    R1 = (R-rc)+rc/math.cos(math.pi/n); a = math.radians(rot)+np.arange(n)*2*math.pi/n; return outline(np.c_[np.cos(a), np.sin(a)]*R1, rc, bay)
def rect(w, d, rc, bay, c=(0, 0)): return outline(np.array([(-w, -d), (w, -d), (w, d), (-w, d)], float)/2, rc, bay)+c
def polar(f, bay):
    """r = f(angle) resampled to equal bays"""
    a = np.linspace(0, 2*math.pi, 2001); P = np.c_[f(a)*np.cos(a), f(a)*np.sin(a)]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; m = max(int(round(s[-1]/bay)), 6); x = np.arange(m)*s[-1]/m; return np.c_[np.interp(x, s, P[:, 0]), np.interp(x, s, P[:, 1])]
def normals(r):
    e = nz(np.roll(r, -1, -2)-r); no = np.stack([e[..., 1], -e[..., 0]], -1); p = np.roll(no, 1, -2); v = no+p; return no, v/np.maximum(1+np.sum(no*p, -1, keepdims=True), .5)      # edge normals, mitred vertex normals
def off(r, d): return r+normals(r)[1]*d
def rot(r, deg): a = math.radians(deg); return r @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
class Plan:
    """a plan that scales, turns and shifts with height"""
    def __init__(s, base, sc=None, tw=None, sh=None): s.b = np.asarray(base, float); s.sc = sc or (lambda z: 1.); s.tw = tw or (lambda z: 0.); s.sh = sh or (lambda z: (0, 0)); s.moves = bool(sc or tw or sh)
    def __call__(s, z): return rot(s.b*s.sc(z), s.tw(z))+s.sh(z)
    def at(s, u, z, d=0.):
        """point on the wall: u 0..1 round the plan, d metres outside"""
        r = off(s(z), d); m = len(r); x = (u % 1)*m; i = int(x); f = x-i; p = r[i % m]*(1-f)+r[(i+1) % m]*f; return np.array([p[0], p[1], z])
# ------------------------------------------------------------ the curtain wall
GT = np.array([.80, .86, .88])      # sun coating
WOOD = ['#8a5a34', '#a87b4e', '#6d4a30']; WALLC = ['#cfcac0', '#c4beb2', '#bdbfbe', '#cfc8ba', '#c9c6bf', '#aeb1b2', '#c2ab90', '#c6c3bc']
def facade(q, plan, z0, z1, fh, rng, cells=None, slab=(.18, .42, '#e9e7e1', 'cer'), fin=(1, .10, .22, '#dfe1e2', 'met'), fseg=None, glass=(.72, .84, .87), gvar=.035, jit=.002, core=.55, lit=.30, blinds=.10, lod=1, trans=(), panel='#e6e3dc', farm=False, floorc='#8f8a80', ceilc='#dcdad4', rails='gl', plants=None, slabs=True):
    """one volume of a tower. cells(K, m, rng) -> int types: 0 glass, 1 panel, 2 solar shade, 3 loggia with rail, 4 sill panel + glass, -1 nothing"""
    if lod >= 2: jit *= .5; lit *= .5; blinds *= .4; gvar *= .5
    K = max(int(round((z1-z0)/fh)), 1); zs = np.linspace(z0, z1, K+1); h = zs[1]-zs[0]; P = np.array([plan(z) for z in zs]); m = P.shape[1]; en, vn = normals(P); nx = lambda a: np.roll(a, -1, 1); zz = np.broadcast_to(zs[:, None], (K+1, m))
    def pt(d, dz=0.): return np.concatenate([P+vn*d, (zz+dz)[..., None]], -1)      # ring points at offset d
    def cellq(d0, d1=None, a=0., b=0.):      # wall quads per cell, bottom offset d0 (+a up), top offset d1 (b below next floor)
        d1 = d0 if d1 is None else d1; lo, hi = pt(d0, a), pt(d1, -b); return np.stack([lo[:-1], nx(lo)[:-1], nx(hi)[1:], hi[1:]], 2)
    def ringq(da, db, dz): a, b = pt(da, dz), pt(db, dz); return np.stack([a, nx(a), nx(b), b], 2)
    T = np.zeros((K, m), int) if cells is None else cells(K, m, rng); cen = P.mean(1, keepdims=True); I = cen+(P-cen)*core; ip = lambda dz: np.concatenate([I, (zz+dz)[..., None]], -1); tall = slab[1]
    # rooms: runs of bays that share walls, light and blinds
    room = np.cumsum(rng.random((K, m)) < .30, 1); hr = lambda s: ((np.sin(room*12.9898+np.arange(K)[:, None]*78.233+s*37.7)*43758.5453) % 1)
    g = T == 3; dg = np.where(g[..., None], -1.75, -.14); G = cellq(-.14); 
    if g.any(): G[g] = cellq(-1.75)[g]
    n = np.concatenate([(en[:-1]+en[1:])/2, np.zeros((K, m, 1))], -1); t = np.concatenate([(nx(P)-P)[:-1], np.zeros((K, m, 1))], -1); t = nz(t); up = nz(np.mean(G[:, :, 2:]-G[:, :, :2][:, :, ::-1], 2)); n = nz(np.cross(t, up)); a, b = rng.normal(0, jit, (2, K, m, 1)); pl = rng.normal(0, jit*.5, (K, m, 1)); n0 = n+t*a+up*b; N = nz(np.stack([n0-t*pl-up*pl, n0+t*pl-up*pl, n0+t*pl+up*pl, n0-t*pl+up*pl], 2)); isg = (T == 0) | (T == 3) | (T == 4); gc = np.clip(c3(glass)*GT*(1+rng.normal(0, gvar, (K, m, 1))), 0, 1)
    q.quads('gl', G[isg], gc[isg], N[isg])
    pc = c3(panel)*(1+rng.normal(0, .02, (K, m, 1))); w = T == 1
    if w.any(): q.quads('cer', cellq(-.04)[w], np.clip(pc[w], 0, 1))
    w = T == 2
    if w.any(): q.quads('sol', cellq(.42, -.05, tall*.8, 0)[w], np.clip(.9+.1*rng.normal(0, 1, (w.sum(), 1)), .6, 1)*np.ones(3)); q.quads('gl', cellq(-.14)[w], gc[w], N[w])
    w = T == 4
    if w.any(): q.quads('cer', cellq(-.02, None, 0, h-1.0-tall*.4)[w], np.clip(pc[w], 0, 1)); s = pt(-.02, 1.0+tall*.4); e = pt(-.14, 1.0+tall*.4); q.quads('cer', np.stack([s, nx(s), nx(e), e], 2)[:-1][w], np.clip(pc[w], 0, 1))
    if g.any():
        r0, r1 = cellq(-.02, None, 0, h-1.15-tall*.3), g; lo = pt(-.03, 1.15); q.quads('gl', r0[g], np.clip(gc[g]*1.02, 0, 1)); A = lo[:-1][g]; B = nx(lo)[:-1][g]; q.bars('met', A, B, n[g], .06, .07, '#b9bcbe', d0=-.03)
        L = g & ~np.roll(g, 1, 1); R = g & ~np.roll(g, -1, 1)
        for w, f in ((L, lambda x: x), (R, nx)):
            if w.any(): a0, a1 = f(pt(-.05)), f(pt(-1.75)); q.quads('cer', np.stack([a0[:-1], a1[:-1], a1[1:], a0[1:]], 2)[w], panel)
        if plants is not None:
            w = g & (rng.random((K, m)) < .55); c = (pt(-.42)[:-1]+nx(pt(-.42))[:-1])/2; q.bars('cer', *[(c+s*t*.42*np.linalg.norm((nx(P)-P)[:-1], axis=-1, keepdims=True))[w]+Z*.12 for s in (-1, 1)], Z, .5, .5, '#cfc9bd', d0=0)
            for p, y in zip(c[w], np.arctan2(t[w][:, 1], t[w][:, 0])): plants.append((p[0], p[1], p[2]+.55, y))
    # floors, ceilings, core, party walls
    lo = ip(.02); a = pt(-.1, .02); F = np.stack([a, nx(a), nx(lo), lo], 2); q.quads('int', F[:-1], c3(floorc)*.72*(1+rng.normal(0, .05, (K, m, 1))))
    if lod < 2: a = pt(-.1, -tall*.6); lo = ip(-tall*.6); q.quads('int', np.stack([a, nx(a), nx(lo), lo], 2)[1:], c3(ceilc)*.86*(1+.04*hr(5)[..., None]-.04))
    W = np.array([c3(c) for c in WALLC]); wc = W[(hr(1)*len(W)).astype(int)*(lod < 2)]*.72; a = ip(0); q.quads('int', np.stack([a[:-1], nx(a)[:-1], nx(a)[1:], a[1:]], 2), wc)
    w = (room != np.roll(room, 1, 1)) & (rng.random((K, m)) < (.8 if lod < 2 else .25)); w[:, 0] = True; a, b = pt(-.35), ip(0); c = np.stack([a[:-1], b[:-1], b[1:], a[1:]], 2); g2 = g | np.roll(g, 1, 1); a = pt(-1.8); c2 = np.stack([a[:-1], b[:-1], b[1:], a[1:]], 2); c[g2] = c2[g2]; q.quads('int', c[w], wc[w])
    on = hr(2) < lit; k0 = P-cen; f0, f1 = 1-(1-core)*.30, 1-(1-core)*.55; y = -tall*.6-.04; X = [np.concatenate([cen+k0*f, (zz+y)[..., None]], -1) for f in (f0, f1)]; s0 = lambda v, x: v*(1-x)+nx(v)*x; LQ = np.stack([s0(X[0], .2), s0(X[0], .8), s0(X[1], .8), s0(X[1], .2)], 2)[1:]; warm = np.where(hr(3)[..., None] < .6, c3('#ffd9a8'), c3('#fff3e0')); q.quads('lamp', LQ[on], warm[on])
    bl = (hr(4) < blinds) & (rng.random((K, m)) < .85) & (T != 1); fr = np.clip(hr(6)*.9+rng.normal(0, .06, (K, m)), .12, .97)
    if bl.any(): B = cellq(-.32); B[:, :, :2] = B[:, :, 3:1:-1]*(1-0)+(B[:, :, :2]-B[:, :, 3:1:-1])*fr[..., None, None]; bb = np.where(hr(7)[..., None] < .75, c3('#e4e0d6'), c3('#b9a58a')); bl &= ~g; q.quads('int', B[bl], bb[bl])
    if lod < 1:      # furniture and plants behind the glass
        for d, hh, p in ((-.9, .75, .35), (-1.9, 1.5, .25), (-3.0, .8, .3)):
            w = (rng.random((K, m)) < p) & ~g; c = cellq(d, None, 0, 0); hh = hh*rng.uniform(.7, 1.3, (K, m)); c[:, :, 2:] = c[:, :, 1::-1]+Z*hh[..., None, None]; W2 = np.array([c3(x) for x in WOOD+['#3c4248', '#d9d6cf', '#4c6a45', '#b5532c', '#33506a']]); q.quads('int', c[w], W2[rng.integers(0, len(W2), w.sum())])
    if farm:
        w = np.ones((K, m), bool) if farm is True else farm(K, m); nsh = 3 if lod < 2 else 2; gr = np.array([c3(x) for x in ('#5f8f3a', '#7aa347', '#3f7336', '#8db255', '#4c8045')])
        for i in range(nsh):
            y0 = .35+i*(h-.7)/nsh; a, b = pt(-.55, y0+.42), pt(-1.5, y0+.10); d = pt(-.55, y0-.08); e = pt(-.55, y0+.02); cc = gr[(hr(10+i)*5).astype(int)]*(1+rng.normal(0, .12, (K, m, 1))); q.quads('leafy', np.stack([e, nx(e), nx(a), a], 2)[:-1][w], np.clip(cc[w]*.85, 0, 1)); q.quads('leafy', np.stack([a, nx(a), nx(b), b], 2)[:-1][w], np.clip(cc[w], 0, 1)); q.quads('cer', np.stack([d, nx(d), nx(e), e], 2)[:-1][w], '#f2f2ee')
    # slab edges, mullions
    if slabs:
        so, sh, sc, sm = slab; a, b = pt(so, sh*.45), pt(so, -sh*.55); a2, b2 = pt(-.14, sh*.45+.02), pt(-.14, -sh*.55); sc = c3(sc)*(1+rng.normal(0, .015, (K+1, m, 1)))
        for u, v in ((b, a), (a, a2), (b2, b)): q.quads(sm, np.stack([u, nx(u), nx(v), v], 2), np.clip(sc, 0, 1))
    if fin:
        ev, w, d, fc, fm = fin; fseg = fseg or (1 if plan.moves else 4); k = np.unique(np.r_[np.arange(0, K, fseg), K]); a = pt(0); j = np.arange(0, m, ev); o = np.concatenate([vn, np.zeros((K+1, m, 1))], -1); A = a[k[:-1]][:, j]; B = a[k[1:]][:, j]; O = o[k[:-1]][:, j]; q.bars(fm, A.reshape(-1, 3), B.reshape(-1, 3), O.reshape(-1, 3), w, d, fc, d0=-.2)
        if lod < 1: x = s0(pt(-.12), .5); w1 = (T == 0)[k[:-1]]; q.bars('met', x[k[:-1]].reshape(-1, 3), x[k[1:]].reshape(-1, 3), np.concatenate([en, np.zeros((K+1, m, 1))], -1)[k[:-1]].reshape(-1, 3), .055, .08, '#9a9ea1')
    for f in trans: x = pt(-.13, f*h); w = isg & ~g; q.bars('met', x[:-1][w], nx(x)[:-1][w], n[w], .06, .09, '#9a9ea1')
    return T
def exo(q, plan, z0, z1, nu, dz, r, col, d=.35, sub=3, mat='cer', ring=True, thick=.8):
    """diagonal grid outside the wall"""
    K = max(int(round((z1-z0)/dz)), 1); zs = np.linspace(z0, z1, K+1); A, B = [], []
    for k in range(K):
        for i in range(nu):
            for s in (-1, 1):
                if (i+k) % 2: continue
                u0, u1 = i/nu, (i+s)/nu; p = np.array([plan.at(u0+(u1-u0)*x, zs[k]+(zs[k+1]-zs[k])*x, d) for x in np.linspace(0, 1, sub+1)]); A.append(p[:-1]); B.append(p[1:])
    A, B = np.vstack(A), np.vstack(B); mid = (A+B)/2; o = mid-np.array([*plan((z0+z1)/2).mean(0), 0]); o[:, 2] = 0; q.bars(mat, A, B, o, r, r*thick, col, back=True, d0=0.)
    if ring:
        for z in zs[1:-1]: r0 = off(plan(z), d+.02); q.prof(mat, r0, [(0, z-r*.35), (r*.55, z-r*.35), (r*.55, z+r*.35), (0, z+r*.35)], col)
def roof(q, ring, z, rng, col='#cfccc4', par=1.1, kit=True, pad=None, rc='#e9e7e1'):
    q.cap('conc', ring, z, col); q.prof('cer', ring, [(.18, z-.5), (.18, z+par), (-.22, z+par), (-.22, z)], rc); c = ring.mean(0); R = np.linalg.norm(ring-c, axis=1).min()
    if kit:
        for i in range(7):
            a = rng.uniform(0, 6.28); r = rng.uniform(.25, .7)*R; hx, hy, hh = rng.uniform(.8, 2.6), rng.uniform(.7, 1.8), rng.uniform(.5, 1.5); p = c+[r*math.cos(a), r*math.sin(a)]; yw = rng.integers(0, 4)*45; q.box('cer', (*p, z+hh), (hx, hy, hh), yw, rng.choice(['#d8d8d4', '#b9bdbf', '#8f979c'])); q.box('met', (*p, z+hh*2+.08), (hx*.7, hy*.7, .08), yw, '#6d7478')
    if pad is not None: padk(q, (*c, z+.9), pad)
def circ(r, n=48, c=(0, 0)): a = np.arange(n)*2*math.pi/n; return np.c_[np.cos(a)*r+c[0], np.sin(a)*r+c[1]]
def padk(q, c, R):
    """landing pad: dark disc, painted ring, corner marks, edge lights"""
    x, y, z = c; r = circ(R, 48, (x, y)); q.prof('cer', r, [(-1.2, z-.8), (0, z-.3), (0, z+.02), (-.3, z+.02)], '#e4e2dc'); q.cap('conc', off(r, -.3), z, '#4b5054')
    for a, b, k in ((R*.80, R*.76, '#f0b429'), (R*.36, R*.32, '#f4f2ec')): i, o = circ(b, 48, (x, y)), circ(a, 48, (x, y)); q.band('paint', o, z+.015, i, z+.015, k)
    for i in range(4): a = i*math.pi/2; q.box('paint', (x+math.cos(a)*R*.56, y+math.sin(a)*R*.56, z+.012), (R*.12, .12, .008), math.degrees(a), '#f4f2ec')
    for i in range(16): a = i*math.pi/8; q.box('sig', (x+math.cos(a)*(R-.15), y+math.sin(a)*(R-.15), z+.09), (.09, .09, .07), 0, '#fff1cf' if i % 2 else '#7fe0c8')
def garden(q, lo, hi, z0, z1, rng, out, ncol=10, trees=8, people=4, soff='#a87b4e', deck='#bdb3a2', cr=.36, colr=.32, rail=True, gap=None, lean=2):
    """open storey between two blocks: columns, lobby core, trees, rail, warm soffit. out = dict of lists trees/shrubs/people (local x, y, z, scale/yaw)"""
    q.cap('conc', lo, z0+.03, deck); q.prof('cer', lo, [(-.5, z0-.45), (.22, z0-.45), (.22, z0+.12), (-.1, z0+.12)], '#eceae4'); q.cap('int', hi, z1-.03, soff); q.prof('cer', hi, [(-1.2, z1-.05), (.2, z1-.15), (.2, z1+.45), (-.1, z1+.45)], '#eceae4'); c = lo.mean(0); ch = hi.mean(0); core = c+(lo-c)*cr; q.band('gl', core, z0, core, z1, (.8, .88, .88)); q.band('int', c+(core-c)*.75, z0, c+(core-c)*.75, z1, '#c8a27a'); m = len(lo)
    for i in range(0, m, 2): p = core[i]; q.bars('met', [[*p, z0]], [[*p, z1]], [[*(p-c), 0]], .1, .15, '#8f979c')
    s0, s1 = ch+(hi-ch)*.80, ch+(hi-ch)*.77; q.band('lamp', s0, z1-.08, s1, z1-.08, '#ffe2b8'); u = np.linspace(0, m, ncol, endpoint=False)
    A, B = [], []
    for i, x in enumerate(u):
        a = c+(lo[int(x)]-c)*.86; w = math.atan2(a[1]-c[1], a[0]-c[0])+lean*.09*(1 if i % 2 else -1); hd = hi-ch; b = ch+hd[np.argmax((hd @ [math.cos(w), math.sin(w)])/np.linalg.norm(hd, axis=1))]*.86; q.tube('cer', [[*a, z0], [*b, z1]], colr, 10, '#f0eee8')
    if rail:
        r = off(lo, -.15); k = np.arange(m); ok = np.ones(m, bool) if gap is None else ~np.array([gap((r[i]+r[(i+1) % m])/2) for i in k]); a = np.c_[r, np.full(m, z0+.1)][ok]; b = np.c_[np.roll(r, -1, 0), np.full(m, z0+.1)][ok]; q.quads('gl', np.stack([a, b, b+Z*1.1, a+Z*1.1], 1), (.92, .97, .96)); q.bars('met', a+Z*1.1, b+Z*1.1, Z, .08, .06, '#c2c5c6', d0=-.02)
        for i in k[ok]:
            if rng.random() < .55: p = (off(lo, -.75)[i]+off(lo, -.75)[(i+1) % m])/2; e = lo[(i+1) % m]-lo[i]; yw = math.degrees(math.atan2(e[1], e[0])); q.box('cer', (*p, z0+.35), (np.linalg.norm(e)*.45, .35, .33), yw, '#d9d4c8'); out['shrubs'].append((*p, z0+.6, math.radians(yw)))
    for i in range(trees):
        a = rng.uniform(0, 6.283); p = c+(lo[int(a/6.283*m) % m]-c)*rng.uniform(.62, .84); q.prof('cer', circ(.75, 14, p), [(0, z0), (0, z0+.55), (-.12, z0+.55), (-.12, z0+.4)], '#cfc9bd'); q.cap('int', circ(.65, 14, p), z0+.45, '#4a3a2c'); out['trees'].append((*p, z0+.4, min((z1-z0-1.)/6.2, 1.)*rng.uniform(.75, 1.)))
    for i in range(people): a = rng.uniform(0, 6.283); p = c+(lo[int(a/6.283*m) % m]-c)*rng.uniform(.5, .92); out['people'].append((*p, z0+.05, rng.uniform(0, 6.28)))
def mast(q, c, z0, h, r=.35, n=3):
    x, y = c; q.tube('cer', [[x, y, z0], [x, y, z0+h*.55]], r, 10, '#eceae4'); q.tube('met', [[x, y, z0+h*.5], [x, y, z0+h]], r*.45, 8, '#c4c7c9')
    for i in range(n): z = z0+h*(.55+.4*i/max(n-1, 1)); q.prof('met', circ(r*1.5, 12, (x, y)), [(-r, z-.15), (0, z-.15), (0, z+.15), (-r, z+.15)], '#8f979c')
    q.box('blink', (x, y, z0+h+.25), (.28, .28, .28), 45, '#ff4a30')
