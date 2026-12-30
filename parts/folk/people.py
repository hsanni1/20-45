"""wardrobe, hair, skin paint, poses; bakes figures to assets/<name>.npz. one figure = loop or strip of K frames (K=1: a still)"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT+'/parts/folk')
import numpy as np, math, lume, figure as f
from figure import A, unit, BI, ARM, LEG, rx, ry, rz, eul, mix
from lume import fbm, icosphere, lathe, tube, TRS, xform, join
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE+'/assets/'; os.makedirs(OUT, exist_ok=True)
TONE = dict(deep='#4a2c1c', dark='#63402a', brown='#84553a', tan='#a8734d', olive='#bd8a62', fair='#d8a988', pale='#e3bca2')
HAIR = dict(black=(.055, .045, .042), brown=(.17, .10, .06), red=(.42, .19, .08), blond=(.66, .50, .30), grey=(.62, .60, .57), white=(.86, .84, .80))
hx = lambda s: np.array([int(s[i:i+2], 16)/255 for i in (1, 3, 5)])
# ------------------------------------------------------------------ clothes
def shirt(B, mat, sleeve=('farm', .22), ease=.026, hem=-.09, neck=.070, cell=.018, open_=0., **k):
    J, s = B.J, B.k; on = ['pelvis', 'lumbar', 'chest']+[b+n for n in 'RL' for b in ('uarm', 'farm', 'farmT')]; e = {'pelvis': ease*.9*s, 'lumbar': ease*1.35*s, 'chest': ease*.72*s, 'uarm': ease*.78*s, 'farm': ease*.62*s, 'farmT': ease*.5*s}
    return f.Garment(B, mat, on, e, [('plane', J['pelvis']+A(0, 0, hem*s), (0, 0, -1)), ('ball', J['neck']+A(0, .030*s, .045*s), neck*s, A(1.02, 1.12, .95)), ('limb', sleeve[0]+'R', sleeve[1]), ('limb', sleeve[0]+'L', sleeve[1])], cell=cell, kk=.03*s, thick=k.pop('thick', .022), stretch=k.pop('stretch', (.035, .05)), pins=[(0, lambda P: np.abs(P[:, 2]-J['neck'][2]) < .035*s, .05)], **k)
def vest(B, mat, ease=.034, hem=-.05, cell=.02, **k):
    J, s = B.J, B.k; return f.Garment(B, mat, ['pelvis', 'lumbar', 'chest'], {'*': ease*s}, [('plane', J['pelvis']+A(0, 0, hem*s), (0, 0, -1)), ('ball', J['neck']+A(0, .05*s, .02*s), .085*s), ('ball', J['uarmR']+A(.05*s, 0, 0), .085*s), ('ball', J['uarmL']-A(.05*s, 0, 0), .085*s)], cell=cell, thick=.02, **k)
def trousers(B, mat, leg=('shank', .80), ease=.022, cell=.018, waist=.085, **k):
    J, s = B.J, B.k; on = ['pelvis', 'lumbar']+[b+n for n in 'RL' for b in ('thigh', 'shank')]; z = J['pelvis'][2]+waist*s
    return f.Garment(B, mat, on, {'pelvis': .010*s, 'lumbar': .008*s, 'thigh': ease*s, 'shank': ease*1.15*s}, [('plane', A(0, 0, z), (0, 0, 1)), ('limb', leg[0]+'R', leg[1]), ('limb', leg[0]+'L', leg[1])], cell=cell, kk=.016*s, thick=.005, stretch=(.02, .06), pins=[(0, lambda P: P[:, 2] > z-.03*s, 1.)], **k)
def frock(B, mat, hem=.02, flare=.30, waist=.118, ease=.012, sleeves=None, cell=.016, bulge=.85, depth=.86, neck=.078, arm=.066, **k):
    """dress: bodice and a wide skirt in one sheet. hem: height above the knee"""
    J, s = B.J, B.k; on = ['pelvis', 'lumbar', 'chest']; cuts = []; zt = J['lumbar'][2]+.065*s; zh = J['shankR'][2]+hem*s; q = np.zeros(f.NQ); q[0] = 2; q[1:4] = (0, .004, zt); q[4:9] = (waist*s, flare*s, zt-zh+.05*s, depth, bulge); q[9] = .035*s; q[11:20] = np.eye(3).ravel(); q[21:24] = (0, 0, (zt+zh)/2); q[20] = math.hypot((zt-zh+.05*s)/2, flare*s)+.02
    cuts = [('plane', A(0, 0, zh), (0, 0, -1)), ('ball', J['neck']+A(0, .035*s, .035*s), neck*s, A(1.05, 1.1, 1.05))]
    if sleeves: on += [b+n for n in 'RL' for b in ('uarm', 'farm', 'farmT')]; cuts += [('limb', sleeves[0]+n, sleeves[1]) for n in 'RL']
    else: cuts += [('ball', J['uarm'+n]+m*A(.046*s, 0, 0), arm*s, A(.9, 1.1, 1.25)) for n, m in (('R', 1), ('L', -1))]
    return f.Garment(B, mat, on, {'*': ease*s, 'uarm': (ease+.010)*s, 'farm': (ease+.012)*s, 'farmT': (ease+.01)*s}, cuts, cell=cell, kk=.025*s, thick=k.pop('thick', .006), extra=q[None], stretch=k.pop('stretch', (.05, .02)), pins=[(0, lambda P: (P[:, 2] > J['uarmR'][2]+.02*s), .25), (0, lambda P: np.abs(P[:, 2]-zt) < .012*s, .12)], **k)
def wrap(B, mat, hem=-.30, flare=.17, cell=.02, **k):
    """long skirt from the waist. hem: metres from the knee"""
    J, s = B.J, B.k; zt = J['pelvis'][2]+.10*s; zh = J['shankR'][2]+hem*s; q = np.zeros(f.NQ); q[0] = 2; q[1:4] = (0, 0, zt+.03); q[4:9] = (.125*s, flare*s, zt-zh+.08*s, .85, .7); q[9] = .03; q[11:20] = np.eye(3).ravel(); q[21:24] = (0, 0, (zt+zh)/2); q[20] = math.hypot((zt-zh+.1)/2, flare*s)+.04
    return f.Garment(B, mat, ['pelvis', 'lumbar'], {'*': .014*s}, [('plane', A(0, 0, zh), (0, 0, -1)), ('plane', A(0, 0, zt), (0, 0, 1))], cell=cell, extra=q[None], stretch=(.05, .02), pins=[(0, lambda P: P[:, 2] > zt-.03*s, 1.)], **k)
def shawl(B, mat, cell=.02, **k):
    J, s = B.J, B.k; return f.Garment(B, mat, ['chest', 'lumbar', 'uarmR', 'uarmL'], {'*': .034*s, 'uarm': .03*s}, [('plane', J['chest']+A(0, 0, -.01*s), (0, 0, -1)), ('ball', J['neck']+A(0, .04*s, .04*s), .078*s), ('limb', 'uarmR', .8), ('limb', 'uarmL', .8)], cell=cell, kk=.10*s, thick=.022, stretch=(.05, .02), **k)
# ------------------------------------------------------------------ hair and hats, in rest space
def strands(R, D, n_seg, r, rng, curl, droop=0., sides=3, colour=(0, 0, 0)):
    """thin tapered tubes from roots R along D (length = |D|), wriggling by curl"""
    n = len(R); L = np.linalg.norm(D, axis=1); d = D/L[:, None]; p = R.copy(); X = [p]; st = L/n_seg
    for i in range(n_seg): d = d+rng.normal(0, curl, (n, 3))+A(0, 0, -droop); d /= np.linalg.norm(d, axis=1, keepdims=True); p = p+d*st[:, None]; X.append(p)
    X = np.stack(X, 1); t = np.gradient(X, axis=1); t /= np.linalg.norm(t, axis=2, keepdims=True)+1e-9; u = np.cross(t, A(.3, .5, .8)); u /= np.linalg.norm(u, axis=2, keepdims=True)+1e-9; v = np.cross(t, u); a = np.arange(sides)*2*np.pi/sides; w = r*np.linspace(1, .35, n_seg+1)[None, :, None, None]*np.ones((n, 1, 1, 1)); P = X[:, :, None]+(u[:, :, None]*np.cos(a)[:, None]+v[:, :, None]*np.sin(a)[:, None])*w; i = np.arange(n*(n_seg+1)*sides).reshape(n, n_seg+1, sides); q, b = i[:, :-1], i[:, 1:]; q1, b1 = np.roll(q, -1, 2), np.roll(b, -1, 2); T = np.concatenate([np.stack([q, q1, b1], -1).reshape(-1, 3), np.stack([q, b1, b], -1).reshape(-1, 3)]); c = np.clip(np.asarray(colour)*(.7+.9*rng.random((n, 1))), 0, 1); return P.reshape(-1, 3), T, np.repeat(c, (n_seg+1)*sides, 0)
def hairdo(B, style, col, detail=1., seed=0):
    r = np.random.default_rng(seed); u = B.hs; HC = B.HC; h = lambda x, y, z: HC+u*A(x, y, z); rows = []; col = np.asarray(col, float); k = .012*u
    def ell(c, rad, op=0, kk=None): q = np.zeros(f.NQ); q[0] = 1; q[1:4] = c; q[4:7] = u*np.asarray(rad, float); q[9] = kk or k; q[10] = op; q[11:20] = np.eye(3).ravel(); q[21:24] = c; q[20] = q[4:7].max(); rows.append(q)
    def cone(a, b, r1, r2, kk=None): q = np.zeros(f.NQ); q[1:4] = a; q[4:7] = b; q[7] = r1*u; q[8] = r2*u; q[9] = kk or k; q[21:24] = (a+b)/2; q[20] = np.linalg.norm(b-a)/2+max(r1, r2)*u; rows.append(q)
    off = dict(short=.007, afro=.030, bigafro=.066, bunches=.007, bun=.009, long=.012, bob=.016, puff=.007, locs=.012, fringe=.006, crop=.004)[style]; ell(h(0, -.016, .030), (.0745+off, .096+off, .088+off*1.05)); ell(h(0, -.038, -.022), (.062+off*.8, .064+off*.8, .058+off*.5))
    if style in ('long', 'bob'):
        ln = .20 if style == 'long' else .045
        for m in (1, -1): cone(h(m*.064, -.02, -.01), h(m*.070, -.030, -.05-ln*.8), .032, .024)
        cone(h(0, -.075, 0), h(0, -.088, -.05-ln), .052, .040); cone(h(.035, -.07, 0), h(.045, -.08, -.05-ln), .040, .026); cone(h(-.035, -.07, 0), h(-.045, -.08, -.05-ln), .040, .026)
    ell(h(0, .092+off*.4, -.022), (.064+off*.25, .070, .074), 1, .010*u); ell(h(.082+off, .012, -.030), (.026+off, .030, .040), 1); ell(h(-.082-off, .012, -.030), (.026+off, .030, .040), 1)
    if style == 'fringe': ell(h(0, .02, .085), (.080, .10, .062), 1)
    if style == 'bun': ell(h(0, -.075, .098), (.040, .038, .036))
    if style == 'puff': ell(h(0, -.050, .130), (.074, .070, .060), 0, .006*u)
    if style == 'bunches': [ell(h(m*.093, -.032, .066), (.056, .054, .056), 0, .004*u) for m in (1, -1)]
    Q = np.array(rows); c = {1.: .0075, .5: .011}.get(detail, .015)*max(u, .8); P, F = f.nets(Q, c, relax=3); N = f.grad(P, Q); fz = style in ('afro', 'bigafro', 'bunches', 'puff', 'short', 'crop'); P = P+N*(fbm(P*(75 if fz else np.array([95, 95, 14.])), 3)*(.0055 if fz else .0045)*u)[:, None]; T = f.tris(P, F); C = np.clip(col*(1+.7*fbm(P*90, 3, seed=2)[:, None]), 0, 1); out = [(P, T, C)]
    n = int(dict(short=500, afro=1500, bigafro=2600, bunches=2400, bun=900, long=900, bob=900, puff=1900, locs=0, fringe=250, crop=200)[style]*detail)
    if n:
        a = np.linalg.norm(np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]), axis=1); 
        if style == 'bunches': a *= np.where(np.abs(P[T].mean(1)[:, 0]-HC[0]) > .058*u, 6., .25)
        t = r.choice(len(T), n, p=a/a.sum()); w = r.dirichlet((1, 1, 1), n); R = (P[T[t]]*w[..., None]).sum(1); D = (N[T[t]]*w[..., None]).sum(1)
        if style in ('long', 'bob', 'bun', 'fringe'): D = D*.35+A(0, -.1, -1)*(1 if style != 'bun' else .2); D = unitn(D)*r.uniform(.02, .06, (n, 1))*u; out.append(strands(R, D, 4, .0009*u, r, .16, .05, colour=np.clip(col*1.25+.02, 0, 1)))
        else: ln = dict(short=.010, crop=.006, afro=.020, bigafro=.030, bunches=.027, puff=.026)[style]; out.append(strands(R-D*.003, unitn(D+r.normal(0, .35, (n, 3)))*r.uniform(.5, 1.25, (n, 1))*ln*u, 5, .00125*u, r, .55, 0., colour=np.clip(col*1.3+.02, 0, 1)))
    if style == 'locs':
        for i in range(int(46*max(detail, .5))):
            a = r.uniform(-2.5, 2.5)-math.pi/2; e = r.uniform(.1, 1.1); d = A(math.cos(a)*math.cos(e), math.sin(a)*math.cos(e), math.sin(e)); s0 = h(0, -.016, .03)+u*d*A(.078, .098, .092); s1 = s0+u*A(d[0]*.03, d[1]*.03-.01, -.05); L = r.uniform(.12, .20); q = np.array([s0, (s0+s1)/2+u*d*.012, s1, s1+u*A(d[0]*.01, d[1]*.01, -L*.5), s1+u*A(d[0]*.004, d[1]*.004, -L)]); p, t, _ = tube(q, u*.0075, 6); p = p+(fbm(p*160, 2)*.002)[:, None]; out.append((p, t, np.tile(np.clip(col*r.uniform(.8, 1.5), 0, 1), (len(p), 1))))
    return merge(out)
def unitn(v): return v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
def merge(L):
    k = 0; P, T, C = [], [], []
    for p, t, c in L: P.append(p); T.append(np.asarray(t)+k); C.append(c); k += len(p)
    return np.concatenate(P).astype(np.float32), np.concatenate(T).astype(np.uint32), np.concatenate(C).astype(np.float32)
def strawhat(B, brim=.21, crown=.095, n=48):
    u = B.hs; p = np.array([(.0, crown), (.04, crown*.985), (.072, crown*.86), (.086, crown*.5), (.0915, .012), (.100, .001), (.13, -.004), (brim*.85, -.016), (brim, -.024), (brim*.995, -.028), (brim*.85, -.020), (.10, -.004)]); P, T, U = lathe(p, n); a = np.arctan2(P[:, 1], P[:, 0]); r = np.hypot(P[:, 0], P[:, 1]); P[:, 2] += (.010*np.sin(2*a+.6)+.006*np.sin(3*a+1))*np.clip((r-.1)/.1, 0, 1); P[:, 1] *= 1.12; U = np.stack([a/(2*np.pi)*40, r*60+P[:, 2]*40], 1); P = (P*u) @ rx(4).T+B.HC+u*A(0, -.012, .070); return P.astype(np.float32), T, U.astype(np.float32)
def headwrap(B, seed=0, cell=.008):
    u = B.hs; h = lambda x, y, z: B.HC+u*A(x, y, z); R = []
    def e(c, r, op=0, k=.012, M=np.eye(3)): q = np.zeros(f.NQ); q[0] = 1; q[1:4] = c; q[4:7] = u*np.asarray(r); q[9] = k*u; q[10] = op; q[11:20] = M.T.ravel(); q[21:24] = c; q[20] = q[4:7].max(); R.append(q)
    e(h(0, -.022, .046), (.092, .114, .094)); e(h(0, .10, -.035), (.075, .065, .075), 1); e(h(0, -.02, -.10), (.2, .2, .085), 1); e(h(.02, .035, .140), (.060, .040, .036), 0, .008, ry(-20)); e(h(-.035, .020, .145), (.050, .034, .044), 0, .006, ry(35)); e(h(.0, .03, .165), (.030, .024, .034), 0, .006); Q = np.array(R); P, F = f.nets(Q, cell, relax=4); N = f.grad(P, Q); q = (P-B.HC)/u; w = q[:, 2]*70+q[:, 1]*38+6*fbm(q*9, 2, seed=seed); P = P+N*(np.sin(w)*.0035+.002*np.sin(w*2.3+1))[:, None]*u; return P.astype(np.float32), f.tris(P, F).astype(np.uint32), np.stack([q[:, 0]+.5*q[:, 1], q[:, 2]], 1).astype(np.float32)
# ------------------------------------------------------------------ skin
def paint(P, B, dom, tone, beard=None, bare=True, shoe=None, browcol=(.06, .045, .04), old=0.):
    c = np.tile(hx(TONE[tone]), (len(P), 1)); lum = c[0].mean(); q = (P-B.HC)/B.hs; n = fbm(P*26, 3, seed=5)[:, None]; c = c*(1+.06*n)+np.array([.03, -.005, -.01])*fbm(P*60, 2, seed=8)[:, None]; hd = (q[:, 2] > -.125) & np.isin(dom, [BI['head'], BI['neck']]); G = lambda x, y, z, r: np.exp(-(((q[:, 0]-x)**2+(q[:, 1]-y)**2+(q[:, 2]-z)**2)/r**2))*hd
    red = sum(G(m*.04, .07, -.03, .022) for m in (1, -1))+.7*G(0, .105, -.028, .014)+.8*sum(G(m*.08, 0, -.01, .028) for m in (1, -1)); c = c*(1+red[:, None]*np.array([.10, -.06, -.08])); cz = 1-.13*B.ch; lip = np.exp(-(q[:, 0]/.021)**4-((q[:, 2]+.0622*cz)/.0088)**4)*(q[:, 1] > .075)*hd; c = c*(1-lip[:, None])+lip[:, None]*(c*np.array([.95, .62, .62])); ml = np.exp(-(q[:, 0]/.022)**4-((q[:, 2]+.0622*cz)/.0016)**2)*(q[:, 1] > .07)*hd; c *= 1-.7*ml[:, None]
    br = np.zeros(len(P))
    for m in (1, -1): x = q[:, 0]*m; br = np.maximum(br, np.exp(-((x-.030)/.0165)**4-((q[:, 2]-.0185-.05*(x-.012)*(x < .034)+.25*np.maximum(x-.034, 0))/.0036)**2)*(q[:, 1] > .05)*hd); sk = G(m*.0315, .082, -.004, .016); c *= 1-.38*sk[:, None]
    c = c*(1-.85*br[:, None])+.85*br[:, None]*np.asarray(browcol)
    if beard is not None: b = np.clip((-.036*cz-q[:, 2])/.012, 0, 1)*np.clip((q[:, 1]-.005)/.02, 0, 1)*hd*(1-lip)*np.clip((q[:, 2]+.118)/.01, 0, 1); b = np.maximum(b, np.exp(-(q[:, 0]/.026)**4-((q[:, 2]+.0475*cz)/.0055)**4)*(q[:, 1] > .07)*hd); b *= np.clip(.85+.5*n[:, 0], 0, 1); c = c*(1-b[:, None])+b[:, None]*np.asarray(beard)
    hand = np.isin(dom, [BI[a+s] for s in 'RL' for a in ('hand', 'f1', 'f2', 'f3', 'f4', 'g1', 'g2', 'g3', 'g4', 'th', 'thd')])
    if lum < .5:   # paler palms and soles on dark skin
        for s, m in (('R', 1), ('L', -1)): M = B.rest['hand'+s]; l = (P-M[:3, 3]) @ M[:3, :3]; k = np.clip(l[:, 0]*m/.006+.3, 0, 1)*hand*(np.sign(P[:, 0]) == m); c = c*(1-.5*k[:, None])+.5*k[:, None]*np.array([.80, .58, .47])
    if shoe is not None: k = np.isin(dom, [BI['footR'], BI['footL']]) & (P[:, 2] < .075*B.k); c[k] = np.asarray(shoe)*(1+.1*n[k])
    return np.clip(c, 0, 1).astype(np.float32)
def eyes(B, iris=(.16, .09, .05), sub=2, lid=0.):
    sp, st = icosphere(sub+1); out = []
    for m in (1, -1): c = B.HC+B.hs*A(m*.0312, .0738, -.0046); d = sp @ np.linalg.qr(np.eye(3))[0]; g = sp[:, 1]; C = np.where((g > .95)[:, None], (.01, .01, .01), np.where((g > .76)[:, None], iris, (.66, .62, .58))); out.append((c+sp*.0128*B.hs, st, C))
    return merge(out)
def teeth(B): return None
# ------------------------------------------------------------------ bake
def make(name, B, gs, pose, t0=0., t1=0., loop=None, fps=30, tone='brown', hair=None, haircol='black', hat=None, hatmat='straw', beard=None, shoe=None, cell=None, headcell=None, detail=1., wind=None, warm=(1.1, .9), floor=None, seed=0, sub=12, colliders=None, extra_head=(), rolled=()):
    """writes assets/name.npz. frames: loop -> cyclic, recorded in the second round"""
    pose = pose if callable(pose) else (lambda t, p=pose: p); still = loop is None and t1 <= t0; W = wind or (lambda P, t: np.zeros_like(P)); hc = HAIR[haircol] if isinstance(haircol, str) else haircol; cell = cell or .013*max(B.k, .75)
    if loop: X = f.simulate(B, gs, pose, 0., loop*1.35, fps, sub, warm, W, floor=floor); n = int(round(loop*fps)); m = int(.35*n); ts = np.arange(n)/fps+0.; ts = ts+.0; Y = []
    else: X = f.simulate(B, gs, pose, t0, t1, fps, sub, warm, W, floor=floor, still=still); ts = t0+np.arange(len(X[0]) if X else 1)/fps; Y = X
    if loop:
        ts = (np.arange(n)+m)/fps
        for x in X: x = x[:n+m+1] if len(x) > n+m else x; y = x[m:m+n].copy(); q = min(m, n//3); k = np.linspace(0, 1, q+2)[1:-1][:, None, None]; y[n-q:] = y[n-q:]*(1-k)+x[m-q:m]*k; Y.append(y)
    (bp, bf, bw, bd), (hp, hf) = f.flesh(B, cell, gs, .03*B.k, headcell); bt = f.tris(bp, bf); Ms = [B.mats(pose(t)) for t in ts]; bx = []
    for M in Ms: q = f.skin(bp, bw, M); bx.append(f.project(q, B.shapes(M), 0., .012*B.k, 2))
    kw = dict(beard=None if beard is None else HAIR[beard], shoe=shoe, browcol=np.array(hc)*.8); parts = [dict(mat='skin', X=np.array(bx), T=bt, C=paint(bp, B, bd, tone, **kw))]
    for gi, (g, x) in enumerate(zip(gs, Y)):
        hid = np.zeros(len(g.P0), bool)
        for o in gs[gi+1:]: hid |= o.cut(g.P0, np.full(len(g.P0), -1)) < -.045*B.k
        parts.append(dict(mat=g.mat, X=x, T=g.T[~hid[g.T].all(1)], UV=g.UV))
        for i, L in enumerate(g.loops):   # a seam round every edge gives the cloth a thickness; rolled cuffs are fat ones
            fat = g.hem; z = g.P0[L].mean(0)
            if g.name in rolled and not (abs(z[0]) < .03 and z[2] > B.J['chest'][2]): fat = .0085*B.k**.5
            if fat <= 0 or hid[L].any(): continue
            step = 1; q = np.stack([hemtube(y[L[::step]], fat, 6 if fat > .004 else 4, fat > .004) for y in x]); m, s = len(L[::step]), q.shape[1]//len(L[::step]); i0 = np.arange(m*s).reshape(m, s); a, b = i0, np.roll(i0, -1, 0); a1, b1 = np.roll(a, -1, 1), np.roll(b, -1, 1); parts.append(dict(mat=g.mat, X=q, T=np.concatenate([np.stack([a, b, b1], -1).reshape(-1, 3), np.stack([a, b1, a1], -1).reshape(-1, 3)]), UV=np.repeat(g.UV[L[::step]], s, 0)))
    hw = np.zeros(len(hp))+BI['head']; head = [dict(mat='skin', P=hp, T=f.tris(hp, hf), C=paint(hp, B, hw.astype(int), tone, **kw))]; e = eyes(B, sub=2 if detail >= .5 else 1); head.append(dict(mat='eye', P=e[0], T=e[1], C=e[2]))
    if hair: h = hairdo(B, hair, hc, detail, seed); head.append(dict(mat='hair', P=h[0], T=h[1], C=h[2]))
    if hat == 'straw': p, t, u = strawhat(B); head.append(dict(mat=hatmat, P=p, T=t, UV=u))
    if hat == 'wrap': p, t, u = headwrap(B, seed, .008 if detail >= .5 else .013); head.append(dict(mat=hatmat, P=p, T=t, UV=u))
    head += list(extra_head); MH = np.array([M[BI['head']] for M in Ms]); save(name, parts, head, MH, 0 if still else (fps if not loop else -fps), Ms); return parts, head, MH
def hemtube(p, r, sides, flat):
    t = np.roll(p, -1, 0)-np.roll(p, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True)+1e-9; c = p.mean(0); u = p-c; u -= t*np.sum(u*t, 1, keepdims=True); u /= np.linalg.norm(u, axis=1, keepdims=True)+1e-9; v = np.cross(t, u); a = np.arange(sides)*2*np.pi/sides; w = 2.0 if flat else 1.; return (p[:, None]+r*(u[:, None]*np.cos(a)[None, :, None]+w*v[:, None]*np.sin(a)[None, :, None])).reshape(-1, 3)
def save(name, parts, head, MH, fps, Ms=None):
    D = dict(fps=fps, MH=MH.astype(np.float32), meta=np.array(['b|'+p['mat'] for p in parts]+['h|'+p['mat'] for p in head]))
    if Ms is not None: D['bones'] = np.array(Ms, np.float32)
    for i, p in enumerate(parts+head):
        for k in ('X', 'P', 'T', 'C', 'UV'):
            if p.get(k) is not None: v = np.asarray(p[k]); D['%d%s' % (i, k)] = v.astype(np.uint32 if k == 'T' else np.float32)
    np.savez(OUT+name+'.npz', **D); print('%-12s %d frames, body %d head %d triangles' % (name, len(MH), sum(len(p['T']) for p in parts), sum(len(p['T']) for p in head)), flush=True)
def still_parts(name, fr=0):
    """one frame as plain lume parts"""
    z = np.load(OUT+name+'.npz' if not name.endswith('.npz') else name); o = []; M = z['MH'][fr]
    for i, m in enumerate(z['meta']):
        w, m = str(m).split('|'); P = z['%dX' % i][fr] if w == 'b' else xform(z['%dP' % i], M); o.append(dict(P=P, I=z['%dT' % i], N='smooth', mat=m, **{k: z['%d%s' % (i, k)] for k in ('UV', 'C') if '%d%s' % (i, k) in z.files}))
    return o
