"""wardrobe, hair, skin paint (build time only)"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, math, lume, figure as f
from figure import A, unit, BI, ARM, LEG, rx, ry, rz, eul, mix
from lume import fbm, icosphere, lathe, tube, TRS, xform, join
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE+'/assets/'; os.makedirs(OUT, exist_ok=True)
TONE = dict(deep='#4a2c1c', dark='#63402a', brown='#84553a', tan='#a8734d', olive='#bd8a62', fair='#d8a988', pale='#e3bca2')
HAIR = dict(black=(.055, .045, .042), brown=(.17, .10, .06), red=(.42, .19, .08), blond=(.66, .50, .30), grey=(.62, .60, .57), white=(.86, .84, .80), salt=(.34, .33, .32))
hx = lambda s: np.array([int(s[i:i+2], 16)/255 for i in (1, 3, 5)])
# ------------------------------------------------------------------ clothes
def shirt(B, mat, sleeve=('farm', .22), ease=.026, hem=-.09, neck=.070, cell=.018, cutx=(), **k):
    J, s = B.J, B.k; on = ['pelvis', 'lumbar', 'chest']+[b+n for n in 'RL' for b in ('uarm', 'farm', 'farmT')]; e = {'pelvis': ease*.9*s, 'lumbar': ease*1.35*s, 'chest': ease*.62*s, 'uarm': ease*.66*s, 'farm': ease*.62*s, 'farmT': ease*.5*s}
    return f.Garment(B, mat, on, e, [('plane', J['pelvis']+A(0, 0, hem*s), (0, 0, -1)), ('ball', J['neck']+A(0, .030*s, .045*s), neck*s, A(1.02, 1.12, .95)), ('limb', sleeve[0]+'R', sleeve[1]), ('limb', sleeve[0]+'L', sleeve[1])]+list(cutx), cell=cell, kk=.03*s, thick=k.pop('thick', .022), stretch=k.pop('stretch', (.035, .05)), pins=[(0, lambda P: np.abs(P[:, 2]-J['neck'][2]) < .035*s, .05)], **k)
def vest(B, mat, ease=.034, hem=-.05, cell=.02, cutx=(), thick=.02, **k):
    J, s = B.J, B.k; return f.Garment(B, mat, ['pelvis', 'lumbar', 'chest'], {'*': ease*s}, [('plane', J['pelvis']+A(0, 0, hem*s), (0, 0, -1)), ('ball', J['neck']+A(0, .05*s, .02*s), .085*s), ('ball', J['uarmR']+A(.05*s, 0, 0), .085*s), ('ball', J['uarmL']-A(.05*s, 0, 0), .085*s)]+list(cutx), cell=cell, thick=thick, **k)
def trousers(B, mat, leg=('shank', .80), ease=.022, cell=.018, waist=.085, **k):
    J, s = B.J, B.k; on = ['pelvis', 'lumbar']+[b+n for n in 'RL' for b in ('thigh', 'shank')]; z = J['pelvis'][2]+waist*s
    return f.Garment(B, mat, on, {'pelvis': .010*s, 'lumbar': .008*s, 'thigh': ease*s, 'shank': ease*1.15*s}, [('plane', A(0, 0, z), (0, 0, 1)), ('limb', leg[0]+'R', leg[1]), ('limb', leg[0]+'L', leg[1])], cell=cell, kk=.016*s, thick=.005, stretch=k.pop('stretch', (.02, .06)), pins=[(0, lambda P: P[:, 2] > z-.03*s, 1.)], **k)
def frock(B, mat, hem=.02, flare=.30, waist=.118, ease=.012, sleeves=None, cell=.016, bulge=.85, depth=.86, neck=.078, arm=.066, cutx=(), **k):
    """dress: bodice and a wide skirt in one sheet. hem: height above the knee"""
    J, s = B.J, B.k; on = ['pelvis', 'lumbar', 'chest']; cuts = []; zt = J['lumbar'][2]+.065*s; zh = J['shankR'][2]+hem*s; q = np.zeros(f.NQ); q[0] = 2; q[1:4] = (0, .004, zt); q[4:9] = (waist*s, flare*s, zt-zh+.05*s, depth, bulge); q[9] = .035*s; q[11:20] = np.eye(3).ravel(); q[21:24] = (0, 0, (zt+zh)/2); q[20] = math.hypot((zt-zh+.05*s)/2, flare*s)+.02
    cuts = [('plane', A(0, 0, zh), (0, 0, -1)), ('ball', J['neck']+A(0, .035*s, .035*s), neck*s, A(1.05, 1.1, 1.05))]
    if sleeves: on += [b+n for n in 'RL' for b in ('uarm', 'farm', 'farmT')]; cuts += [('limb', sleeves[0]+n, sleeves[1]) for n in 'RL']
    else: cuts += [('ball', J['uarm'+n]+m*A(.046*s, 0, 0), arm*s, A(.9, 1.1, 1.25)) for n, m in (('R', 1), ('L', -1))]
    cuts += list(cutx)
    return f.Garment(B, mat, on, {'*': ease*s, 'uarm': (ease+.005)*s, 'farm': (ease+.007)*s, 'farmT': (ease+.006)*s}, cuts, cell=cell, kk=.025*s, thick=k.pop('thick', .006), extra=q[None], stretch=k.pop('stretch', (.05, .02)), pins=[(0, lambda P: (P[:, 2] > J['uarmR'][2]+.02*s), .25), (0, lambda P: np.abs(P[:, 2]-zt) < .012*s, .12)], **k)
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
def hairdo(B, style, col, detail=1., seed=0, near=False):
    r = np.random.default_rng(seed); u = B.hs; HC = B.HC; h = lambda x, y, z: HC+u*A(x, y, z); rows = []; col = np.asarray(col, float); k = .012*u
    def ell(c, rad, op=0, kk=None): q = np.zeros(f.NQ); q[0] = 1; q[1:4] = c; q[4:7] = u*np.asarray(rad, float); q[9] = kk or k; q[10] = op; q[11:20] = np.eye(3).ravel(); q[21:24] = c; q[20] = q[4:7].max(); rows.append(q)
    def cone(a, b, r1, r2, kk=None): q = np.zeros(f.NQ); q[1:4] = a; q[4:7] = b; q[7] = r1*u; q[8] = r2*u; q[9] = kk or k; q[21:24] = (a+b)/2; q[20] = np.linalg.norm(b-a)/2+max(r1, r2)*u; rows.append(q)
    off = dict(short=.007, afro=.030, bigafro=.066, bunches=.007, bun=.009, long=.012, bob=.016, puff=.007 if not near else .011, locs=.012, fringe=.006, crop=.004 if not near else .0075, studio=.042, swept=.013)[style]; ell(h(0, -.016, .030), (.0745+off, .096+off, .088+off*1.05)); ell(h(0, -.038, -.022), (.062+off*.8, .064+off*.8, .058+off*.5))
    if style == 'swept': ell(h(0, .030, .085), (.060, .066, .040))
    if style in ('long', 'bob'):
        ln = .20 if style == 'long' else .045
        for m in (1, -1): cone(h(m*.064, -.02, -.01), h(m*.070, -.030, -.05-ln*.8), .032, .024)
        cone(h(0, -.075, 0), h(0, -.088, -.05-ln), .052, .040); cone(h(.035, -.07, 0), h(.045, -.08, -.05-ln), .040, .026); cone(h(-.035, -.07, 0), h(-.045, -.08, -.05-ln), .040, .026)
    big = style in ('afro', 'bigafro', 'studio')
    if not big and style != 'fringe': ell(h(0, .030, .031), (.0605+off*.8, .053+off*.8, .060+off*.8), 0, .02*u)
    ell(h(0, .092+off*(.4 if not big else .7), (-.022 if not near else -.013) if not big else -.014), (.064+off*(.25 if not big else 1.0), .070+(.012 if big else 0), .074+(.004 if big else 0)), 1, .010*u); ell(h(.082+off, .012, -.030), (.026+off, .030, .040), 1); ell(h(-.082-off, .012, -.030), (.026+off, .030, .040), 1)
    if style in ('afro', 'bigafro', 'studio', 'puff', 'bunches'): [ell(h(m*(.080+off), .050, -.045), (.052+off, .046, .062), 1, .008*u) for m in (1, -1)]
    if style == 'fringe': ell(h(0, .02, .085), (.080, .10, .062), 1)
    if style == 'bun': ell(h(0, -.075, .098), (.040, .038, .036))
    if style == 'puff': ell(h(0, -.050, .130), (.074, .070, .060), 0, .006*u)
    if style == 'bunches': [ell(h(m*.093, -.032, .066), (.056, .054, .056), 0, .004*u) for m in (1, -1)]
    Q = np.array(rows); c = .0036 if style == 'studio' or near else .0085 if detail > .45 else .012*max(u, .8); P, F = f.nets(Q, c, relax=3); N = f.grad(P, Q); fz = style in ('studio', 'afro', 'bigafro', 'bunches', 'puff', 'short', 'crop'); P = P+N*(fbm(P*(130 if style == 'studio' else 75 if fz else np.array([95, 95, 14.])), 3)*((.0055 if not (near and style in ('crop', 'short')) else .0022) if fz else .0045)*u+(fbm(P*230, 2, seed=9)*.0035*u if style == 'studio' else 0))[:, None]; T = f.tris(P, F); C = np.clip(col*(1+(.7 if not near else .25)*fbm(P*90, 3, seed=2)[:, None]), 0, 1); out = [(P, T, C)]
    n = int(dict(short=500 if not near else 6000, afro=1500, bigafro=2600, bunches=2400, bun=900, long=900, bob=900, puff=1900 if not near else 9000, locs=0, fringe=250, crop=200 if not near else 6000, studio=12000, swept=1500 if not near else 6000)[style]*detail)
    if n:
        a = np.linalg.norm(np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]), axis=1); 
        if style == 'bunches': a *= np.where(np.abs(P[T].mean(1)[:, 0]-HC[0]) > .058*u, 6., .25)
        t = r.choice(len(T), n, p=a/a.sum()); w = r.dirichlet((1, 1, 1), n); R = (P[T[t]]*w[..., None]).sum(1); D = (N[T[t]]*w[..., None]).sum(1); ok = f.sdf(R, B.Q0) > .0012*u; t, w, R, D = t[ok], w[ok], R[ok], D[ok]; n = len(R); fine = near and style in ('puff', 'afro', 'crop', 'short')
        if style == 'swept': o = (R-h(.02, -.045, .10))/u; D = np.stack([o[:, 0]*1.0, o[:, 1]*1.0+.02, o[:, 2]*.8-.02], 1); NN = N[T[t]].mean(1); D = unitn(D); D = unitn(D-NN*np.sum(D*NN, 1, keepdims=True)+1e-6); D = unitn(D+NN*.16+r.normal(0, .09, (n, 3)))*r.uniform(.022, .042, (n, 1))*u; out.append(strands(R-NN*.002, D, 5, .0005*u, r, .06, .16, colour=np.clip(col*1.2+.01, 0, 1)))
        elif style in ('long', 'bob', 'bun', 'fringe'): D = D*.35+A(0, -.1, -1)*(1 if style != 'bun' else .2); D = unitn(D)*r.uniform(.02, .06, (n, 1))*u; out.append(strands(R, D, 4, .0009*u, r, .16, .05, colour=np.clip(col*1.25+.02, 0, 1)))
        else: ln = (.45 if fine and style == 'puff' else 1)*dict(short=.010, crop=.006, afro=.020, bigafro=.030, bunches=.027, puff=.026, studio=.015)[style]; out.append(strands(R-D*.003, unitn(D+r.normal(0, .35, (n, 3)))*r.uniform(.5, 1.25, (n, 1))*ln*u, 5 if not fine else 3, (.00125 if style != 'studio' and not fine else .00075)*u, r, .55 if style != 'studio' and not fine else .95, 0., colour=np.clip(col*1.3+.02, 0, 1)))
    if style == 'locs':
        for i in range(int(46*max(detail, .5))):
            a = r.uniform(-2.5, 2.5)-math.pi/2; e = r.uniform(.1, 1.1); d = A(math.cos(a)*math.cos(e), math.sin(a)*math.cos(e), math.sin(e)); s0 = h(0, -.016, .03)+u*d*A(.078, .098, .092); s1 = s0+u*A(d[0]*.03, d[1]*.03-.01, -.05); L = r.uniform(.12, .20); q = np.array([s0, (s0+s1)/2+u*d*.012, s1, s1+u*A(d[0]*.01, d[1]*.01, -L*.5), s1+u*A(d[0]*.004, d[1]*.004, -L)]); p, t, _ = tube(q, u*.0075, 6); p = p+(fbm(p*160, 2)*.002)[:, None]; out.append((p, t, np.tile(np.clip(col*r.uniform(.8, 1.5), 0, 1), (len(p), 1))))
    return merge(out)
def unitn(v): return v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
def merge(L):
    k = 0; P, T, C = [], [], []
    for p, t, c in L: P.append(p); T.append(np.asarray(t)+k); C.append(c); k += len(p)
    return np.concatenate(P).astype(np.float32), np.concatenate(T).astype(np.uint32), np.concatenate(C).astype(np.float32)
# ------------------------------------------------------------------ skin
def paint(P, B, dom, tone, beard=None, bare=True, shoe=None, browcol=(.06, .045, .04), old=0., near=False):
    c = np.tile(hx(TONE[tone]), (len(P), 1)); lum = c[0].mean(); q = (P-B.HC)/B.hs; n = fbm(P*26, 3, seed=5)[:, None]; c = c*(1+.06*n)+np.array([.03, -.005, -.01])*fbm(P*60, 2, seed=8)[:, None]; hd = (q[:, 2] > -.125) & np.isin(dom, [BI['head'], BI['neck']]); G = lambda x, y, z, r: np.exp(-(((q[:, 0]-x)**2+(q[:, 1]-y)**2+(q[:, 2]-z)**2)/r**2))*hd
    red = sum(G(m*.04, .07, -.03, .022) for m in (1, -1))+.7*G(0, .105, -.028, .014)+.8*sum(G(m*.08, 0, -.01, .028) for m in (1, -1)); c = c*(1+red[:, None]*np.array([.10, -.06, -.08])); cz = 1-.13*B.ch; mo = B.mouth; X_ = np.clip(q[:, 0]/mo.xc, -1, 1); k_ = 1-np.abs(X_)**2.2; zc = mo.z(X_); up_ = zc+(.42*mo.o+.0068*mo.lp**.8*(1-.16*np.exp(-(X_/.16)**2)))*k_+.0006; lo_ = zc-(1.*mo.o+.0088*mo.lp**.8)*k_-.0006; ss = lambda v, e: np.clip(v/e+.5, 0, 1); lip = ss(up_-q[:, 2], .0016)*ss(q[:, 2]-lo_, .0022)*(np.abs(q[:, 0]) < mo.xc*1.02)*(q[:, 1] > .055)*hd; lc = np.array([.88, .64, .62]) if lum > .42 else np.array([1.02, .80, .80]); c = c*(1-lip[:, None])+lip[:, None]*(c*lc); dep = mo.y(q[:, 0])-q[:, 1]; ml = np.maximum(np.exp(-((q[:, 2]-zc+.28*mo.o*k_)/(.0011+.25*mo.o*k_))**2)*(np.abs(X_) < .98), ss(dep-.0068, .002)*(np.abs(q[:, 2]-zc+.3*mo.o) < .0009+.95*mo.o*k_))*lip; c = c*(1-ml[:, None])+ml[:, None]*c*np.array([.22, .10, .10])
    br = np.zeros(len(P))
    for m in (1, -1): x = q[:, 0]*m; br = np.maximum(br, np.exp(-((x-.030)/.0165)**4-((q[:, 2]-.0185-.05*(x-.012)*(x < .034)+.25*np.maximum(x-.034, 0))/.0036)**2)*(q[:, 1] > .05)*hd); sk = G(m*.0315, .082, -.004, .016); c *= 1-.20*sk[:, None]; ex = (q[:, 0]*m-.0318)/.0122; ez = q[:, 2]+.0060-.0043*np.sqrt(np.clip(1-ex**2, 0, 1)); la = np.exp(-((ez-.0002)/.0011)**2)*(np.abs(ex) < 1.12)*(q[:, 1] > .068)*hd; c *= 1-.80*la[:, None]
    kb = .45 if near else .85; c = c*(1-kb*br[:, None])+kb*br[:, None]*np.asarray(browcol)
    if beard is not None: b = np.clip((-.036*cz-q[:, 2])/.012, 0, 1)*np.clip((q[:, 1]-.005)/.02, 0, 1)*hd*(1-lip)*np.clip((q[:, 2]+.118)/.01, 0, 1); b = np.maximum(b, np.exp(-(q[:, 0]/.026)**4-((q[:, 2]+.0475*cz)/.0055)**4)*(q[:, 1] > .07)*hd); b *= np.clip(.85+.5*n[:, 0], 0, 1); c = c*(1-b[:, None])+b[:, None]*np.asarray(beard)
    hand = np.isin(dom, [BI[a+s] for s in 'RL' for a in ('hand', 'f1', 'f2', 'f3', 'f4', 'g1', 'g2', 'g3', 'g4', 'th', 'thd')])
    if lum < .5:   # paler palms and soles on dark skin
        for s, m in (('R', 1), ('L', -1)): M = B.rest['hand'+s]; l = (P-M[:3, 3]) @ M[:3, :3]; k = np.clip(l[:, 0]*m/.006+.3, 0, 1)*hand*(np.sign(P[:, 0]) == m); c = c*(1-.5*k[:, None])+.5*k[:, None]*np.array([.80, .58, .47])
    if shoe is not None: k = np.isin(dom, [BI['footR'], BI['footL']]) & (P[:, 2] < .075*B.k); c[k] = np.asarray(shoe)*(1+.1*n[k])
    return np.clip(c, 0, 1).astype(np.float32)
def eyes(B, iris=(.16, .09, .05), sub=2, lid=0., gaze=(0, 0)):
    sp, st = icosphere(sub+1); out = []
    for m in (1, -1): c = B.HC+B.hs*A(m*.0312, .0738, -.0046); d = sp @ np.linalg.qr(np.eye(3))[0]; R_ = rz(gaze[0]-m*1.5)@rx(gaze[1]); g = sp@R_[:, 1]; C = np.where((g > .977)[:, None], (.012, .01, .01), np.where((g > .955)[:, None], np.asarray(iris)*1.25, np.where((g > .868)[:, None], iris, np.where((g > .852)[:, None], np.asarray(iris)*.45, (.80, .765, .735))))); out.append((c+sp*.0128*B.hs, st, C))
    return merge(out)

def brows(B, col, seed=0, n=130, thick=1.):
    r = np.random.default_rng(seed); q = []; D = []; lift = .0015*B.mouth.s
    for m in (1, -1): x = .0125+.036*r.random(n)**.9; e = r.normal(0, 1, n)*.0019*np.clip((.052-x)/.02, .35, 1)*thick; z = .0190+lift+.06*(x-.012)*(x < .034)+(x >= .034)*(.0013-.28*(x-.034))+e; q.append(np.stack([m*x, 0*x+.088, z], 1)); a = np.clip((x-.012)/.02, 0, 1); D.append(np.stack([m*(.45+.6*a), -.10-.35*a, .95-1.05*a], 1)+r.normal(0, .12, (n, 3)))
    P = np.concatenate(q)*B.hs+B.HC; P = f.project(P, B.Q0, .0003, .04, 10); D = unitn(np.concatenate(D))*r.uniform(.005, .009, (2*n, 1))*B.hs; N = f.grad(P, B.Q0); D = D-N*np.sum(D*N, 1, keepdims=True)*.9+N*.0008; return strands(P, D, 3, .00023*B.hs, r, .05, .02, colour=np.asarray(col))
def teeth(B):
    """upper row, a curved strip just behind the lips"""
    mo = B.mouth; W = np.cumsum([0, .0084, .0066, .0076, .0068, .0068])*.96; n = 12; X = []; C = []; Z = []; Y = []
    xs = np.unique(np.concatenate([np.linspace(a, b, n) for a, b in zip(W[:-1], W[1:])])); xs = np.r_[-xs[:0:-1], xs]; ax = np.abs(xs); i = np.clip(np.searchsorted(W, ax, side='right')-1, 0, 4); u = (ax-W[i])/(W[i+1]-W[i]); ln = np.array([.0098, .0088, .0096, .0084, .0078])[i]; edge = np.abs(2*u-1); P = []
    top = mo.z0+.42*mo.o+.0030
    for v in np.linspace(0, 1, 7): z = top+.0068*mo.s*(ax/mo.xc)**1.7*.75-v*(ln-.0010*edge**4*v-.0002); y = mo.y(ax*.93)-.0044-.0011*edge**6-.0010*v*v; P.append(np.stack([xs, y, z], 1)); C.append(np.clip(np.array([.93, .90, .84])*(1-.40*edge[:, None]**10)*(1-.25*(1-v)**3)*(1-.35*np.clip(ax/.034, 0, 1)[:, None]**2), 0, 1))
    m = len(xs); k = np.arange(7*m).reshape(7, m); a, b, c, d = k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]; T = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]); return np.concatenate(P)*B.hs+B.HC, T, np.concatenate(C)
def knitcap(B, n=220, rows=46, ribs=44, seed=0):
    """soft hand-knitted cap with a turned-up edge"""
    u = B.hs; a = np.arange(n)*2*np.pi/n; ca, sa = np.cos(a), np.sin(a); out = []; fold = .034; prof = [(1., v) for v in np.linspace(0, 1, rows)]
    def ring(t, d, rib):   # t: 0 brow .. 1 crown
        th = t*math.pi/2; r = np.cos(th)**.62 if t < .9999 else 0.; z = .001+.112*math.sin(th)**1.05; w = .0052*rib*np.abs(np.cos(ribs/2*a))**.7; slouch = .010*math.sin(math.pi*t); return np.stack([(.0800+d+w)*r*sa, (.1010+d+w)*r*ca-.016-slouch*t, z+.030+.010*ca*(1-t)+(.004*np.sin(3*a+1)*t)], 1)
    for v in np.linspace(0, 1, 16): out.append(ring(.0+.30*(1-v), .0075+.0055*math.sin(math.pi*min(v*1.3, 1))**.5, 1.)-np.array([0, 0, .016]))      # the turned-up edge, from its upper rim down
    for v in np.sin(np.linspace(0, 1, rows)*np.pi/2): out.append(ring(v, .004-.003*(v < .02), .75*(1-.6*v))-np.array([0, 0, .016]))
    P = np.concatenate(out); k = len(out); i = np.arange(n*k).reshape(k, n); j = np.roll(i, -1, 1); T = np.concatenate([np.stack([i[:-1], j[1:], j[:-1]], -1).reshape(-1, 3), np.stack([i[:-1], i[1:], j[1:]], -1).reshape(-1, 3)]); UV = np.stack([np.tile(a/(2*np.pi)*.56, k), np.repeat(np.arange(k)*.004, n)], 1); return P*u+B.HC, T, UV
