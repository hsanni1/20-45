"""Bakes roads.npz (meshes) and place.npz (matrices of the repeated modules). python3 build_roads.py"""
from rgeo import *
from film import camera as K
from lume import save_asset, icosphere, fbm, scatter_mats
rng = np.random.default_rng(12); Bag = kit.Bag; B = {k: Bag() for k in ('hwy', 'decks', 'ribs', 'piers', 'ground', 'near')}; PL = {}
ALL = [(l, w) for l, w in L.ROADS]+[(r, 8.) for r in RAMPS]
WHITE, WARM, COOL, SAND, GREY = (1, 1, 1), (1., .97, .92), (.93, .96, 1.), (.98, .95, .90), (.84, .85, .87)
TONE = dict(main=(.86, .87, .88), cross=WARM, right=COOL, far=SAND, helix=WHITE, far2=GREY, ramp_a=WHITE, ramp_b=WARM)
def S_of(lane, a=0., b=None, step=1): b = lane.len if b is None else b; s = lane.S[(lane.S >= a-1e-6) & (lane.S <= b+1e-6)]; q = s[::step]; return q if q[-1] == s[-1] else np.r_[q, s[-1]]
def hfac(lane, w, s, sd):
    """height of the parapet, 0..1: none where the edge lies on another deck at the same level"""
    P = lane.at(s, sd*(w/2-.35)); cut = np.zeros(len(s), bool)
    for o, wo in ALL:
        if o is lane: continue
        off, so, dz = side(o, P); cut |= (np.abs(off) < wo/2-.05) & (np.abs(dz) < 1.3) & (so > -1) & (so < o.len+1)
    d = np.array([np.abs(s[cut]-x).min() if cut.any() else 99. for x in s]); return L.sm(1.5, 7., d)
# ---------------------------------------------------------------- piers: where
def clear(lane, w, s, foot=2.4):
    p = lane.at(s); q = p[None]
    for o, wo in ALL:
        if o is lane or o.name == 'helix': continue
        off, so, dz = side(o, q)
        if abs(off[0]) < wo/2+foot+.6 and 0 < so[0] < o.len and o.at(so[0])[2] < p[2]+1.: return False
    if dist_to(L.MAGLEV, q)[0][0] < 3.4+foot: return False
    if math.hypot(p[0]-182, p[1]-384) < 27+foot: return False
    return all(math.hypot(p[0]-t[0], p[1]-t[1]) > t[3]*1.15+foot for t in L.TOWERS2)
def pier_s(lane, w, step=48., s0=14.):
    out = []; s = s0
    while s < lane.len-10:
        for d in sorted(np.arange(-14, 46, 1.5), key=abs):
            if s+d < lane.len-6 and s+d > (out[-1]+16 if out else 4) and clear(lane, w, s+d): out.append(s+d); break
        else: s += 30; continue
        s = out[-1]+step
    return np.array(out)
PS = {l.name: pier_s(l, w, dict(cross=52, right=46, far=56, far2=56).get(l.name, 40.)) for l, w in ALL if l.name not in ('main', 'helix')}
for k, v in PS.items(): print(k, 'piers', len(v), 'spans', np.diff(v).min().round(), np.diff(v).max().round())
# ---------------------------------------------------------------- decks
def deck(lane, w, tex, Lt, s, depth, tone, bag, lines=True):
    n = len(s); h = [hfac(lane, w, s, k) for k in (-1, 1)]; e = w/2-.58; full = w; kk = 1/Lt; up0 = 0 if lane.name != 'cross' else 0.
    bag.add(tex, (lambda q: q[:3])(q := loft(lane, s, [(-e, up0), (e, up0)], kk, uv=lambda x: x/full+.5)), C=None, UV=q[3])
    for j, sd in enumerate((-1, 1)):
        f = h[j][:, None]; o = np.array([w/2-.60, w/2-.52, w/2-.44, w/2-.36, w/2-.20, w/2-.07, w/2, w/2+.02, w/2-.10]); z = np.array([0, .30, .74, .86, .90, .82, .60, -.30, -.52]); zz = np.where(z > 0, z*f, z)+0.; pr = np.stack([np.broadcast_to(o*sd, (n, 9)), zz], -1); pr = pr if sd > 0 else pr[:, ::-1]; q = loft(lane, s, pr); bag.add('comp', q[:3], C=np.array(tone)*.5+.5, UV=q[3])
        if lines:
            ok = h[j] > .98; run = np.flatnonzero(np.diff(np.r_[0, ok, 0]))
            for a, b in zip(run[::2], run[1::2]):
                if b-a > 2: q = loft(lane, s[a:b], np.array([(w/2-.485, .53), (w/2-.475, .59)])[::1 if sd > 0 else 1]*[sd, 1] if sd > 0 else np.array([(w/2-.475, .59), (w/2-.485, .53)])*[sd, 1]); P, I, N, U = q; bag.add('line', (P-N*-.012, I, N)); q = loft(lane, s[a:b], [(sd*(w/2-.2)-.022, 1.12), (sd*(w/2-.2)+.022, 1.12), (sd*(w/2-.2)+.022, 1.07), (sd*(w/2-.2)-.022, 1.07)], closed=True); bag.add('steel', q[:3])
    tone = (1., 1., 1.) if lane.name == 'cross' else tone; d = np.asarray(depth(s))[:, None]*np.ones((1, 1)); hw = [(.5*w-.10, None, -.52), (.42*w, None, -.60), (.325*w, None, -.74), (.29*w, None, -.98), (.255*w, .45, -.3), (.215*w, .93, 0), (.185*w, 1., 0)]
    right = [np.stack([np.full(n, a), (z if k is None else np.minimum(-k*d[:, 0]+(z if k < .9 else 0), -1.0))*np.ones(n)], -1) for a, k, z in hw]; pr = np.stack(right+[r*[-1, 1] for r in right[::-1]], 1); q = loft(lane, s, pr, crease=50); bag.add('conc', q[:3], C=tone, UV=q[3]); return h
def depth_fn(name, d0, d1): ps = PS.get(name, np.array([1e9])); return lambda s: d0+d1*np.exp(-(np.abs(np.asarray(s, float)[..., None]-ps).min(-1)/11.)**2)
DEP = {}
for lane, w in ALL:
    nm = lane.name
    if nm == 'main': continue
    DEP[nm] = depth_fn(nm, dict(helix=.95, ramp_a=1.35, ramp_b=1.35).get(nm, 2.0), 0 if nm == 'helix' else .5 if 'ramp' in nm else 1.15); step = 2 if nm in ('far', 'far2') else 1; tex, Lt = dict(cross=('r15', 40.), far=('r15', 40.), far2=('r15', 40.), right=('r12', 40.), helix=('r8', 24.)).get(nm, ('ramp', 24.)); s = S_of(lane, step=step); deck(lane, w, tex, Lt, s, DEP[nm], TONE[nm], B['decks'])
    # ribs under the wings
    gap = dict(cross=3., right=3., helix=3.27, far=5., far2=5.).get(nm, 4.); S = np.arange(gap/2, lane.len, gap); D = DEP[nm](S); fr = lane.mats(S)
    for i, (x, dd) in enumerate(zip(S, D)):
        M = fr[i]
        if nm in ('cross', 'right'): p = M[:3, 3][None]; _, wj, pl = level(p[None, :]); M = M.copy(); M[2, 3] += float(np.ravel(wj)[0]*(np.ravel(pl)[0]-p[0, 2]))
        for sd in (-1, 1):
            pts = np.array([(.485*w, -.46), (.485*w, -.70), (.40*w, -.92), (.33*w, -1.0-.12*dd), (.275*w, -.42*dd-.45), (.232*w, -.80*dd), (.225*w, -.80*dd), (.25*w, -.55), (.33*w, -.55)])*[sd, 1]; B['ribs'].add('comp2' if nm == 'cross' else 'concb', plate(pts, .22 if nm == 'cross' else .20, .025), M, C=TONE[nm])
# ---------------------------------------------------------------- piers: how
def pier(lane, w, s, bag, tone, lean=.0):
    M = lane.mats(s)[0]; p = M[:3, 3]; d = float(DEP[lane.name](s)); H = p[2]-G; top = -d+.06; g = -H; T = lambda P: np.asarray(P, float); hw = .185*w; nn = 12 if lane.name in ('far', 'far2') else 20; a = top-g; k = max(a*.42, a-13.); f = g+k
    if lane.name.startswith('ramp') or a < 5.5: # one tulip stem
        z = np.linspace(0, 1, 12); pth = np.c_[0*z, 0*z, g+a*z]; A = .62+.35*(1-z)**3+(hw-.65)*z**5+.1; bag.add('concb', limb(pth, A, .55+.2*(1-z)**3, n=20)[:3], M, C=tone)
    else:
        z = np.linspace(0, 1, 10); st = np.c_[0*z, 0*z, g+(k+1.6)*z]; bag.add('concb', limb(st, 1.05+.55*(1-z)**2.5+.55*z**3, .85+.35*(1-z)**2.5, n=nn+2)[:3], M, C=tone)
        for sd in (-1, 1): pth = bez([(sd*.42, 0, f), (sd*.75, 0, f+.35*(top-f)), (sd*(hw+.9), 0, f+.62*(top-f)), (sd*(hw+.05), 0, top)], 14); z = np.linspace(0, 1, 14); bag.add('concb', limb(pth, .72-.20*np.sin(np.pi*z)+.1*z, .80-.22*np.sin(np.pi*z), n=nn)[:3], M, C=tone)
        bag.add('steel', rbox((0, 0, top-.10), (hw+.5, .7, .10), .03), M)
    bag.add('concb', limb([(0, 0, g-.3), (0, 0, g+.45), (0, 0, g+.62)], [2.3, 2.3, 2.05], [2.0, 2.0, 1.75], n=28)[:3], M, C=(.85, .84, .82)); bag.add('dark', rbox((0, -1.28 if a > 5.5 else -.80, g+1.75), (.42, .10, 1.05), .03), M); bag.add('line', rbox((0, -1.40 if a > 5.5 else -.92, g+2.95), (.22, .02, .035), .01), M)
for lane, w in ALL:
    if lane.name in PS:
        for s in PS[lane.name]: pier(lane, w, s, B['piers'], np.array(TONE[lane.name])*.97)
# ---------------------------------------------------------------- HWY
s1 = S_of(HWY, 0, 1420); s2 = S_of(HWY, s1[-1], None, 3); hb = B['hwy']
for s, det in ((s1, 1), (s2, 0)):
    n = len(s); o = 18.35
    for sd in (-1, 1):
        q = loft(HWY, s, [(2.52, 0), (o, 0)] if sd > 0 else [(-o, 0), (-2.52, 0)], 1/40, uv=lambda x: x/38+.5); hb.add('hwy', q[:3], UV=q[3])
        f = hfac(HWY, 38., s, sd)[:, None]; a = np.array([18.32, 18.36, 18.46, 18.60, 18.62, 18.78, 18.95, 19.05, 19.16, 19.22, 19.02, 18.6]); z = np.array([0, .16, .44, .74, .84, .92, .88, .70, .20, -.34, -.62, -.80]); zz = np.where(z > 0, z*f, z); pr = np.stack([np.broadcast_to(a*sd, (n, 12)), zz], -1); q = loft(HWY, s, pr if sd > 0 else pr[:, ::-1]); hb.add('comp', q[:3], UV=q[3])
        ok = f[:, 0] > .98; run = np.flatnonzero(np.diff(np.r_[0, ok, 0]))
        for i, j in zip(run[::2], run[1::2]):
            if j-i > 2: l = np.array([(18.55, .60), (18.572, .66)])*[sd, 1]; q = loft(HWY, s[i:j], l if sd > 0 else l[::-1]); hb.add('line', (q[0]+q[2]*.012, q[1], q[2]))
        # median kerb: low, sculpted, light line on the traffic side
        m = np.array([(2.10, .10), (2.12, .36), (2.20, .44), (2.34, .46), (2.45, .40), (2.52, .22), (2.60, 0.)]); q = loft(HWY, s, m if sd > 0 else m[::-1]*[-1, 1]); hb.add('comp', q[:3], UV=q[3]); l = np.array([(2.487, .30), (2.512, .245)]); q = loft(HWY, s, l if sd > 0 else l[::-1]*[-1, 1]); hb.add('line', (q[0]+q[2]*.010, q[1], q[2]))
    q = loft(HWY, s, [(-2.13, .13), (2.13, .13)], 1); hb.add('soil', q[:3], UV=q[3])
    if not det: q = loft(HWY, s, [(-2.0, .12), (-1.7, .42), (-.4, .50), (.6, .46), (1.7, .44), (2.0, .12)]); hb.add('hedge', q[:3])
    a = np.array([(18.7, -.78), (14.5, -1.05), (11.5, -1.35), (9.6, -2.3), (8.6, -2.42), (-8.6, -2.42), (-9.6, -2.3), (-11.5, -1.35), (-14.5, -1.05), (-18.7, -.78)]); q = loft(HWY, s, a, crease=50); hb.add('conc', q[:3], C=TONE['main'], UV=q[3])
for s in np.arange(20, 1420, 5.): # ribs under the wings
    M = HWY.mats(s)[0]; [hb.add('concb', plate(np.array([(18.5, -.76), (18.5, -.98), (14.5, -1.5), (11., -2.2), (9.5, -2.36), (9.6, -1.2), (14, -.9)])*[sd, 1], .26, .02), M, C=TONE['main']) for sd in (-1, 1)]
HP = [s for s in np.arange(30, 2400, 40.)]
for s in HP:
    M = HWY.mats(s)[0]
    for x in (-8.8, 8.8): z = np.linspace(0, 1, 9); B['piers'].add('concb', limb(np.c_[x+0*z, 0*z, -6.2+3.9*z], 1.0+1.4*z**3, .75+.25*z**3, n=20)[:3], M, C=TONE['main'])
    if s < 1300:
        for x in (-8.8, 8.8): B['piers'].add('concb', limb([(x, 0, -6.4), (x, 0, -5.75), (x, 0, -5.6)], [1.7, 1.7, 1.5], [1.4, 1.4, 1.2], n=20)[:3], M, C=(.85, .84, .82))
# light lines in the lanes: one mesh per speed
LINES = []
def strips(lane, off, v, a=0., b=None, step=1, name=None):
    s = S_of(lane, a, b, step); bag = Bag()
    for o in (off-.25, off+.25): q = loft(lane, s, [(o-.026, .008), (o+.026, .008)], 1/48., uv=lambda x: x*0+.5); bag.add('strip', q[:3], UV=q[3])
    return bag
STR = {}
for o, v in ((4.6, 46.), (8.4, 48.), (12.2, 51.5), (16., 56.)):
    for sd in (1, -1): STR['main|%g|%g' % (sd*o, sd*(v if sd > 0 else v+1.5))] = strips(HWY, sd*o, v, 0, 2600)
for i, (lane, w) in enumerate(L.ROADS):
    if lane.name == 'main': continue
    o = 1.9 if lane.name == 'helix' else 3.; v = (9., -9.) if lane.name == 'helix' else (20.+2*i, -(23.+1.5*i)); STR['%s|%g|%g' % (lane.name, o, v[0])] = strips(lane, o, v[0]); STR['%s|%g|%g' % (lane.name, -o, v[1])] = strips(lane, -o, v[1])
for r in RAMPS: STR['%s|0|25' % r.name] = strips(r, 0., 25.)
# ---------------------------------------------------------------- modules
MOD = {k: Bag() for k in ('glass', 'glass15', 'med0', 'med1', 'med2', 'gantry', 'lamp', 'bed0', 'bed1', 'tree0', 'tree1', 'tree2', 'tree3', 'cab', 'bench')}
def wind(b, hgt, x0, top):
    """4 m of glass wind screen standing on a barrier; x to the outside"""
    for y in (-2.,): b.add('alu', plate([(x0-.07, top-.04), (x0+.10, top-.04), (x0+.16+.10*hgt, top+hgt), (x0+.12+.10*hgt, top+hgt)], .05, .008), TRS((0, y, 0))); b.add('alu', rbox((x0+.02, y, top+.02), (.13, .09, .03), .01))
    P = np.array([(x0+.05, -1.94, top+.06), (x0+.05, 1.94, top+.06), (x0+.05+.10*hgt, 1.94, top+hgt-.02), (x0+.05+.10*hgt, -1.94, top+hgt-.02)]); b.add('pane', (P, np.array([[0, 1, 2], [0, 2, 3]]))); b.add('alu', tube([(x0+.06+.10*hgt, -2, top+hgt), (x0+.06+.10*hgt, 2, top+hgt)], .022, 8, cap=False)[:2] and smooth(tube([(x0+.06+.10*hgt, -2, top+hgt), (x0+.06+.10*hgt, 2, top+hgt)], .022, 8, cap=False)))
wind(MOD['glass'], 1.25, 18.80, .90); wind(MOD['glass15'], .95, 7.28, .88)
def blades(n, x, y, hmin, hmax, wd, seed, cols, z=.12, lean=.35):
    r = np.random.default_rng(seed); X = r.uniform(*x, n); Y = r.uniform(*y, n); d = fbm(np.c_[X*.9, Y*.9], 3, seed=seed); h = (hmin+(hmax-hmin)*np.clip(.5+.9*d+r.normal(0, .15, n), 0, 1)); a = r.uniform(0, 2*np.pi, n); t = np.c_[np.cos(a), np.sin(a)]; q = np.c_[-t[:, 1], t[:, 0]]; l = h*lean*r.uniform(.2, 1.4, n); P0 = np.c_[X, Y, np.full(n, z)]; s = wd*r.uniform(.7, 1.3, n)[:, None]; mid = P0+np.c_[t*(l*.35)[:, None], h*.62]; tip = P0+np.c_[t*l[:, None], h]; Q = np.c_[q*s, np.zeros(n)]; P = np.stack([P0-Q*.6, P0+Q*.6, mid+Q, mid-Q, tip], 1).reshape(-1, 3); i = np.arange(n)[:, None]*5; I = np.stack([i+[0, 1, 2], i+[0, 2, 3], i+[3, 2, 4]], 1).reshape(-1, 3); c = np.asarray(cols)[np.clip(((d*.9+.5)*len(cols)+r.normal(0, .5, n)).astype(int), 0, len(cols)-1)]*r.uniform(.8, 1.2, (n, 1)); Cc = np.repeat(c, 5, 0); Cc[0::5] *= .7; Cc[1::5] *= .7; N = np.repeat(np.c_[t*.5, np.ones(n)], 5, 0); N /= np.linalg.norm(N, axis=1, keepdims=True); return P, I, N, np.clip(Cc, 0, 1)
def leaves(C, R, n, size, seed, cols, flat=.8, shell=.55):
    """leaf quads (folded diamonds) in ellipsoid clumps: C (k,3), R (k,3)"""
    r = np.random.default_rng(seed); k = r.choice(len(C), n, p=np.prod(R, 1)**(2/3)/np.sum(np.prod(R, 1)**(2/3))); d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); rad = r.uniform(shell**3, 1, n)**(1/3); P0 = C[k]+d*R[k]*rad[:, None]; nn = d*.7+r.normal(0, .55, (n, 3))+[0, 0, .5]; nn /= np.linalg.norm(nn, axis=1, keepdims=True); t = np.cross(nn, r.normal(size=(n, 3))); t /= np.linalg.norm(t, axis=1, keepdims=True); b = np.cross(nn, t); s = size*r.uniform(.6, 1.3, n)[:, None]; P = np.stack([P0-t*s, P0-b*s*.45+nn*s*.12, P0+t*s, P0+b*s*.45+nn*s*.12], 1).reshape(-1, 3); i = np.arange(n)[:, None]*4; I = np.stack([i+[0, 1, 2], i+[0, 2, 3]], 1).reshape(-1, 3); N = np.repeat(nn*.6+d*.6, 4, 0); N /= np.linalg.norm(N, axis=1, keepdims=True); c = np.asarray(cols)[r.integers(len(cols), size=n)]*r.uniform(.75, 1.2, (n, 1))*1.42*(.70+.30*((rad-shell)/(1-shell)))[:, None]; return P, I, N, np.clip(np.repeat(c, 4, 0), 0, 1)
GR = [(.44, .60, .22), (.55, .68, .28), (.70, .74, .38), (.50, .66, .34), (.80, .76, .48)]
for i in range(3):     # 8 m of planted median, nothing higher than .5 m over the road
    b = MOD['med%d' % i]; q = blades(4200, (-2.02, 2.02), (-4, 4), .10, .36, .010, 40+i, GR); b.add('grass', q[:3], C=q[3]); r = np.random.default_rng(60+i)
    c = np.c_[r.uniform(-1.6, 1.6, 9), r.uniform(-3.8, 3.8, 9), np.full(9, .20)]; q = leaves(c, np.c_[r.uniform(.25, .5, 9), r.uniform(.3, .8, 9), r.uniform(.14, .24, 9)], 2600, .045, 70+i, [(.22, .33, .17), (.33, .43, .22), (.45, .50, .36)]); b.add('leaf', q[:3], C=q[3])
    n = 420; X = r.uniform(-1.9, 1.9, n); Y = r.uniform(-4, 4, n); k = fbm(np.c_[X*.8, Y*.5], 2, seed=80+i) > .02; q = leaves(np.c_[X, Y, r.uniform(.30, .44, n)][k], np.full((k.sum(), 3), .035), int(k.sum())*7, .030, 90+i, [(.93, .72, .20), (.95, .93, .88), (.66, .40, .68)][i:i+1]*2+[(.95, .90, .75)]); b.add('leaf', q[:3], C=q[3])
    for y in ((-2.,) if i else (2.,)): b.add('comp2', limb([(0, y, .1), (0, y, .42), (0, y, .47)], [.13, .11, .06], [.13, .11, .06], n=16, p=2)[:3]); b.add('teal', limb([(0, y, .36), (0, y, .385)], .118, .118, n=16, p=2)[:3])
# gantry: x across, y along, z up, 0 = road
g = MOD['gantry']; half = [(19.75, 0, -1.0), (19.85, 0, 2.0), (19.9, 0, 6.5), (19.55, 0, 9.6), (18.2, 0, 11.5), (14.5, 0, 12.35), (7, 0, 12.75), (0, 0, 12.85)]
from scipy.interpolate import PchipInterpolator
hp = np.array(half); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(hp, axis=0), axis=1))]; tt = np.linspace(0, t[-1], 26); hp = np.stack([np.interp(tt, t, hp[:, j]) for j in range(3)], 1); hp = np.array([np.mean(hp[max(i-2, 0):i+3], 0) if 2 <= i < 24 else hp[i] for i in range(26)]); path = np.vstack([hp, hp[-2::-1]*[-1, 1, 1]]); k = np.abs(np.linspace(-1, 1, len(path)))
g.add('comp2', limb(path, .13+.20*k**2, .17+.20*k**1.5, xdir=(0, 0, 1) if False else (.0, 1, 0), n=16)[:3])
g.add('alu', smooth(tube(np.c_[np.linspace(-15.5, 15.5, 31), np.full(31, .0), 11.82+.0*np.linspace(-1, 1, 31)], .055, 10)))
for x in np.arange(-15, 15.1, 2.5): z = np.interp(x, path[::-1][(path[::-1][:, 2] > 11)][:, 0], path[::-1][(path[::-1][:, 2] > 11)][:, 2]); g.add('alu', smooth(tube([(x, 0, 11.8), (x, 0, z)], .028, 8)))
for x in (-19.85, 19.85): g.add('steel', rbox((x, 0, -.55), (.55, .42, .45), .05)); g.add('dark', rbox((x-np.sign(x)*.34, 0, 1.7), (.05, .16, .34), .02)); g.add('alu', smooth(tube([(x+np.sign(x)*.32, .1, -.3), (x+np.sign(x)*.35, .1, 6), (x+np.sign(x)*.30, .1, 9.)], .03, 8)))
for sd in (1, -1):
    for o in L.HWY_LANES:
        x = o*sd; g.add('comp2', limb([(x, -.42, 11.55), (x, -.2, 11.52), (x, .30, 11.55), (x, .42, 11.58)], [.13, .22, .20, .10], [.09, .14, .13, .07], xdir=(1, 0, 0), n=16)[:3]); g.add('dark', limb([(x, -.47*1, 11.55), (x, -.41, 11.55)], .085, .06, n=14, p=2)[:3]); g.add('alu', smooth(tube([(x, 0, 11.6), (x, 0, 11.85)], .04, 8)))
        # lane signal: a slim tablet with a lit arrow, seen by the traffic of that side
        y = -.34*sd; g.add('dark', rbox((x+1.05*sd, y, 11.62), (.36, .06, .36), .04)); a = np.array([(-.05, .2), (.05, .2), (.05, -.04), (.17, -.04), (0, -.22), (-.17, -.04), (-.05, -.04)]); yy = y-.066*sd; P = np.c_[x+1.05*sd+a[:, 0], np.full(7, yy), 11.62+a[:, 1]]; I = np.array([[0, 2, 1], [0, 6, 2], [3, 5, 4]]); I = I if sd > 0 else I[:, ::-1]; n = np.cross(P[I[0, 1]]-P[I[0, 0]], P[I[0, 2]]-P[I[0, 0]]); I = I if n[1]*yy > 0 or n[1]*sd < 0 else I[:, ::-1]; g.add('sig', (P, I))
# boards with text: face -y
for i in range(4):
    b = MOD['board%d' % i] = Bag(); x0 = 10.6 if i < 3 else 0.; z0 = 12.55 if i < 3 else 0.; hw, hh = 7.2, .90; b.add('dark', rbox((x0, -.55, z0), (hw+.12, .09, hh+.12), .05, 2)); P = np.array([(x0-hw, -.645, z0-hh), (x0+hw, -.645, z0-hh), (x0+hw, -.645, z0+hh), (x0-hw, -.645, z0+hh)]); v0 = 1-i/4; b.add('text', (P, np.array([[0, 1, 2], [0, 2, 3]])), UV=np.array([(0, v0-.25), (1, v0-.25), (1, v0), (0, v0)]))
    for x in np.linspace(x0-hw+1, x0+hw-1, 4): b.add('steel', rbox((x, -.36, z0-.1), (.06, .14, .10), .02)); b.add('alu', rbox((x, -.43, z0), (.10, .03, hh), .01))
# lamp for the paths
b = MOD['lamp']; b.add('alu', limb(bez([(0, 0, 0), (0, 0, 2.6), (0, 0, 4.3), (.9, 0, 4.5)], 14), np.linspace(.07, .035, 14), np.linspace(.07, .035, 14), xdir=(0, 1, 0), n=10, p=2)[:3]); b.add('alu', rbox((.95, 0, 4.50), (.34, .11, .03), .02)); b.add('line', rbox((.97, 0, 4.462), (.27, .07, .012), .005))
b = MOD['bench']; [b.add('wood', rbox((0, y, .46), (1.1, .055, .025), .012)) for y in (-.18, -.06, .06, .18)]; [b.add('concb', rbox((x, 0, .21), (.09, .22, .215), .03)) for x in (-.7, .7)]
b = MOD['cab']; b.add('comp2', rbox((0, 0, .75), (.38, .85, .75), .08, 2)); b.add('dark', rbox((-.385, 0, .95), (.01, .6, .35), .005)); b.add('teal', rbox((-.39, 0, 1.38), (.01, .6, .015), .004))
for i in range(2): q = leaves(np.array([(rng.uniform(-3.2, 3.2), rng.uniform(-.8, .8), .35) for _ in range(12)]), np.c_[rng.uniform(.6, 1., 12), rng.uniform(.45, .8, 12), rng.uniform(.4, .85, 12)], 5200, .085, 100+i, [(.20, .32, .13), (.30, .42, .17), (.42, .47, .20)] if i else [(.24, .34, .20), (.50, .30, .20), (.33, .42, .24)], shell=.6); MOD['bed%d' % i].add('leaf', q[:3], C=q[3])
def tree(b, H, seed, spread, cols, n=9000, column=False):
    r = np.random.default_rng(seed); tr = bez([(0, 0, -.3), (r.normal(0, .15), r.normal(0, .15), H*.3), (r.normal(0, .3), r.normal(0, .3), H*.55), (r.normal(0, .4), r.normal(0, .4), H*.86)], 9); b.add('bark', limb(tr, np.linspace(.20, .05, 9)*H/9, np.linspace(.20, .05, 9)*H/9, n=10, p=2)[:3]); C, Rr = [], []
    for k in range(13 if not column else 9):
        h = r.uniform(.30, .80); p0 = np.array([np.interp(h*H, tr[:, 2], tr[:, j]) for j in range(3)]); a = k*2.4+r.normal(0, .3); l = spread*(1-.55*abs(h-.45)/.4)*r.uniform(.6, 1.1); p2 = p0+[math.cos(a)*l, math.sin(a)*l, l*r.uniform(.3, .75)]; q = bez([p0, p0+(p2-p0)*[.6, .6, .3], p2], 6); b.add('bark', limb(q, np.linspace(.07, .015, 6)*H/9, np.linspace(.07, .015, 6)*H/9, n=6, p=2, caps=False)[:3])
        for m in range(3): c = q[-1-m]+r.normal(0, .3, 3)*[1, 1, .7]; C.append(c); R0 = r.uniform(.55, 1.05)*spread*.33*(1-.1*m); Rr.append((R0, R0, R0*.72))
    C.append(tr[-1]); Rr.append((spread*.35, spread*.35, spread*.38)); q = leaves(np.array(C), np.array(Rr), n, .16, seed, cols, shell=.5); b.add('leaf', q[:3], C=q[3])
tree(MOD['tree0'], 10.5, 1, 3.6, [(.22, .36, .11), (.30, .44, .14), (.38, .50, .18)]); tree(MOD['tree1'], 9., 2, 3.0, [(.30, .42, .14), (.42, .50, .17), (.50, .54, .22)]); tree(MOD['tree2'], 12., 3, 2.2, [(.17, .30, .13), (.23, .37, .16)], column=True); tree(MOD['tree3'], 7.5, 4, 2.8, [(.62, .44, .15), (.55, .47, .17), (.44, .45, .18)])
# ---------------------------------------------------------------- where the modules stand
def ok_glass(s, sd, lane, w): return hfac(lane, w, s, sd) > .99
s = np.arange(352, 1300, 4.); PL['glass'] = np.vstack([HWY.mats(s[ok_glass(s, 1, HWY, 38.)]), HWY.mats(s[ok_glass(s, -1, HWY, 38.)], flip=True)])
c = R['cross']; s = np.arange(330, 760, 4.); PL['glass15'] = np.vstack([c.mats(s[ok_glass(s, 1, c, 15.)]), c.mats(s[ok_glass(s, -1, c, 15.)], flip=True)])
s = np.arange(300, 1416, 8.); k = rng.integers(0, 3, len(s)); [PL.__setitem__('med%d' % i, np.vstack([HWY.mats(s[(k == i)][::2]), HWY.mats(s[(k == i)][1::2], flip=True)])) for i in range(3)]
GS = np.array([385, 475, 565, 655, 745, 835, 925, 1015, 1105, 1195, 1285, 1375, 1555, 1735, 1915]); ck = lambda s: K.path_distance(HWY.at(np.full(len(path), s), path[:, 0], path[:, 2]))[0].min(); print('gantry to camera path', [(int(s), round(ck(s), 1)) for s in GS]); GS = np.array([s for s in GS if ck(s) > 3.6]); PL['gantry'] = HWY.mats(GS); PL['board0'] = HWY.mats([655.]); PL['board1'] = HWY.mats([745.]); PL['board2'] = HWY.mats([835.])
m = c.mats([513.])[0]; m2 = np.eye(4); m2[:3, 0] = m[:3, 1]*.42; m2[:3, 1] = -m[:3, 0]*.42; m2[:3, 2] = m[:3, 2]*.42; m2[:3, 3] = m[:3, 3]+m[:3, 0]*7.42+m[:3, 2]*.08; PL['board3'] = m2[None]
S = np.arange(362, 1300, 30.); PL['cab'] = np.vstack([HWY.mats(S[ok_glass(S, 1, HWY, 38.)]+6, 19.75, -.55), HWY.mats(S+6, -19.75, -.55, flip=True)])
sys.path.insert(0, HERE := os.path.dirname(os.path.abspath(__file__))); from build_tex import PATH, CYC
def free(P, r):
    d = np.full(len(P), 1e9)
    for l, w in ALL[1:]:
        if l.name != 'helix': o, so, dz = side(l, P); z = np.abs(o)-w/2-r; d = np.minimum(d, np.where(dz < 40, z, 99))
    d = np.minimum(d, dist_to(L.MAGLEV, P)[0]-3.2-r); d = np.minimum(d, np.hypot(P[:, 0]-182, P[:, 1]-384)-28-r); return np.minimum(d, K.path_distance(P+[0, 0, 9.])[0]-r-3)
T, Y = [], []
for sd in (1, -1):
    s = np.sort(rng.uniform(210, 1240, 900)); o = rng.uniform(2.6, 26, 900); v = (s % 54); bad = (np.abs(o-PATH(v)) < 2.5) | (np.abs(o-CYC(v)) < 2.7); s, o = s[~bad], o[~bad]; P = HWY.at(s, sd*(19+o), -6.); f = free(P, 2.6) > 0; P = P[f]; keep = []
    for p in P:
        if all(np.hypot(*(p[:2]-q[:2])) > 6.8 for q in keep[-40:]): keep.append(p)
    T += keep
T = np.array(T); k = rng.choice(4, len(T), p=[.36, .30, .20, .14]); X = scatter_mats(T, scale=rng.uniform(.75, 1.2, len(T)), seed=3); print('trees', len(T))
for i in range(4): PL['tree%d' % i] = X[k == i]
for nm, of, st, up in (('lamp', lambda v: PATH(v)+1.75, 18., 0), ('bench', lambda v: PATH(v)-2.0, 54., 0), ('bed', lambda v: 0*v+2.4, 8.2, -.05)):
    Q = []
    for sd in (1, -1): s = np.arange(230, 1230, st)+3; M = HWY.mats(s, sd*(19+of(s % 54)), -5.95+up, flip=sd < 0); Q.append(M)
    Q = np.vstack(Q); Q = Q[free(Q[:, :3, 3], .3) > 0]
    if nm == 'bed': A = Q.copy(); Q[:, :3, 0], Q[:, :3, 1] = A[:, :3, 1], -A[:, :3, 0]; j = rng.random(len(Q)) < .5; PL['bed0'] = Q[j]; PL['bed1'] = Q[~j]
    else: PL[nm] = Q
# ---------------------------------------------------------------- the green strip
s = S_of(HWY, 200, 1250, 2); of = np.linspace(0, 27, 15)
for sd in (1, -1):
    x = 19+of; bump = np.stack([.5*np.clip(fbm(np.c_[HWY.at(s, sd*q)[:, :2]/14, np.zeros(len(s))], 2, seed=3)+.25, 0, 1)*np.clip(np.minimum(q-19-1.5, 45-q)/2, 0, 1)*np.clip(np.minimum(np.abs(q-19-PATH(s % 54))-1.6, np.abs(q-19-CYC(s % 54))-1.9)/2, 0, 1)*1.5 for q in x], 1); pr = np.stack([np.broadcast_to(sd*x, bump.shape), -5.95+bump], -1); pr[:, -1, 1] = -6.05; pr = pr if sd > 0 else pr[:, ::-1]; q = loft(HWY, s, pr, 1/54., crease=60, uv=lambda z: (np.abs(z)-19)/27); B['ground'].add('park', q[:3], UV=q[3]); q = loft(HWY, s, [(sd*46-.15, -5.80), (sd*46+.15, -5.80), (sd*46+.15, -6.1), (sd*46-.15, -6.1)], closed=True); B['ground'].add('concb', q[:3])
q = loft(HWY, s, [(-19.05, -5.94), (19.05, -5.94)], 1); B['ground'].add('gravel', q[:3], UV=q[3])
# ---------------------------------------------------------------- cross, near our heads: lights, cable trays, pipes, hatches, all between s 440 and 600
nb = B['near']; w = 15.; dp = lambda s: float(DEP['cross'](s)); sA, sB = 448., 584.; ss = S_of(c, sA, sB)
dv = DEP['cross'](ss)
def along(x, z, r, mat, n=10): p, f, rr, u = c.frame(ss); P = p+rr*np.asarray(x)[..., None]*np.ones((len(ss), 1))+u*(np.asarray(z)*np.ones(len(ss)))[:, None]; nb.add(mat, smooth(tube(P, r, n)))
box_ = lambda x0, x1, z0, z1: np.stack([np.stack([np.full(len(ss), a), dv*0+b if b > -1.2 else b-(2.0-dv)*0], -1) for a, b in ((x0, z1), (x1, z1), (x1, z0), (x0, z0))], 1)
for sd in (-1, 1):       # cable tray hung from the ribs
    x = sd*5.55; q = loft(c, ss, box_(x-.28, x+.28, -1.52, -1.49), closed=True); nb.add('steel', q[:3])
    for e in (-.28, .27): q = loft(c, ss, box_(x+e, x+e+.012, -1.52, -1.38), closed=True); nb.add('steel', q[:3])
    for e, rr, mt in ((-.18, .045, 'black'), (-.07, .035, 'orange'), (.02, .035, 'black'), (.12, .055, 'black')): along(x+e, -1.485+rr, rr, mt, 8)
along(-4.55, -1.62, .095, 'comp2', 14); along(-4.27, -1.60, .055, 'steel', 12); along(4.5, -1.60, .07, 'teal2', 12)
Sx = np.arange(1.5, c.len, 3.); Sx = Sx[(Sx > sA) & (Sx < sB)]
for i, x in enumerate(Sx):
    M = c.mats(x)[0]; d = dp(x)
    for sd in (-1, 1): nb.add('steel', rbox((sd*5.55, 0, -1.54), (.34, .03, .02), .008), M); nb.add('steel', rbox((sd*5.2, 0, -1.28), (.015, .02, .26), .005), M); nb.add('steel', rbox((sd*5.9, 0, -1.22), (.015, .02, .32), .005), M)
    for px in (-4.55, 4.5): nb.add('steel', rbox((px, .0, -1.60), (.13, .035, .13), .01), M)
    if i % 2 == 0:
        for sd in (-1, 1): Q = M@TRS((sd*3.05, 1.5, -d+.10), (0, sd*38, 0)); nb.add('alu', rbox((0, 0, -.02), (.10, .78, .055), .02), Q); nb.add('lamp', rbox((0, 0, -.078), (.07, .72, .010), .004), Q)
    if i % 5 == 2: nb.add('steel', rbox((0, 1.5, -d-.015), (.55, .55, .02), .01), M); nb.add('dark', rbox((.3, 1.5, -d-.04), (.05, .12, .015), .008), M)
    if i % 5 == 4: # vents
        nb.add('dark', rbox((-1.4, 1.5, -d-.005), (.5, .28, .012), .004), M); [nb.add('steel', rbox((-1.4, 1.5+y, -d-.02), (.5, .012, .012), .004), M) for y in np.linspace(-.24, .24, 7)]
for x in PS['cross']:    # drains run down the piers
    if sA < x < sB:
        M = c.mats(x)[0]; H = M[2, 3]-G; d = dp(x); nb.add('comp2', smooth(tube(bez([(-4.55, .2, -1.62), (-4.55, .95, -2.4), (-3.2, 1.0, -d-1.0), (-1.2, 1.05, -d-6.), (-.55, 1.12, -H+3.), (-.5, 1.25, -H+.3)], 18), .085, 10)), M)
# ---------------------------------------------------------------- helix: fins from the tower, and mouths at both ends; hubs where the roads leave our world
h = R['helix']; dk = B['decks']
for x in np.arange(6, h.len-3, 12.1):       # inner edge is on the left: the road climbs counterclockwise
    M = h.mats(x)[0]; pts = bez([(-15.5, -7.5), (-9.5, -6.6), (-3.5, -2.6), (3.75, -.72)], 10); up = [(3.75, -.55), (-1.5, -.92), (-15.5, -2.2)]; dk.add('comp2', plate(np.vstack([pts, up]), .55, .06), M, C=(.95, .95, .94))
q = loft(h, S_of(h), [(-4.55, -.30), (-4.15, -.30), (-4.15, -.50), (-4.55, -.50)], closed=True); dk.add('orange', q[:3])
def mouth(lane, s0, s1, w, hh, bag, back):
    s = np.linspace(s0, s1, 8); a = np.linspace(np.pi, 0, 15); o = np.stack([np.sign(np.cos(a))*np.abs(np.cos(a))**.5*(w/2+.35), np.abs(np.sin(a))**.6*hh], 1); i = np.stack([np.sign(np.cos(a))*np.abs(np.cos(a))**.5*(w/2+.02), np.abs(np.sin(a))**.6*(hh-.35)], 1); pr = np.vstack([[(-w/2-.35, -1.)], o, [(w/2+.35, -1.)]]); q = loft(lane, s, pr, crease=50); bag.add('comp2', q[:3]); q = loft(lane, s, i[::-1], crease=50); bag.add('dark', q[:3]); e = s1 if back == 0 else s0; ring = np.vstack([o, i[::-1]]); p, f, r, u = lane.frame(e); P = p+r*ring[:, :1]+u*ring[:, 1:]; n = len(o); T = [];
    for k in range(n-1): T += [[k, k+1, 2*n-2-k], [k, 2*n-2-k, 2*n-1-k]]
    bag.add('comp2', (P, np.array(T) if back else np.array(T)[:, ::-1])); bag.add('line', (lambda q: (q[0], q[1], q[2]))(loft(lane, [e-.12, e+.12] if False else np.array([min(e, s1)-.06, min(e, s1)+.06]), o*[1.004, 1.01]))) ; P, T = cap(lane, s0+.02 if back == 0 else s1-.02, i); bag.add('black', (P, T)); bag.add('black', (P, T[:, ::-1]))
mouth(h, 0., 13., 8., 4.6, dk, 0); mouth(h, h.len-13, h.len, 8., 4.6, dk, 1)
for s, sgn in ((0., 1), (h.len, -1)):       # the mouths grow out of the tower
    M = h.mats(s)[0]; dk.add('comp2', rbox((-8.5, sgn*-1.2, 1.4), (12.9, 1.4, 3.4), .5, 3), M, C=(.97, .97, .96)); dk.add('dark', rbox((-6.5, sgn*.22, 2.2), (2., .05, 1.2), .03), M)
for lane, w in L.ROADS:
    if lane.name == 'helix': continue
    for s, sgn in ((0., 1), (lane.len, -1)):
        M = lane.mats(s)[0]; H = M[2, 3]-G; ww = w/2+7
        for i in range(4): dk.add('comp2' if i % 2 == 0 else 'dark', rbox((0, -sgn*13., (-H+(H+16)*(i+.5)/4)), (ww-(.5 if i % 2 else 0), 13-(.5 if i % 2 else 0), (H+16)/8+(.3 if i % 2 else 0)), .5, 2), M, C=(.85, .85, .84))
        dk.add('black', rbox((0, sgn*.05, 2.6), (w/2-.3, .1, 2.6), .02), M)
# ---------------------------------------------------------------- save
out = {}
for k, b in B.items(): out[k] = b.merged()
for k, b in MOD.items(): out['m_'+k] = b.merged()
for k, b in STR.items(): out['s_'+k] = b.merged()
n = {k: sum(len(q['I']) for q in v) for k, v in out.items()}; print(n); print('unique triangles', sum(n.values()))
save_asset(HERE+'/roads.npz', out); np.savez(HERE+'/place.npz', **{k: np.asarray(v, np.float32) for k, v in PL.items()})
