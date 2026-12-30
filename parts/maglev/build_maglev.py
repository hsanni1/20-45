"""guideway, piers, station, train cars -> maglev.npz. q python3 build_maglev.py (after build_text.py)"""
from tgeo import *
from film import layout as L
import lume
from line import LINE
LN = LINE; BANK = 1.; rng = np.random.default_rng(4); W0 = '#'; WH = (1, 1, 1)
# ---------------------------------------------------------------- the train
SEC = [(0, .10, 'under'), (1.50, .10, 'under'), (1.70, -.02, 'under'), (1.73, -.62, 'under'), (1.77, -.70, 'skirt'), (1.85, -.70, 'skirt'), (1.905, -.60, 'skirt'), (1.93, -.20, 'skirt'), (1.945, .22, 'black'), (1.945, .245, 'white'), (1.95, .55, 'white'), (1.945, .90, 'stripe'), (1.943, 1.02, 'white'), (1.935, 1.28, 'frame'), (1.925, 1.40, 'glass'), (1.905, 1.75, 'glass'), (1.872, 2.10, 'glass'), (1.835, 2.38, 'frame'), (1.81, 2.50, 'white'), (1.75, 2.76, 'white'), (1.65, 3.00, 'white'), (1.49, 3.24, 'white'), (1.27, 3.43, 'white'), (1.0, 3.57, 'white'), (.72, 3.655, 'roof'), (.36, 3.70, 'roof'), (0, 3.71, '')]
sx = np.array([q[0] for q in SEC]); sz = np.array([q[1] for q in SEC]); sl = [q[2] for q in SEC][:-1]
U = np.r_[np.arange(len(SEC)), np.arange(len(SEC)-2, -1, -1)]; SX = np.r_[sx, -sx[-2::-1]]; SZ = sz[U]; SLAB = sl+sl[::-1]
GR = lambda: [(.004, 'g0'), (.022, 'g'), (.004, 'g0')]
def bays(parts):
    y, k = [0.], []
    for w, n in parts: y.append(y[-1]+w); k.append(n)
    return np.array(y), k
DOOR = GR()+[(.22, 'solid'), (1.06, 'win'), (.22, 'solid')]+GR()
def body(ylines, kinds, y0, nose=None):
    """loft along +y. nose: length of the taper at the +y end"""
    Y = ylines+y0; n = len(Y); g = np.zeros(n); 
    for i, k in enumerate(kinds):
        if k == 'g': g[i] = g[i+1] = .028
    X = np.zeros((n, len(U), 3)); X[..., 0] = SX; X[..., 1] = Y[:, None]; X[..., 2] = SZ; q = np.ones(n)
    if nose:
        q = np.clip((Y[-1]-Y)/nose, 0, 1); w = (1-(1-q)**4)**.42; zf = .10+.10*(1-q)**3; zt = .60+3.11*(1-(1-q)**2.15); dk = L.sm(.42, .66, q); tip = np.sqrt(np.clip(1-(1-np.clip(q/.05, 0, 1))**2, 0, 1)); zt, zf = .36+(zt-.36)*tip, .36+(zf-.36)*tip; X[..., 0] = SX*w[:, None]
        t = (SZ-.10)/3.61; X[..., 2] = np.where(SZ >= .10, zf[:, None]+t*(zt-zf)[:, None], zf[:, None]+(SZ-.10)*dk[:, None])
    # push the seams in
    if g.any():
        N = np.zeros_like(X); du = np.gradient(X, axis=1); N[..., 0], N[..., 2] = du[..., 2], -du[..., 0]; N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9); X = X-N*g[:, None, None]
    lab = np.empty((n-1, len(U)-1), object)
    for i, k in enumerate(kinds):
        qm = (q[i]+q[i+1])/2
        for j, m in enumerate(SLAB):
            z = (SZ[j]+SZ[j+1])/2; m0 = m
            if k in ('g', 'g0') and m not in ('under', 'glass'): m = 'black' if k == 'g' else m
            if m0 == 'glass' and k != 'win': m = 'frame' if k != 'solid' else 'white'
            if k == 'mull' and m0 == 'glass': m = 'frame'
            if qm < .999:
                if m0 == 'glass': m = 'frame'
                if .20 < qm < .50 and z > 2.50 and m0 in ('white', 'roof'): m = 'visor'
                if .185 < qm <= .20 and z > 2.50: m = 'black'
                if qm < .20 and m0 in ('glass', 'frame'): m = 'white'
                if .20 < qm < .50 and m0 in ('glass', 'frame'): m = 'visor'
                if m0 == 'stripe': m = 'lamp' if .025 < qm < .36 else 'stripe' if qm >= .36 else 'white'
                if m0 == 'skirt' and qm < .12: m = 'skirt'
            lab[i, j] = m
    return X, lab
def interior(b, y0, y1, seed, dens=.55):
    r = np.random.default_rng(seed); yc, hl = (y0+y1)/2, (y1-y0)/2
    b.add('floor', bbox((1.72, hl, .04), 0), TRS((0, yc, .72))); b.add('inner', bbox((1.0, hl, .03), 0), TRS((0, yc, 3.05)))
    for s in (-1, 1): b.add('inner', bbox((.03, hl, .30), 0), TRS((s*1.78, yc, 1.02))); b.add('inner', bbox((.36, hl, .02), 0), TRS((s*1.33, yc, 2.80), (0, s*38, 0))); b.add('tube', bbox((.10, hl-.1, .012), 0), TRS((s*.72, yc, 3.0))); b.add('inner', bbox((.22, hl, .02), 0), TRS((s*1.52, yc, 2.45))); b.add('tube', bbox((.012, hl-.1, .012), 0), TRS((s*1.30, yc, 2.44)))
    ic = icosphere(1); ys = np.arange(y0+.6, y1-.4, 1.12)
    for y in ys:
        for x in (-1.36, -.82, .82, 1.36):
            b.add('seat', bbox((.23, .25, .07), .03, 1), TRS((x, y, 1.17))); b.add('seat', bbox((.23, .06, .42), .04, 1), TRS((x, y-.27, 1.58), (-8, 0, 0))); b.add('seat', bbox((.15, .05, .11), .03, 1), TRS((x, y-.33, 2.08)))
            if r.random() < dens:
                c = np.array([(.09, .16, .32), (.55, .50, .42), (.35, .08, .06), (.05, .25, .24), (.62, .40, .10), (.72, .72, .70), (.12, .12, .13)])[r.integers(7)]; h = r.uniform(-.05, .06); sk = np.array([(.72, .52, .40), (.36, .22, .15), (.55, .36, .25), (.80, .62, .50)])[r.integers(4)]; hr = np.array([(.05, .04, .035), (.20, .12, .07), (.45, .42, .40)])[r.integers(3)]
                b.add('folk', (ic[0], ic[1], ic[0]), TRS((x, y-.10, 1.55+h), (0, 0, 0), (.225, .15, .34)), C=c); b.add('folk', (ic[0], ic[1], ic[0]), TRS((x, y-.06, 2.02+h), (0, 0, 0), (.085, .10, .125)), C=sk); b.add('folk', (ic[0], ic[1], ic[0]), TRS((x, y-.085, 2.05+h), (0, 0, 0), (.095, .105, .125)), C=hr); b.add('folk', (ic[0], ic[1], ic[0]), TRS((x, y+.16, 1.30), (0, 0, 0), (.17, .26, .10)), C=(.10, .11, .15))
def roofkit(b, ys):
    for y in ys: b.add('roof', bbox_n((.78, 1.9, .10), .09, 2), TRS((0, y, 3.70))); [b.add('black', bbox((.55, .05, .012), 0), TRS((0, y+d, 3.80))) for d in np.linspace(-1.4, 1.4, 9)]
    b.add('frame', bbox_n((.02, .16, .11), .018, 1), TRS((0, ys[0]+2.6, 3.78)))
def side(b, ys, zc=-.2):
    for s in (-1, 1):
        for y in ys: b.add('black', bbox((.012, .45, .11), .01, 1), TRS((s*1.93, y, zc))); [b.add('skirt', bbox((.016, .45, .010), 0), TRS((s*1.94, y, zc+d))) for d in (-.07, -.023, .023, .07)]
    for s in (-1, 1):
        for y in ys: b.add('teal', bbox((.008, .05, .018), 0), TRS((s*1.945, y+1.0, .62)))
A = {}
half = 11.7; win = (2*half-2.0-2*1.56-7*.07)/8; mid = [(1.0, 'solid')]+DOOR+sum([[(win, 'win'), (.07, 'mull')] for _ in range(8)], [])[:-1]+DOOR+[(1.0, 'solid')]
y, k = bays(mid); X, lab = body(y, k, -half); b = Bag(); sheet(b, X, lab); interior(b, -half+.1, half-.1, 1); roofkit(b, (-5.5, 5.5)); side(b, (-8, -3.2, 3.2, 8))
for e in (-1, 1):      # end wall and half of the gangway
    R = np.stack([SX*.97, np.full(len(U), e*(half-.01)), .1+(SZ-.1)*.985], 1); R = R[SZ > .05]; c = np.array([0, e*(half-.01), 1.7]); n = len(R); T = np.stack([np.full(n-1, n), np.arange(n-1), np.arange(1, n)], 1); T = T[:, ::-1] if e < 0 else T; b.add('frame', (np.vstack([R, c]), T)); b.add('frame', (np.vstack([R, c]), T[:, ::-1]))
    for i in range(3): b.add('under', loft([np.stack([ell(1.62, 1.55, 28, 5)[:, 0], np.full(28, e*(half+q)), 1.85+ell(1.62, 1.55, 28, 5)[:, 1]], 1)*[r, 1, 1] for q, r in ((i*.1, .97), (i*.1+.05, 1.0), (i*.1+.1, .97))][::-1]))
for s in (-1, 1):
    P, I = word('line', .30); b.add('text', (P, I), TRS((s*1.952, s*(half-.55)*0+(-half+.5)*1., .60), (90, 0, 90*s)))
A['mid'] = b.merged(); 
# nose car: body then a 14 m nose
NL = 14.; bl = 24.3-NL; w2 = (bl-.9-1.56-2*.07-.5)/3; nk = [(.9, 'solid')]+DOOR+[(w2, 'win'), (.07, 'mull'), (w2, 'win'), (.07, 'mull'), (w2, 'win'), (.5, 'solid')]; y, k = bays(nk); qn = np.r_[np.linspace(1, .5, 13)[1:], np.linspace(.5, .2, 12)[1:], .185, np.linspace(.185, 0, 22)[1:]**1.0]; qn = np.where(qn < .185, .185*(qn/.185)**1.7, qn); q0 = 1.; 
yl, kk = list(y), list(k)
for q in qn: yl.append(y[-1]+NL*(1-q)); kk.append('solid')
X, lab = body(np.array(yl), kk, -half, NL); b = Bag(); sheet(b, X, lab); interior(b, -half+.1, -half+bl+1.0, 2); roofkit(b, (-7.6,)); side(b, (-8, -4.))
R = np.stack([SX*.97, np.full(len(U), -(half-.01)), .1+(SZ-.1)*.985], 1); R = R[SZ > .05]; c = np.array([0, -(half-.01), 1.7]); n = len(R); T = np.stack([np.full(n-1, n), np.arange(n-1), np.arange(1, n)], 1); b.add('frame', (np.vstack([R, c]), T)); b.add('frame', (np.vstack([R, c]), T[:, ::-1])); b.add('inner', bbox((1.6, .04, 1.2), 0), TRS((0, -half+bl+1.0, 1.95)))
A['nose'] = b.merged()
# ---------------------------------------------------------------- the guideway
b = Bag(); near = (300., 1120.)
HEAD = [(-1.35, -.10), (-1.31, -.03), (-1.22, 0), (1.22, 0), (1.31, -.03), (1.35, -.10), (1.35, -.62), (1.30, -.72), (1.12, -.82), (1.12, -1.0), (1.44, -1.10), (1.56, -1.17), (1.60, -1.30), (1.58, -1.55), (1.45, -1.95), (1.20, -2.35), (.85, -2.62), (.45, -2.74), (-.45, -2.74), (-.85, -2.62), (-1.20, -2.35), (-1.45, -1.95), (-1.58, -1.55), (-1.60, -1.30), (-1.56, -1.17), (-1.44, -1.10), (-1.12, -1.0), (-1.12, -.82), (-1.30, -.72), (-1.35, -.62)][::-1]
def sweep(m, prof, ds, s0, s1, C=None, closed=True):
    P, I, N, UV = ribbon(LN, prof, ds, s0, s1, closed=closed, bank=BANK); q = P[I[:len(I):max(len(I)//50, 1)]]; g = np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]); 
    if (np.einsum('ij,ij->i', g, N[I[:len(I):max(len(I)//50, 1), 0]]) < 0).mean() > .5: N = -N
    b.add(m, (P, I, N), UV=UV, C=C)
# direction: outward normals need a profile that runs clockwise seen along the lane; checked below
def outward(prof): p = np.array(prof); q = np.roll(p, -1, 0); return (p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1]).sum() < 0
def P_(prof): return prof if outward(prof) else prof[::-1]
rect = lambda x, z, w, h: P_([(x-w, z-h), (x+w, z-h), (x+w, z+h), (x-w, z+h)])
SEG = [(0., 300., 6.), (300., 1120., 2.5), (1120., LN.len, 7.)]
for s0, s1, ds in SEG:
    sweep('beam', P_(HEAD), ds, s0, s1)
    for s in (-1, 1): sweep('light', rect(s*1.605, -1.36, .02, .035), ds, s0, s1); sweep('rail', rect(s*.92, .012, .17, .014), ds, s0, s1); 
for s0, s1, ds in SEG[1:2]:
    for s in (-1, 1): sweep('duct', rect(s*1.18, -1.05, .10, .06), ds, s0, s1); sweep('duct', rect(s*1.30, -2.32, .055, .055), ds, s0, s1); sweep('dark', rect(s*1.36, -.36, .012, .24), ds, s0, s1)
def fr(s): p, f, r, u = LN.frame(s, BANK); return frame_M(p, r, f, u)
for s in np.arange(near[0], near[1], 1.5):     # coil modules and rail plates
    M = fr(s)
    for x in (-1, 1): b.add('coil', bbox((.03, .66, .19), .0), M @ TRS((x*1.385, 0, -.36))); 
    b.add('plate', bbox((.50, .71, .012), 0), M @ TRS((0, 0, .008)))
    if int(s/1.5) % 2 == 0:
        for x in (-1, 1): b.add('dark', bbox((.09, .05, .06), 0), M @ TRS((x*1.28, 0, -2.31)))
    if int(s/1.5) % 12 == 0: [b.add('dark', bbox((.012, .38, .16), 0), M @ TRS((x*1.585, 4, -1.62), (0, -x*6, 0))) for x in (-1, 1)]
# ---------------------------------------------------------------- piers
S0, piers = np.arange(22., LN.len-5, 45.), []
def clear(s, need):
    p = LN.at(np.array([s]))[0]
    for R, w in L.ROADS:
        d = np.hypot(R.P[:, 0]-p[0], R.P[:, 1]-p[1]); i = d.argmin()
        if R.P[i, 2] < p[2]-2 and d[i] < w/2+need: return False
    return True
for s in S0:
    for d in sorted(np.arange(-20, 20.5, 1.), key=abs):
        if clear(s+d, 3.2): piers.append(s+d); break
    else: print('no room for the pier at', s)
print('piers', len(piers), 'moved', [(round(float(a)), round(float(a-b_), 1)) for a, b_ in zip(piers, S0) if abs(a-b_) > .5])
for n, s in enumerate(piers):
    M = fr(s); p, f = M[:3, 3], M[:3, 1]; yaw = math.degrees(math.atan2(-f[0], f[1])); top = p-M[:3, 2]*2.0; H = top[2]+26; Q = TRS((p[0], p[1], -26), (0, 0, yaw)); m = 28 if near[0] < s < near[1] else 14; rings = []
    x0 = np.linalg.inv(Q) @ M      # head frame in the pier's frame
    for h, a, c in ((0, 1.02, 1.50), (.10*H, .90, 1.30), (.30*H, .74, 1.02), (.55*H, .64, .86), (H-6.5, .60, .82), (H-4.6, .64, .86), (H-3.4, .78, .94), (H-2.4, 1.02, 1.06), (H-1.5, 1.34, 1.20)): rings.append(ell(a, c, m, 3.4, h))
    for d, a in ((-2.95, 1.64), (-2.4, 1.76), (-1.75, 1.80), (-1.62, 1.78)): q = ell(a, 1.30, m, 4.5, d); rings.append(q @ x0[:3, :3].T+x0[:3, 3])
    b.add('pier', loft(rings), Q); g = math.floor(H); 
    b.add('conc', bbox_n((1.9, 2.5, .22), .12, 2), Q @ TRS((0, 0, .15))); [b.add('conc', bbox_n((.22, .9, .45), .1, 1), Q @ TRS((x*2.4, 0, .4))) for x in (-1, 1)]
    if near[0]-60 < s < near[1]+60:
        for x in (-1, 1): b.add('groove', bbox((.02, .05, (H-9)/2), 0), Q @ TRS((x*.655, 0, (H-9)/2+1.5), (0, -x*.9, 0))); P, I = word('%02d' % (n+1), .85); b.add('text', (P, I), Q @ TRS((x*1.02, 0, 3.0), (90-0, 0, 90*x)))
        for x in (-1, 1): b.add('dark', tube(np.array([(x*.22, 1.62-.55*min(h/(.3*H), 1)*.9+.02, h) for h in np.linspace(2.5, H-3, 8)]), .022, 5), Q)
        for h in np.arange(2.6, H-3, .45): b.add('dark', bbox((.22, .013, .013), 0), Q @ TRS((0, 1.62-.55*min(h/(.3*H), 1)*.9+.02, h)))
        b.add('beacon', bbox_n((.10, .05, .16), .03, 1), Q @ TRS((0, -.96, H-5)))
    # joint in the beam and bearings above the pier
    sweep('dark', P_([(x*1.012, z*1.008+.002) for x, z in HEAD]), .1, s-.06, s+.06)
# ---------------------------------------------------------------- the station
s0, s1 = 966., 1056.; sc = (s0+s1)/2; ribs = np.arange(s0, s1+.1, 6.)
arch = lambda a, k=1.: (8.1*math.sin(a)*k, .2+8.3*math.cos(a)**.8*k if math.cos(a) > 0 else .2)
an = np.radians(np.linspace(-86, 86, 25)); AR = np.array([arch(q) for q in an])
for x in (-1, 1):
    sweep('deck', P_([(x*2.12, .72), (x*7.7, .72), (x*7.9, .55), (x*7.7, -.05), (x*5.6, -.55), (x*2.4, -.10), (x*2.12, .30)]), 3., s0, s1); sweep('strip', rect(x*2.75, .722, .17, .008), 3., s0, s1); sweep('dark', rect(x*2.17, .70, .05, .05), 3., s0, s1); sweep('sglass', rect(x*7.55, 1.35, .012, .58), 3., s0, s1); sweep('steel', rect(x*7.55, 1.97, .04, .03), 3., s0, s1); sweep('light', rect(x*7.0, .45, .05, .01), 3., s0, s1)
    sweep('sglass', rect(x*2.30, 1.55, .012, .80), 3., s0, s1); sweep('steel', rect(x*2.30, 2.38, .03, .03), 3., s0, s1)       # platform screen
i0, i1 = 3, 11      # glass left and right, white spine with solar cells in the middle
for a, c, m in ((0, 9, 'sglass'), (9, 16, 'white'), (15, 24, 'sglass')): q = AR[a:c+1]; sweep(m, P_(np.vstack([q, (q*[.992, .99])[::-1]]).tolist()), 3., s0-1.5, s1+1.5)
for q in range(1, 24, 2): sweep('white', rect(AR[q, 0]*.985, AR[q, 1]*.985, .045, .045), 3., s0-1.5, s1+1.5)
for s in ribs:
    M = fr(s); end = s in (ribs[0], ribs[-1]); w = .28 if end else .13; R = np.vstack([AR, [AR[-1]*[1, 0]+[0, -.4]]]); R = np.vstack([[AR[0]*[1, 0]+[0, -.4]], R]); rg = [(np.stack([np.outer([1.012, 1.012, .965, .965], [1])[:, 0]*c[0], [-w, w, w, -w], np.array([1.012, 1.012, .965, .965])*c[1]], 1)) for c in R]; b.add('white', (lambda z: (z[0], z[1]))(loft(rg)), M)
    if not end:
        for y in (2, 4): [b.add('pv', bbox((.62, .9, .015), 0), M @ TRS((x*.72, y, AR[12, 1]+.05-abs(x)*.03), (0, x*5, 0))) for x in (-1, 1)]
for s in np.arange(s0+6, s1-3, 12.):
    M = fr(s)
    for x in (-1, 1): b.add('wood', bbox_n((.24, .9, .04), .03, 1), M @ TRS((x*5.6, 2.2, 1.19))); [b.add('dark', bbox((.18, .04, .20), 0), M @ TRS((x*5.6, 2.2+d, .95))) for d in (-.7, .7)]; b.add('white', bbox_n((.07, .32, .95), .05, 1), M @ TRS((x*6.6, -1.5, 1.7))); b.add('screen', bbox((.076, .26, .40), 0), M @ TRS((x*6.6, -1.5, 2.1)))
    for x in (-1, 1): b.add('white', loft([ell(.5, .5, 12, 2, 0)*[1, 1, 1]+[x*1.2, 0, -26-M[2, 3]], ell(.34, .34, 12, 2, 0)+[x*2.2, 0, -12], ell(.30, .30, 12, 2, 0)+[x*3.6, 0, -5], ell(.42, .42, 12, 2, 0)+[x*5.6, 0, -.4]]), TRS(M[:3, 3], (0, 0, math.degrees(math.atan2(-M[0, 1], M[1, 1])))))
# lift tower and stairs down to the park, on the left (west) side
M = fr(1000.); G = TRS(M[:3, 3], (0, 0, math.degrees(math.atan2(-M[0, 1], M[1, 1])))); zg = -26-M[2, 3]
b.add('sglass', bbox((1.5, 1.5, (8-zg)/2), 0), G @ TRS((-11.0, 0, (8+zg)/2))); b.add('white', bbox_n((1.75, 1.75, .18), .1, 1), G @ TRS((-11, 0, 8.1))); b.add('inner', bbox_n((1.2, 1.2, 1.25), .08, 1), G @ TRS((-11, 0, -8))); b.add('deck', bbox_n((1.5, 1.4, .16), .05, 1), G @ TRS((-9.0, 0, .56)))
for x in (-1, 1):
    for y in (-1, 1): b.add('white', bbox((.09, .09, (8.2-zg)/2), 0), G @ TRS((-11+x*1.5, y*1.5, (8.2+zg)/2)))
for h in np.arange(zg+3.5, 8, 3.5): [b.add('white', bbox((1.55, .05, .05), 0), G @ TRS((-11, y*1.5, h))) for y in (-1, 1)]
n = 7; dz = (.6-zg)/n
for i in range(n):
    d = 1 if i % 2 else -1; z = zg+dz*(i+.5); x = -10.0-(i % 2)*1.9; b.add('deck', bbox((.85, math.hypot(3.4, dz/2), .10), 0), G @ TRS((x, 7.2, z), (d*math.degrees(math.atan2(dz/2, 3.4)), 0, 0))); b.add('deck', bbox((1.9, .7, .10), 0), G @ TRS((-10.95, 7.2+d*4.0, z+dz/2)))
b.add('deck', bbox((2.0, 1.2, .1), 0), G @ TRS((-9.4, 3.0, .56)))
P, I = word('sta', .9); 
for e, r in ((s0-1.75, 180), (s1+1.75, 0)):
    M = fr(e); b.add('white', bbox_n((3.9, .10, .75), .06, 1), M @ TRS((0, 0, 9.4))); [b.add('text', (P, I), M @ TRS((0, q*.115, 9.4), (90, 0, 0 if q < 0 else 180))) for q in (-1, 1)]
for m, q in b.d.items(): pass
A['way'] = b.merged(); lume.save_asset(HERE+'/maglev.npz', A); print({n: sum(len(q['I']) for q in v) for n, v in A.items()})
# where the people stand
r = np.random.default_rng(8); PM = []
for i in range(14): x = (-1, 1)[i % 2]; M = fr(r.uniform(s0+8, s1-8)); PM.append(M @ TRS((x*r.uniform(3.4, 6.2), 0, .73), (0, 0, r.uniform(0, 360))))
np.savez(HERE+'/info.npz', people=np.array(PM), piers=np.array(piers))
