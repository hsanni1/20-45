"""bakes towers.npz (one mesh set per tower, local frame: tower axis at x = y = 0, ground z = 0, world directions) and extras.json. run: q python3 build_towers.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, json, os, math, numpy as np
sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lume; from lume import *; from geo import *; from film import layout as L
WHITE, WARM, CHAMP, BRONZE, GRAPH, TERRA, PALE = '#ebe9e3', '#e6dfd2', '#c9ae86', '#7a5c42', '#3d4348', '#b5674a', '#d5d3cc'
HERE = os.path.dirname(os.path.abspath(__file__)); sm = L.sm; objs = {}; EX = {k: [] for k in ('trees', 'shrubs', 'people', 'lifts', 'turb', 'pods')}
def bear(a): a = math.radians(a); return np.array([math.cos(a), math.sin(a)])
class T:
    def __init__(s, i): s.i = i; s.q = Q(); s.rng = np.random.default_rng(100+i); s.out = dict(trees=[], shrubs=[], people=[]); s.pl = []; s.o = L.TOWERS2[i]
    def done(s):
        o = np.array([s.o[0], s.o[1], L.GROUND]); s.out['shrubs'] += s.pl; n = s.q.tris(); objs['t%d' % s.i] = s.q.merged(); print(s.i, sum(n.values()), n, {k: len(v) for k, v in s.out.items()})
        for k, v in s.out.items(): EX[k] += [[*(np.array(p[:3])+o), *p[3:]] for p in v]
    def w(s, p): return [float(p[0]+s.o[0]), float(p[1]+s.o[1]), float(p[2]+L.GROUND)]
    def lift(s, xy, b, z0, z1, T_, ph, rails=True):
        """glass lift outside the wall: xy local, b = bearing of the outside"""
        o = np.array([*bear(b), 0]); u = np.array([-o[1], o[0], 0]); c = np.array([*xy, 0.])
        if rails:
            for k in (-1, 1): q = c+u*k*.85-o*1.0; s.q.bars('met', q+Z*z0, q+Z*z1, o, .16, .22, '#aeb3b6', back=True, d0=0)
            zz = np.arange(z0+1, z1, 4.); a = c-o*1.0; s.q.bars('met', a+u*.85+zz[:, None]*Z, a-u*.85+zz[:, None]*Z, o, .16, .12, '#8f979c', back=True); s.q.bars('met', a+u*.6+zz[:, None]*Z-o*1.2, a+u*.6+zz[:, None]*Z, u, .12, .12, '#8f979c', back=True); s.q.bars('met', a-u*.6+zz[:, None]*Z-o*1.2, a-u*.6+zz[:, None]*Z, u, .12, .12, '#8f979c', back=True)
        EX['lifts'].append([*s.w([*xy, z0+.2]), z1-z0-3.4, b, T_, ph])
    def dock(s, b, r, z, wd=8.6, dp=7.5, pod=True):
        """docking bay: lip with landing lights, hoop, lit hangar"""
        s.q.M = TRS((0, 0, z), (0, 0, b)); q = s.q; w = wd/2; hh = 4.6; x0, x1 = r-2.5, r+dp
        q.quads('cer', [[[x0, -w, 0], [x1, -w*.8, 0], [x1, w*.8, 0], [x0, w, 0]][::-1]], '#6b7176'); q.quads('cer', [[[x0, -w, -2.2], [x1, -w*.8, -.35], [x1, w*.8, -.35], [x0, w, -2.2]], [[x1, -w*.8, 0], [x1, w*.8, 0], [x1, w*.8, -.35], [x1, -w*.8, -.35]], [[x0, -w, 0], [x1, -w*.8, 0], [x1, -w*.8, -.35], [x0, -w, -2.2]], [[x0, w, 0], [x1, w*.8, 0], [x1, w*.8, -.35], [x0, w, -2.2]]], WHITE)
        a = np.linspace(0, math.pi, 13); se = lambda x, e: np.sign(x)*np.abs(x)**e; hoop = np.array([[r+1.2, -w*se(math.cos(t), .45), hh*se(math.sin(t), .45)] for t in a]); A, B = hoop[:-1], hoop[1:]; mid = (A+B)/2-[r+1.2, 0, hh*.4]; q.bars('cer', A, B, mid, 2.2, .35, WHITE, back=True); hb = hoop-[3.7, 0, 0]; q.quads('int', np.stack([A, B, hb[1:], hb[:-1]], 1), '#cfcac0'); m = len(hb); q.mesh('int', np.vstack([hb, [[x0, 0, 1]]]), [[m, i, i+1] for i in range(m-1)], '#b98a5a')
        for y in (-1, 1): q.box('lamp', (r-.6, y*w*.55, hh*.93), (1.4, .12, .04), 0, '#fff0d8')
        for i in range(6): x = r+1.6+i*(dp-2)/5; q.box('sig', (x, -w*(1-.2*(x-x0)/(x1-x0))+.25, .06), (.10, .10, .06), 0, '#7fe0c8'); q.box('sig', (x, w*(1-.2*(x-x0)/(x1-x0))-.25, .06), (.10, .10, .06), 0, '#ff8a3c')
        for i in range(3): x = r+2.2+i*1.5; q.quads('paint', [[[x, -1.6, .012], [x+.5, -1.6, .012], [x+1.2, 0, .012], [x+.7, 0, .012]], [[x+.7, 0, .012], [x+1.2, 0, .012], [x+.5, 1.6, .012], [x, 1.6, .012]]], '#f0b429')
        q.M = None
        if pod: d = bear(b); EX['pods'].append([*s.w([*(d*(r+2.6)), z+.02]), b])
def edge_angle(plan, z): e = normals(plan(z))[0]; return np.degrees(np.arctan2(e[:, 1], e[:, 0]))
def near(a, b, w): return np.abs((a-b+180) % 360-180) < w
def logg(p, runs=.25, pan=0.):
    """rooms with loggias and a few closed panels"""
    def f(K, m, rng):
        t = np.zeros((K, m), int); r = np.cumsum(rng.random((K, m)) < runs, 1); h = (np.sin(r*41.3+np.arange(K)[:, None]*17.1)*9973.7) % 1; t[h < p] = 3; t[(h > 1-pan)] = 1; return t
    return f
def cols(per, w, lift=3, step=1, panel=0):
    """ordered loggias: w bays out of per, moved sideways by step every `lift` floors; the last `panel` bays of each group are closed"""
    def f(K, m, rng): j = (np.arange(m)[None]+(np.arange(K)[:, None]//lift)*step) % per; t = np.where(j < w, 3, 0); t[j >= per-panel] = 1; return t
    return f
def diag(n, slope, w):
    def f(K, m, rng): return np.where(((np.arange(m)[None]/m*n-np.arange(K)[:, None]*slope) % 1) < w, 3, 0)
    return f
# ---------------------------------------------------------------- 0: soft triangle with white fins, the screen that faces the seat
t = T(0); q, r = t.q, t.rng; b = ngon(3, 14.6, 5.5, 2.3, 10); p = Plan(b, tw=lambda z: .16*z); kw = dict(glass=(.80, .91, .93), slab=(.10, .30, WHITE, 'cer'), fin=(1, .16, .55, WHITE, 'cer'))
facade(q, p, 0, 100, 4.17, r, cells=diag(3, .042, .10), plants=t.pl, **kw); garden(q, p(100), p(108), 100, 108, r, t.out, 9, 7, 4); facade(q, p, 108, 150, 4.2, r, cells=diag(3, .042, .22), plants=t.pl, **kw); p2 = Plan(b*.72, tw=lambda z: .16*z); q.cap('conc', p(150), 150.03, PALE); q.prof('cer', p(150), [(.2, 149.6), (.2, 151.2), (-.2, 151.2), (-.2, 150)], WHITE); facade(q, p2, 150, 163, 4.3, r, **kw); roof(q, p2(163), 163, r, pad=6.); mast(q, (-7.5, 1), 150, 24)
for i in range(6): a = r.uniform(0, 6.28); t.out['trees'].append((*(bear(math.degrees(a))*9.6), 150.05, .55))
fa = math.degrees(math.atan2(-262, 66)); a = np.radians(fa+np.linspace(-51, 51, 33)); R = 15.9; z0, z1 = 70., 91.5; f = np.c_[np.cos(a), np.sin(a)]; rr = lambda R, z: np.c_[f*R, np.full(len(f), z)]; u = np.linspace(0, 1, len(f))
A, B = rr(R, z0), rr(R, z1); V = np.stack([A[:-1], A[1:], B[1:], B[:-1]], 1); UV = np.stack([np.c_[u[:-1], 0*u[1:]], np.c_[u[1:], 0*u[1:]], np.c_[u[1:], 0*u[1:]+1], np.c_[u[:-1], 0*u[1:]+1]], 1).reshape(-1, 2); q.quads('screen', V, UV=UV)
for za, zb, Ra, Rb in ((z0-.5, z0-.5, R-.5, R+.25), (z0-.5, z0, R+.25, R+.25), (z0, z0, R+.25, R-.02), (z1, z1, R-.02, R+.25), (z1, z1+.5, R+.25, R+.25), (z1+.5, z1+.5, R+.25, R-.5), (z0-.5, z1+.5, R-.5, R-.5)): A, B = rr(Ra, za), rr(Rb, zb); q.quads('cer', np.stack([A[:-1], A[1:], B[1:], B[:-1]], 1), GRAPH)
for i in (0, -1): q.quads('cer', [[[*f[i]*(R-.5), z0-.5], [*f[i]*(R+.25), z0-.5], [*f[i]*(R+.25), z1+.5], [*f[i]*(R-.5), z1+.5]]], GRAPH)
for i in range(0, 33, 4):
    for z in (73, 81, 89): q.bars('met', [[*f[i]*9, z]], [[*f[i]*(R-.4), z]], Z, .25, .25, '#8f979c', back=True)
t.lift(bear(150)*15.2, 150, 1, 150, 15., .2); t.done()
# ---------------------------------------------------------------- 1: terraced blocks with the sky hall that opens on the plaza (z 53 = world 27). faces look to 25, 115, 205, 295 degrees
t = T(1); q, r = t.q, t.rng; Y = 25+45; b = ngon(4, 13.9, 3.2, 1.9, Y); p = Plan(b); bn = bear(205); dist = 28.6-15
def c1(K, m, rng):
    a = edge_angle(p, 0); t_ = cols(5, 2, 2, 2, 1)(K, m, rng); t_[np.ix_(np.arange(K) % 5 == 4, np.ones(m, bool))] = 0; w = near(a, 115, 5); i = np.where(w)[0]; t_[:, i[len(i)//2-1:len(i)//2+1]] = 0; return t_
facade(q, p, 0, 53, 4.08, r, cells=c1, plants=t.pl, lod=0, core=.45, slab=(.30, .62, WHITE, 'cer'), fin=(2, .42, .30, WHITE, 'cer'), glass=(.84, .93, .93), trans=(.30,), lit=.4)
lo = b.copy(); a0 = np.degrees(np.arctan2(b[:, 1], b[:, 0])); push = np.array([3.2 if near(x, 112, 34) and (y @ bear(25)) < 5.2 else 0 for x, y in zip(a0, b)]); lo = b+push[:, None]*bear(115)
hall = lambda x: x @ bn > 9.8 and abs(x @ bear(115)) < 4.2
garden(q, lo, p(61)*.96, 53, 62., r, t.out, 10, 9, 14, gap=hall, colr=.36, lean=1); e = bear(115); g = lambda d, s, z: [*(bn*d+e*s), z]; q.quads('conc', [[g(10.2, -4, 53.0), g(13.7, -4, 52.97), g(13.7, 4, 52.97), g(10.2, 4, 53.0)]], '#d8d2c6'); q.quads('cer', [[g(10.2, -4, 52.3), g(13.7, -4, 52.6), g(13.7, 4, 52.6), g(10.2, 4, 52.3)], [g(13.7, -4, 52.6), g(13.7, 4, 52.6), g(13.7, 4, 52.97), g(13.7, -4, 52.97)], [g(10.2, 4, 52.3), g(13.7, 4, 52.6), g(13.7, 4, 52.97), g(10.2, 4, 53)], [g(10.2, -4, 52.3), g(13.7, -4, 52.6), g(13.7, -4, 52.97), g(10.2, -4, 53)]], WHITE)
q.prof('cer', lo, [(-3, 51.2), (-.2, 52.4), (.26, 52.5)], WHITE)
b2 = ngon(4, 13.2, 3.2, 1.9, Y)+bear(295)*.7; p2 = Plan(b2)
def c2(K, m, rng): t_ = np.zeros((K, m), int); a = edge_angle(p2, 0); w = near(a, 205, 5) | near(a, 115, 5); t_[:, w] = 3; t_[:, ~w] = cols(4, 0, 2, 1, 1)(K, m, rng)[:, ~w]; i = np.where(near(a, 115, 5))[0]; t_[:, i[:3]] = 0; return t_
facade(q, p2, 62., 98, 4.0, r, cells=c2, plants=t.pl, lod=0, core=.45, slab=(.34, .5, WARM, 'cer'), fin=(4, .30, .26, CHAMP, 'met'), glass=(.88, .94, .92), blinds=.12, lit=.4)
b3 = ngon(4, 11.2, 3., 1.9, Y)+bear(25)*1.0; p3 = Plan(b3); garden(q, p2(98), b3, 98, 102.5, r, t.out, 8, 8, 5, colr=.3); facade(q, p3, 102.5, 122, 3.9, r, lod=0, slab=(.12, .36, WHITE, 'cer'), fin=(1, .10, .5, CHAMP, 'met'), glass=(.82, .92, .93)); roof(q, p3(122), 122, r, pad=6.5); mast(q, bear(25)*8.5, 122, 19, .28)
t.lift(bear(115)*12.35+bear(25)*7.6, 115, 1, 122, 15., .35)
q.M = TRS((0, 3.9, 0)) @ TRS((0, 0, 0)); q.M = TRS((0, 0, 62.), (0, 0, 115)) @ q.M      # entrance portal of the hospital bridge, floor 62 = world 36
x0, x1, w, h, k = 9.95, 11.9, 2.9, 4.5, .32
for y in (-1, 1): q.box('cer', ((x0+x1)/2, y*(w+k/2), h/2), ((x1-x0)/2, k/2, h/2+k), 0, WHITE); q.box('int', ((x0+x1)/2, y*(w-.02), h/2), ((x1-x0)/2-.1, .02, h/2), 0, '#b98a5a'); q.box('met', (x0+.12, y*1.45, 1.5), (.05, .05, 1.5), 0, '#8f979c'); q.box('gl', (x0+.12, y*.72, 1.5), (.02, .70, 1.48), 0, (.9, .96, .95)); q.box('gl', (x0+.12, y*2.17, 1.5), (.02, .70, 1.48), 0, (.9, .96, .95))
q.box('cer', ((x0+x1)/2, 0, h+k/2), ((x1-x0)/2, w+k, k/2), 0, WHITE); q.box('cer', ((x0+x1)/2, 0, -.2), ((x1-x0)/2, w+k, .19), 0, WHITE); q.box('conc', ((x0+x1)/2, 0, .0), ((x1-x0)/2-.05, w, .02), 0, '#c9c2b4'); q.box('met', (x0+.12, 0, 3.05), (.06, w, .07), 0, '#8f979c'); q.box('int', (x0+.02, 0, h/2), (.02, w, h/2), 0, '#8c7458'); q.box('lamp', (x0+1.1, 0, h-.05), (.12, w*.8, .03), 0, '#ffe9cc'); q.box('sig', (x1+.02, 0, h+k/2), (.02, .55, .10), 0, '#7fe0c8'); q.M = None; t.done()
# ---------------------------------------------------------------- 2: three turned blocks, terracotta, white and champagne, gardens between them
t = T(2); q, r = t.q, t.rng; bl = [(0, 36, 24, TERRA, 14.8, .30), (42, 76, 54, WHITE, 14.2, .12), (82, 112, 88, CHAMP, 13.4, .2)]; last = None
for z0, z1, y, col, R, lg in bl:
    p = Plan(ngon(4, R, 2.4, 2.2, y)); 
    if last is not None: garden(q, last[0](last[1]), p(z0), last[1], z0, r, t.out, 9, 10, 5)
    facade(q, p, z0, z1, 4.0, r, cells={TERRA: cols(4, 2, 1, 2), WHITE: cols(6, 2, 2, 2, 1), CHAMP: diag(4, .12, .25)}[col], plants=t.pl, panel=col if col != CHAMP else WARM, slab=(.22, .5, col if col != CHAMP else WARM, 'cer'), fin=(1, .34 if col == TERRA else .16, .34, col, 'met' if col == CHAMP else 'cer'), fseg=9); last = (p, z1)
roof(q, last[0](112), 112, r, pad=6.5); t.lift(bear(-30)*15.6, -30, 1, 76, 11., .6); t.done()
# ---------------------------------------------------------------- 3: the tower inside the climbing road. slim drum with a white diagonal net, above it the flying-car harbour
t = T(3); q, r = t.q, t.rng; b = polar(lambda a: 12.5+0*a, 1.9); p = Plan(b); facade(q, p, 0, 92, 4.0, r, cells=diag(2, .05, .12), panel=WARM, plants=t.pl, slab=(.10, .36, WHITE, 'cer'), fin=(1, .08, .12, '#b9bec1', 'met'), fseg=8, lod=0)
exo(q, p, 0, 92, 16, 11.5, .55, WHITE, d=.35, sub=4); p2 = Plan(b, sc=lambda z: 1+.30*float(sm(92, 99, z))); facade(q, p2, 92, 99, 3.5, r, slab=(.1, .3, WHITE, 'cer'), fin=(1, .12, .3, WHITE, 'cer')); q.prof('cer', p2(99), [(-.4, 98.6), (.5, 98.9), (.5, 99.8), (0, 99.9)], WHITE); p3 = Plan(polar(lambda a: 9.5+0*a, 2.)); garden(q, p2(99.4), p3(106)*1.35, 99.6, 106, r, t.out, 12, 12, 8); facade(q, p3, 106, 113, 3.5, r); q.cap('conc', p3(106)*1.36, 106.3, PALE); q.prof('cer', p3(106)*1.36, [(0, 106), (.3, 106.1), (.3, 106.5), (-.2, 106.5)], WHITE)
for i, a in enumerate((166, 226, 286, 346, 46, 106)): t.dock(a, 10.4, 106.6, 7.6, 5.6, i % 2 == 0)
q.prof('cer', circ(11, 48), [(-2, 112.4), (.4, 113), (.4, 113.7), (-.5, 113.9)], WHITE); roof(q, circ(10.6, 48), 113.6, r, pad=7.); mast(q, bear(70)*9, 113.6, 18, .3); t.lift(bear(160)*13.7, 160, 93, 113, 7., .1, False); t.done()
# ---------------------------------------------------------------- 4: shaft of the tower under construction. finished to 35, scaffold 35-47, raw structure to 55.3
t = T(4); q, r = t.q, t.rng; b = ngon(12, 13., 2.5, 1.75, 0); p = Plan(b); m = len(b); facade(q, p, 0, 35, 3.9, r, cells=cols(6, 2, 3, 2, 1), panel=WARM, plants=t.pl, lod=0, core=.5, slab=(.24, .5, WHITE, 'cer'), fin=(1, .14, .30, CHAMP, 'met'), trans=(.28,), lit=.35)
def c4(K, m, rng): t_ = np.full((K, m), -1); a = np.degrees(np.arctan2(b[:, 1], b[:, 0])) % 360; e = (a/360*26).astype(int); t_[0] = np.where(np.sin(e*2.1) > -.5, 0, -1); t_[1] = np.where(np.sin(e*1.7+1) > .25, 0, -1); return t_
def raw(z): q.cap('conc', off(b, -.1), z, '#a9a59d'); q.cap('conc', off(b, -.1), z-.32, '#8f8b84'); q.prof('conc', b, [(-.1, z-.32), (.02, z-.32), (.02, z), (-.1, z)], '#b3afa7')
for z in (39, 43, 47, 51.): raw(z)
T4 = c4(3, m, r); en, vn = normals(b)
for k in range(2):
    for j in range(m):
        if T4[k, j] == 0: a_, b_ = off(b, -.12)[j], off(b, -.12)[(j+1) % m]; q.quads('gl', [[[*a_, 35+4*k], [*b_, 35+4*k], [*b_, 38.7+4*k], [*a_, 38.7+4*k]]], (.80, .90, .92)); q.bars('met', [[*a_, 35+4*k], [*a_, 38.6+4*k]], [[*a_, 38.7+4*k], [*b_, 38.6+4*k]], [[*en[j], 0]], .12, .22, CHAMP)
core = rect(9, 8.4, .3, 3); q.band('conc', core, 35, core, 55.2, '#a39f97'); q.cap('conc', core, 55.2, '#a39f97')
for z in np.arange(36, 55, 2.): q.prof('conc', core, [(0, z), (.03, z+.02), (.03, z+.06), (0, z+.08)], '#8b8780')
for i in range(12):      # columns, starter bars, steel braces, props
    c = bear(i*30+15)*11.4; q.prof('conc', circ(.42, 14, c), [(0, 35), (0, 55.3)], '#b5b1a8'); q.prof('met', circ(.50, 14, c), [(0, 51.), (0, 51.5), (-.08, 51.5)], '#c98a2b')
    if i % 3 == 0:
        for za in (43, 47, 51): d = bear(i*30+45)*11.4; q.bars('met', [[*c, za+.1], [*d, za+.1]], [[*d, za+3.7], [*c, za+3.7]], [[*(c+d), 0]], .26, .26, '#c4532a', back=True)
for i in range(46): a = r.uniform(0, 360); R = r.uniform(6.6, 12.2); z = r.choice([43, 47, 51.]); c = bear(a)*R; q.tube('met', [[*c, z], [*c, z+3.65]], .035, 6, '#d6a02c')
for i in range(16):      # pallets, glass packs, ducts
    a = r.uniform(0, 360); R = r.uniform(8.6, 11.6); z = r.choice([39, 43, 47, 51.]); c = bear(a)*R; q.box('int', (*c, z+.45), (r.uniform(.4, 1.), r.uniform(.4, .8), .45), a, r.choice(['#b98a5a', '#d8d2c6', '#5f7f8c', '#c4532a', '#8f979c']))
for z in (47.7, 43.7, 39.7): q.prof('met', circ(8.6, 40), [(0, z+2.6), (.25, z+2.8), (0, z+3.), (-.25, z+2.8), (0, z+2.6)], '#b9bec1')      # ring duct
g = 34; an = np.arange(g)/g*360; F = lambda R, z: np.array([[*bear(x)*R, z] for x in an]); o3 = np.array([[*bear(x), 0] for x in an])      # scaffold 34 .. 48.5
for R in (13.75, 14.75): q.bars('met', F(R, 33.6), F(R, 49.2 if R < 14 else 49.8), o3, .055, .055, '#c3c7c9', back=True)
lev = np.arange(34, 49, 2.)
for z in lev:
    q.band('cer', circ(14.7, g*2), z, circ(13.8, g*2), z, '#b08a55'); q.band('met', circ(14.72, g), z-.08, circ(14.72, g), z+.16, '#d6a02c')
    for h, R in ((1.0, 14.75), (.55, 14.75), (0, 13.75)): a = F(R, z+h); q.bars('met', a, np.roll(a, -1, 0), Z, .05, .05, '#c3c7c9', back=True)
for k, z in enumerate(lev[:-1]): i = np.arange(k % 3, g, 3); q.bars('met', F(14.78, z)[i], np.roll(F(14.78, z+2), -1, 0)[i], o3[i], .045, .045, '#c3c7c9', back=True)
for k, z in enumerate(lev[:-1]):      # weather sheets on part of it
    for i in range(g):
        if math.sin(i*.55+.6)+.35*math.sin(k*1.9+i*.2) > .45: a_, b_ = bear(an[i])*14.84, bear(an[i]+360/g)*14.84; q.quads('net', [[[*a_, z], [*b_, z], [*b_, z+1.96], [*a_, z+1.96]]], '#e8e6e0' if (i//3+k//3) % 4 else '#e08a3c')
for i in range(m):      # edge nets on the raw floors
    for z in (47, 51.): a_, b_ = b[i]*.995, b[(i+1) % m]*.995; q.bars('met', [[*a_, z+1.1], [*a_, z+.55]], [[*b_, z+1.1], [*b_, z+.55]], Z, .05, .05, '#d6a02c', back=True); q.bars('met', [[*a_, z]], [[*a_, z+1.15]], [[*vn[i], 0]], .05, .05, '#d6a02c', back=True); i % 5 and q.quads('net', [[[*a_, z+.05], [*b_, z+.05], [*b_, z+1.05], [*a_, z+1.05]]], '#e2702f')
hx = bear(-62)*16.4      # hoist mast with cage
for k in range(4): c = hx+rot(np.array([[.45, .45]]), 90*k-62)[0]; q.tube('met', [[*c, 0], [*c, 55]], .05, 5, '#d6a02c')
zz = np.arange(0, 55, 1.1); 
for k in range(4): c, d = [hx+rot(np.array([[.45, .45]]), 90*x-62)[0] for x in (k, k+1)]; q.bars('met', np.c_[np.tile(c, (len(zz), 1)), zz], np.c_[np.tile(d, (len(zz), 1)), zz+1.1], [*(c+d-2*hx), 0], .05, .05, '#d6a02c', back=True)
EX['lifts'].append([*t.w([*(bear(-62)*18.0), 30]), 21, -62, 9., .7])
for i in range(5): a = r.uniform(0, 360); t.out['people'].append((*(bear(a)*11.9), r.choice([47.02, 51.02]), r.uniform(0, 6)))
for a in (330, 350, 12, 34): t.out['people'].append((*(bear(a)*14.3), 46.02 if a < 340 or a > 20 else 44.02, r.uniform(0, 6)))
t.done()
# ---------------------------------------------------------------- 5: ellipse in a white net, with a wind gate where turbines turn
t = T(5); q, r = t.q, t.rng; b = rot(polar(lambda a: 19*14.5/np.hypot(14.5*np.cos(a), 19*np.sin(a)), 2.4), 72); sc = lambda z: 1-.24*(z/230)**1.5; p = Plan(b, sc); kw = dict(slab=(.08, .3, '#cfd3d5', 'met'), fin=(1, .08, .14, '#cfd3d5', 'met'))
facade(q, p, 0, 146, 4.1, r, fseg=2, cells=diag(2, .03, .06), plants=t.pl, **kw); garden(q, p(146), p(176), 146, 176, r, t.out, 10, 10, 6, soff=WARM, colr=.55, cr=.22, lean=3); facade(q, p, 176, 222, 4.1, r, fseg=2, **kw); exo(q, p, 0, 146, 18, 14.6, .75, WHITE, d=.3); exo(q, p, 176, 222, 18, 15.4, .75, WHITE, d=.3); roof(q, p(222), 222, r, kit=False); p2 = Plan(b*.5); facade(q, p2, 222, 228, 3, r); roof(q, p2(228), 228, r, pad=6.); mast(q, (0, 11), 222, 34)
for k in (-1, 1):
    for z in (149, 162): EX['turb'].append([*t.w([*(bear(72)*k*9.3), z]), 3.1, 11.5, 1.1*k, .3*z])
for i in range(3): t.dock(150+i*38, 14.6 if i != 1 else 13.2, 118+i*0, 8.6, 7, i != 0)
t.lift(p.at(0, 0)[:2]*1.09, 72, 1, 146, 17., .5); t.done()
# ---------------------------------------------------------------- 6: vertical farm, solar skin on the sun side
t = T(6); q, r = t.q, t.rng; b = ngon(8, 15.6, 3, 2.5, 22.5); p = Plan(b); sun = near(edge_angle(p, 0), 148, 60)
def solar(K, m, rng): t_ = np.zeros((K, m), int); t_[:, sun] = 2; t_[np.arange(K) % 7 == 6] = 0; return t_
facade(q, p, 0, 58, 4.1, r, cells=cols(4, 2, 2, 2, 0), plants=t.pl, panel=PALE, slab=(.3, .5, PALE, 'cer'), fin=(2, .2, .3, PALE, 'cer')); garden(q, p(58), p(64), 58, 64, r, t.out, 8, 8, 4); facade(q, p, 64, 168, 5.2, r, cells=solar, farm=True, lit=.8, blinds=0, glass=(.93, .98, .95), slab=(.12, .34, WHITE, 'cer'), fin=(1, .09, .16, WHITE, 'cer'), core=.62); p2 = Plan(b*.8); q.cap('conc', p(168), 168.02, '#6f7f58'); q.prof('cer', p(168), [(.2, 167.6), (.2, 169.2), (-.3, 169.2), (-.3, 168)], WHITE); facade(q, p2, 168, 196, 4.0, r, cells=cols(5, 2), plants=t.pl); roof(q, p2(196), 196, r, pad=7.); mast(q, (0, 10), 196, 20)
for i in range(14): a = i*25.7; t.out['trees'].append((*(bear(a)*13.8), 168.05, r.uniform(.5, .8)))
t.lift(bear(-22.5)*16.3, -22.5, 1, 196, 20., .1); t.lift(bear(-67.5)*16.3, -67.5, 1, 168, 17., .8); t.done()
# ---------------------------------------------------------------- 7: the turning tower with a garden that climbs round it
t = T(7); q, r = t.q, t.rng; b = ngon(4, 22.6, 6.5, 2.7, 63); p = Plan(b, lambda z: 1-.24*float(sm(20, 262, z)), lambda z: -100*float(sm(-40, 290, z))+0)
def spiral(K, m, rng): u = np.arange(m)/m*4; k = np.arange(K)[:, None]; t_ = np.where(((u-k*.075) % 1) < .22, 3, 0); return t_
facade(q, p, 0, 226, 4.35, r, cells=spiral, plants=t.pl, slab=(.42, .62, WHITE, 'cer'), fin=(1, .07, .10, '#aab0b3', 'met')); garden(q, p(226), p(234), 226, 234, r, t.out, 10, 12, 6); facade(q, p, 234, 254, 4.2, r, slab=(.42, .62, WHITE, 'cer'), fin=(1, .07, .10, '#aab0b3', 'met')); roof(q, p(254), 254, r, pad=9.); mast(q, bear(100)*12, 254, 40, .45)
for z, a in ((150, -25), (163.2, -5)): rr = float(np.linalg.norm(p.at(((np.argmin(np.abs((np.degrees(np.arctan2(p(z)[:, 1], p(z)[:, 0]))-a+180) % 360-180)))/len(b)), z)[:2])); t.dock(a, rr, z, 9, 7.5)
t.done()
# ---------------------------------------------------------------- 8: two blades with a slot of air, lifts run in it
t = T(8); q, r = t.q, t.rng; wd = 228.; sd = bear(wd+90)
for k, H, lg, col in ((-1, 292, .10, WHITE), (1, 252, .16, WARM)):
    b = rot(rect(28, 12, 4.2, 2.4, (0, 9.5*k)), wd); p = Plan(b, sh=lambda z, k=k: tuple(-sd*k*2.2*float(sm(120, 300, z))))
    facade(q, p, 0, H, 4.3, r, fseg=2, cells=cols(12, 3, 4, 3 if k > 0 else -3, 0), plants=t.pl, panel=col, slab=(.16, .40, col, 'cer'), fin=(1, .12, .42, CHAMP if k > 0 else '#d5d9da', 'met')); roof(q, p(H), H, r, pad=5. if k > 0 else None); mast(q, sd*k*8+bear(wd)*8, H, 26 if k > 0 else 50, .4)
for z in range(38, 250, 42):      # bridges in the slot
    for x in (-8, 8): c = bear(wd)*x; q.box('gl', (*c, z+1.7), (1.9, 3.9, 1.5), wd, (.9, .95, .95)); q.box('cer', (*c, z), (2.1, 4.1, .22), wd, WHITE); q.box('cer', (*c, z+3.35), (2.1, 4.1, .16), wd, WHITE)
for x, ph, H in ((12.6, .15, 250), (-12.6, .65, 250), (3, .4, 250)): t.lift(bear(wd)*x, wd if x > 0 else wd+180, 1, H, 20., ph)
t.done()
# ---------------------------------------------------------------- 9: pushed-out blocks, dark bronze
t = T(9); q, r = t.q, t.rng; z = 0
for i, (H, a, s, col) in enumerate(((44, 30, 0, BRONZE), (36, 120, 3.4, WARM), (40, 210, 3.2, BRONZE), (34, 330, 3.6, WARM), (30, 75, 2.6, BRONZE))):
    b = rot(rect(27.5-i*1.2, 23-i*1.2, 2.6, 2.6), 30)+bear(a)*s; p = Plan(b); 
    if i: garden(q, last(z), p(z+6), z, z+6, r, t.out, 8, 7, 3); z += 6
    facade(q, p, z, z+H, 4.2, r, cells=cols(5, 2, 2, 2, 1 if i % 2 else 0), plants=t.pl, panel=col, slab=(.2, .46, col, 'cer'), fin=(1, .24, .36, col, 'cer'), fseg=9, glass=(.80, .89, .90)); z += H; last = p
roof(q, last(z), z, r, pad=7.); mast(q, last(z).mean(0)+[6, 6], z, 30); t.done()
# ---------------------------------------------------------------- 10: tapering three-sided spire with a giant net
t = T(10); q, r = t.q, t.rng; b = ngon(3, 24, 7, 3.4, 20); sc = lambda z: 1-.62*(z/320)**1.35; p = Plan(b, sc); kw = dict(lod=2, slab=(.08, .4, '#d5d9da', 'met'), fin=(1, .10, .2, '#d5d9da', 'met'), fseg=3)
facade(q, p, 0, 180, 4.6, r, **kw); garden(q, p(180), p(190), 180, 190, r, t.out, 9, 6, 0, rail=False); facade(q, p, 190, 318, 4.6, r, **kw); exo(q, p, 0, 180, 12, 22.5, 1.2, WHITE, d=.3, sub=4); exo(q, p, 190, 318, 12, 21.3, 1.0, WHITE, d=.3, sub=4); roof(q, p(318), 318, r, kit=False); mast(q, (0, 0), 318, 62, 1.0, 5); t.done()
# ---------------------------------------------------------------- 11: bundle of three
t = T(11); q, r = t.q, t.rng
for a, H, col in ((100, 322, WHITE), (220, 262, CHAMP), (340, 198, WHITE)):
    p = Plan(ngon(6, 9.9, 3.2, 2.9, 10)+bear(a)*9.); facade(q, p, 0, H, 4.6, r, lod=2, cells=diag(1, .02, .10), slab=(.14, .4, WHITE, 'cer'), fin=(1, .2, .5, col, 'met' if col == CHAMP else 'cer'), fseg=5); roof(q, p(H), H, r, pad=5.5 if H < 300 else None); mast(q, bear(a)*9., H, 46 if H > 300 else 12, .5)
    for i in range(5): t.out['trees'].append((*(bear(a)*9+bear(i*72)*7.6), H+.05, .7))
t.done()
# ---------------------------------------------------------------- 12: the tallest, five petals that turn into a needle
t = T(12); q, r = t.q, t.rng; b = polar(lambda a: 22*(.86+.14*np.cos(5*a)), 3.6); p = Plan(b, lambda z: 1-.80*(z/415)**1.7, lambda z: 115*z/415); kw = dict(lod=2, slab=(.24, .55, WHITE, 'cer'), fin=(2, .14, .3, '#d5d9da', 'met'))
facade(q, p, 0, 250, 4.8, r, **kw); garden(q, p(250), p(260), 250, 260, r, t.out, 10, 6, 0, rail=False); facade(q, p, 260, 412, 4.8, r, **kw); roof(q, p(412), 412, r, kit=False, par=2.5); mast(q, (0, 0), 412, 70, 1.1, 6); t.done()
# ---------------------------------------------------------------- 13: the gate. a sky lane runs through it (x -78, z 147 in the world)
t = T(13); q, r = t.q, t.rng; kw = dict(lod=2, slab=(.16, .42, WARM, 'cer'), fin=(1, .26, .4, WARM, 'cer'), fseg=6, cells=diag(2, .05, .10))
for x, w in ((-22.5, 10.5), (13, 19)): p = Plan(rect(w, 27, 2.5, 3.2, (x, 0))); facade(q, p, 0, 228, 4.6, r, **kw)
p = Plan(rect(50.3, 27.2, 2.6, 3.2, (-2.6, 0))); q.cap('int', p(228), 227.95, '#a87b4e'); facade(q, p, 228, 292, 4.6, r, **kw); roof(q, p(292), 292, r, pad=8.); mast(q, (14, 6), 292, 44, .5); q.box('lamp', (-7., -12.6, 227.8), (9.5, .15, .06), 0, '#ffe2b8'); q.box('lamp', (-7., 12.6, 227.8), (9.5, .15, .06), 0, '#ffe2b8')
pb = Plan(rect(22, 22, 1, 3.2, (-7, 0))); facade(q, pb, 104, 122, 4.5, r, **kw); q.cap('conc', pb(122), 122.05, '#6f7f58'); q.cap('int', pb(104), 103.95, '#a87b4e'); q.prof('cer', pb(122), [(.2, 121.5), (.2, 123.1), (-.2, 123.1), (-.2, 122)], WHITE)
for i in range(18): t.out['trees'].append((r.uniform(-15, 1), r.uniform(-9, 9), 122.05, r.uniform(.8, 1.1)))
for s in (-1, 1):
    for z in (140, 158, 176, 194, 212): q.box('sig', (-17.2 if s < 0 else 3.4, -13.3, z), (.25, .25, .8), 0, '#7fe0c8')
t.done()
# ---------------------------------------------------------------- bridges between towers (world frame)
q = Q(); r = np.random.default_rng(9)
def bridge(A, B, w=2.6, h=4.2, sag=2.2):
    A, B = np.array(A, float), np.array(B, float); d = B-A; l = np.linalg.norm(d); f = d/l; u = np.cross(Z, f); n = int(l/2.8); s = np.linspace(0, 1, n+1); C = A+d*s[:, None]; arch = 4*s*(1-s); X = lambda a, z: C+u*a+Z*np.broadcast_to(z, n+1)[:, None]; qd = lambda P, R: np.stack([P[:-1], P[1:], R[1:], R[:-1]], 1)
    q.quads('conc', qd(X(-w, 0), X(w, 0)), '#b89a74'); lowz = -.6-sag*(1-arch); q.quads('cer', np.vstack([qd(X(-w, 0), X(-w-.2, -.5)), qd(X(w, 0), X(w+.2, -.5)), qd(X(-w-.2, -.5), X(-w*.35, lowz)), qd(X(w+.2, -.5), X(w*.35, lowz)), qd(X(-w*.35, lowz), X(w*.35, lowz))]), WHITE)
    a = np.linspace(0, math.pi, 9); se = lambda x: np.sign(x)*abs(x)**.6; H = np.array([[-w*se(math.cos(k)), h*se(math.sin(k))] for k in a]); R = np.array([X(y, z) for y, z in H])      # (9,n+1,3)
    for i in range(8): (q.quads('gl', qd(R[i], R[i+1]), (.86, .94, .94)) if i not in (3, 4) else q.quads('cer', qd(R[i], R[i+1]), WHITE)); mid = H[i]+H[i+1]-[0, h*.8]; q.bars('cer', R[i], R[i+1], u*mid[0]+Z*mid[1], .28, .22, WHITE, back=True)
    q.quads('lamp', qd(X(-.15, h*.96), X(.15, h*.96)), '#ffe2b8')
    for k in range(int(l/7)): p = A+d*r.uniform(.05, .95)+u*r.uniform(-1.6, 1.6); EX['people'].append([*(p+Z*L.GROUND), r.uniform(0, 6.28)])
    for P, k in ((A, 1), (B, -1)): c = P+f*k*1.0; yw = math.degrees(math.atan2(f[1], f[0])); q.box('cer', c+Z*(h/2-.2)+u*(w+.5), (1.6, .35, h/2+.9), yw, WHITE); q.box('cer', c+Z*(h/2-.2)-u*(w+.5), (1.6, .35, h/2+.9), yw, WHITE); q.box('cer', c+Z*(h+.6), (1.6, w+.8, .35), yw, WHITE)
def link(i, j, ri, rj, z): a, b = np.array(L.TOWERS2[i][:2], float), np.array(L.TOWERS2[j][:2], float); f = (b-a)/np.linalg.norm(b-a); bridge([*(a+f*ri), z], [*(b-f*rj), z])
link(2, 6, 11.5, 14.4, 53.); link(7, 9, 15.5, 12., 112.); objs['bridges'] = q.merged(); print('bridges', q.tris())
# ---------------------------------------------------------------- small things that repeat
def rnd(seed): return np.random.default_rng(seed)
def leaves(q, C, R, n, s, r, cols, squash=.8):
    v = nz(r.normal(size=(n, 3))); d = r.random(n)**.35; P = C+v*(R*d)[:, None]*[1, 1, squash]; a = nz(np.cross(v, r.normal(size=(n, 3)))+.3*r.normal(size=(n, 3))); b = nz(np.cross(v+.8*r.normal(size=(n, 3)), a)); sz = s*r.uniform(.6, 1.3, (n, 1)); cc = np.array([c3(c) for c in cols])[r.integers(0, len(cols), n)]*(.62+.45*d[:, None]); q.quads('leafy', np.stack([P-a*sz*.5, P-b*sz*.32, P+a*sz*.5, P+b*sz*.32], 1), np.clip(cc, 0, 1))
GR = ['#5c7f36', '#6f9440', '#4a6d30', '#86a552', '#577a3c']
for k in range(2):
    r = rnd(50+k); q = Q(); q.tube('int', [[0, 0, 0], [.05, .03, 1.2], [.02, -.05, 2.6], [.1, 0, 4.]], np.array([.13, .10, .085, .04]), 7, '#5a4a3c')
    for i in range(6): a = i*1.05+k; e = np.array([math.cos(a)*1.1, math.sin(a)*1.1, 3.4+r.uniform(-.3, 1.1)]); q.tube('int', [[.02, 0, 2.0+i*.15], (np.array([.02, 0, 2.2])+e)/2+[0, 0, .15], e], np.array([.05, .035, .015]), 5, '#5a4a3c'); leaves(q, e+[0, 0, .3], 1.05*r.uniform(.8, 1.15), 480, .23, r, GR)
    leaves(q, np.array([.05, 0, 4.7]), 1.2, 620, .23, r, GR); objs['tree%d' % k] = q.merged()
for k in range(2):
    r = rnd(60+k); q = Q()
    for i in range(3): leaves(q, np.array([(i-1)*.55, r.uniform(-.08, .08), .12+.1*r.random()]), .42*r.uniform(.8, 1.2), 55, .26, r, GR+(['#c9a23c'] if k else ['#b56a5a']), .85)
    objs['shrub%d' % k] = q.merged()
for k, (top, leg, skin) in enumerate((('#33506a', '#2a2d33', '#b98a68'), ('#d9d6cf', '#5b6470', '#7a5138'), ('#c4532a', '#33373d', '#e0b594'), ('#57745a', '#c9bfa8', '#96674a'))):
    q = Q()
    for s in (-1, 1): q.tube('int', [[s*.09, s*.10, .04], [s*.09, s*.03, .48], [s*.08, 0, .90]], np.array([.055, .062, .085]), 7, leg); q.tube('int', [[s*.20, 0, 1.42], [s*.25, -.02, 1.15], [s*.22, .10, .92]], np.array([.055, .045, .035]), 6, top); q.box('int', (s*.09, s*.10+.05, .035), (.045, .12, .035), 0, '#22252a')
    q.tube('int', [[0, 0, .86], [0, 0, 1.05], [0, .01, 1.35], [0, 0, 1.47]], np.array([.15, .145, .185, .09]), 9, top); q.tube('int', [[0, 0, 1.44], [0, .01, 1.55]], .05, 6, skin); P, I = icosphere(1); q.mesh('int', P*[.085, .10, .12]+[0, .015, 1.65], I, skin); q.mesh('int', P*[.092, .10, .10]+[0, -.012, 1.69], I, '#2b211b'); objs['man%d' % k] = q.merged()
q = Q(); c = circ(1.05, 20); q.quads('gl', np.stack([np.c_[c, 0*c[:, 0]], np.c_[np.roll(c, -1, 0), 0*c[:, 0]], np.c_[np.roll(c, -1, 0), 0*c[:, 0]+2.7], np.c_[c, 0*c[:, 0]+2.7]], 1), (.9, .96, .95)); q.prof('cer', c, [(-.55, -.45), (-.1, -.25), (.06, -.1), (.06, .12), (-.1, .12)], '#f0eee8'); q.cap('int', c, .06, '#8a6a4a'); q.prof('cer', c, [(-.1, 2.62), (.06, 2.62), (.06, 2.85), (-.2, 3.05), (-1.05, 3.1)], '#f0eee8'); q.cap('lamp', circ(.7, 16), 2.6, '#fff0d8'); q.bars('met', np.c_[c, 0*c[:, 0]][::4], np.c_[c, 0*c[:, 0]+2.7][::4], np.c_[c, 0*c[:, 0]][::4], .06, .04, '#aeb3b6', back=True); q.prof('met', circ(1.03, 20), [(0, 1.0), (.04, 1.0), (.04, 1.06), (0, 1.06)], '#c4c7c9')
for x in objs['man1']: q.d.setdefault(x['mat'], []).append(((x['P']+[.3, .1, .06]).astype(np.float32), x['I'], x['C'], None, None))
objs['cabin'] = q.merged()
q = Q()      # helical rotor, unit height and radius
for k in range(3):
    zz = np.linspace(0, 1, 15); a = k*2*math.pi/3+zz*1.6; P = np.c_[np.cos(a), np.sin(a), zz]; tn = np.c_[-np.sin(a), np.cos(a), 0*a]; ra = np.c_[np.cos(a), np.sin(a), 0*a]; e0, e1, m0, m1 = P+tn*.17, P-tn*.12, P+ra*.03, P-ra*.02
    for A, B in ((e0, m0), (m0, e1), (e1, m1), (m1, e0)): q.quads('cer', np.stack([A[:-1], A[1:], B[1:], B[:-1]], 1), '#f2f1ec')
    for i in (3, 11): q.bars('met', [[0, 0, zz[i]]], [P[i]], tn[i], .012, .05, '#c4c7c9', back=True)
q.tube('met', [[0, 0, -.06], [0, 0, 1.06]], .035, 10, '#b9bec1'); objs['rotor'] = q.merged()
q = Q(); P, I = icosphere(3); B = np.sign(P)*np.abs(P)**[.8, .8, .9]; q.mesh('cer', B*[2.35, 1.02, .52]+[0, 0, .78], I, '#e9e7e1', smooth_normals(B*[2.35, 1.02, .52], I)); q.mesh('dark', P*[1.45, .86, .52]+[.12, 0, 1.12], I, '#15191d', nz(P/[1.45, .86, .52]))
for x in (-1.5, 1.5):
    for y in (-1, 1): q.prof('cer', circ(.52, 18, (x, y*1.15)), [(-.1, .55), (0, .62), (0, .85), (-.1, .9), (-.1, .55)], '#d6d4cd'); q.tube('met', [[x, y*.8, 0], [x, y*.7, .5]], .05, 6, '#5a6166')
q.box('sig', (2.28, 0, .80), (.05, .55, .04), 0, '#fff1cf'); q.box('sig', (-2.28, 0, .84), (.05, .6, .03), 0, '#ff4a30'); objs['pod'] = q.merged()
save_asset(HERE+'/towers.npz', objs); json.dump({k: [[float(y) for y in x] for x in v] for k, v in EX.items()}, open(HERE+'/extras.json', 'w')); print({k: len(v) for k, v in EX.items()}, 'total tris', sum(len(x['I']) for o in objs.values() for x in o))
