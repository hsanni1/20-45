"""Driverless traffic on all of L.ROADS. Every vehicle is a pure function of t; platoons run 1.5 to 2 m apart. build: python3 build_tex.py; python3 build_cars.py
API: Part.near(t) -> list of (model, 4x4) for the detailed vehicles; veh(t) -> model names, (n,4,4)"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume')
import numpy as np, lume
from lume import *
from lume import srgb
from film import layout as L, camera as K
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = ['pod0', 'pod1', 'compact0', 'compact1', 'shuttle0', 'freight0']; LEN = np.array([4.7, 4.7, 3.3, 3.3, 6.8, 14.86]); MID = np.array([0, 0, 0, 0, 0, 1.0])      # length, and where the middle lies ahead of the model's origin
FAR = ['far_pod0', 'far_pod0', 'far_compact0', 'far_compact0', 'far_shuttle0', 'far_freight']
COL = dict(white='#eef0ee', pearl='#e2dccf', graphite='#3b3f45', red='#6e0e13', teal='#0d4a52', yellow='#d99a16', sand='#bda582', blue='#5d7488'); CN = list(COL); CW = np.array([.25, .15, .14, .11, .14, .07, .10, .04]); CC = np.array([lume.srgb(c) for c in COL.values()], float)
P0, P1, C0, C1, SH, FR = range(6)
# (road, offset, direction, speed m/s, share of freight, anchor). anchor: (time, s of the platoon's rear bumper, [(model, colour)...] from the last car to the first)
HERO = {4.6: (24.3, 613.5, [(P0, 'teal'), (C0, 'yellow'), (P1, 'pearl'), (P0, 'red'), (C1, 'white'), (P0, 'graphite'), (SH, 'white')]),
        8.4: (24.3, 616.0, [(C1, 'red'), (P0, 'white'), (C0, 'teal'), (SH, 'sand'), (P1, 'graphite'), (P0, 'yellow')]),
        12.2: (24.3, 622.0, [(P1, 'sand'), (P0, 'graphite'), (FR, 'white'), (FR, 'white'), (FR, 'white')]),
        16.: (24.3, 600.0, [(SH, 'teal'), (P0, 'white'), (P1, 'red'), (C0, 'white')])}
SPEED = {4.6: 46., 8.4: 48., 12.2: 51.5, 16.: 56.}
def lanes():
    out = []
    for i, (ln, w) in enumerate(L.ROADS):
        if ln.name == 'main':
            for o in L.HWY_LANES: out.append((i, o, 1, SPEED[o], {4.6: .0, 8.4: .10, 12.2: .28, 16.: .20}[o], HERO[o])); out.append((i, -o, -1, SPEED[o]+1.5, {4.6: .12, 8.4: .15, 12.2: .22, 16.: .32}[o], None))
        elif ln.name == 'helix': out += [(i, 1.9, 1, 9., 0., None), (i, -1.9, -1, 9., 0., None)]
        else: out += [(i, 3., 1, 20.+2*i, .05, None), (i, -3., -1, 23.+1.5*i, .05, None)]
    return out
class Traffic:
    def __init__(s):
        s.L = lanes(); s.sig = []; R = []
        for k, (i, off, d, v, fr, hero) in enumerate(s.L):
            ln = L.ROADS[i][0]; ds = np.gradient(ln.S)*(1+ln.curv*off); g = np.cumsum(ds)-ds[0]; s.sig.append(g); tot = g[-1]; r = np.random.default_rng(100+k); small = ln.name == 'helix'; main = ln.name == 'main'; pos = 0.; pend = list(hero[2]) if hero else []; base = (np.interp(hero[1], ln.S, g)-v*hero[0]) if hero else r.uniform(0, tot); first = bool(hero); jit = 0.
            while True:         # platoon after platoon until the lane is full
                if not first:
                    if r.random() < fr: pend = [(FR, CN[r.choice([0, 0, 1, 6, 4])]) for _ in range(r.integers(2, 6))]
                    else:
                        n = r.integers(3, 9) if main else r.integers(1, 5); mix = r.dirichlet([1.3, 1.1, .45]); pend = []
                        for _ in range(n): q = r.choice(3, p=mix); pend.append(([P0, C0, SH][q]+(int(r.integers(2)) if q < 2 else 0), CN[r.choice(len(CN), p=CW)]))
                pl = sum(LEN[m] for m, _ in pend)+1.75*len(pend); gap = r.uniform(26, 85) if main else r.uniform(9, 24) if small else r.uniform(22, 70)
                if pos+pl+gap > tot-8: break
                jit = r.uniform(-.10, .10); g1 = r.uniform(1.5, 2.0)
                for m, c in pend: R.append((k, base+d*(pos+LEN[m]/2-(MID[m])), m, CN.index(c), off+jit*(0 if first else 1)+r.uniform(-.03, .03), r.random(), r.integers(5), r.integers(5))); pos += LEN[m]+g1
                pos += gap; first = False
        A = np.array(R); s.lane = A[:, 0].astype(int); s.s0 = A[:, 1]; s.model = A[:, 2].astype(int); s.col = A[:, 3].astype(int); s.off = A[:, 4]; s.seed = A[:, 5]; s.box = A[:, 6:8].astype(int); s.v = np.array([q[2]*q[3] for q in s.L])[s.lane]; s.flip = np.array([q[2] < 0 for q in s.L])[s.lane]; s.tot = np.array([g[-1] for g in s.sig])[s.lane]; s.by = [np.flatnonzero(s.lane == k) for k in range(len(s.L))]; s.n = len(A)
    def mats(s, t, sel=None):
        """(n,4,4) and the position along the lane (to see a jump at the end)"""
        M = np.zeros((s.n, 4, 4)); q = (s.s0+s.v*t) % s.tot
        for k, ix in enumerate(s.by):
            ln = L.ROADS[s.L[k][0]][0]; M[ix] = ln.mats(np.interp(q[ix], s.sig[k], ln.S), s.off[ix], 0., 0.); f = s.flip[ix]; M[ix[f], :3, 0] *= -1; M[ix[f], :3, 1] *= -1
        return M, q
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; mt = lambda n, **k: S.mat('cars_'+n, **k); T = HERE+'/tex/'; g = {}
        g['paint'] = mt('paint', base=(.95, .95, .95), rough=.38, spec=.5, coat=1., coat_rough=.035, vcol=True, noise=.05, noise_scale=1.5, rough_var=.15, nbump=.006, nbump_scale=1.2, val_var=.05)
        g['dark'] = mt('dark', base='#26292c', rough=.48, vcol=True, noise=.15, noise_scale=6, rough_var=.2); g['trimk'] = mt('trimk', base='#141517', rough=.38, noise=.1); g['black'] = mt('black', base='#070809', rough=.12, spec=.5, coat=1., coat_rough=.03, rough_var=.1); g['gap'] = mt('gap', base='#050505', rough=.9, spec=.1); g['well'] = mt('well', base='#0c0c0d', rough=.9, spec=.2); g['rubber'] = mt('rubber', base='#1b1b1c', rough=.78, noise=.25, noise_scale=7, rough_var=.2)
        g['rim'] = mt('rim', base='#b9bcbf', metal=1., rough=.28, noise=.08, noise_scale=9); g['rimblur'] = mt('rimblur', base='#4c4f53', metal=.8, rough=.42, noise=.1); g['trim'] = mt('trim', base='#c6c8c9', metal=1., rough=.24); g['steel'] = mt('steel', base='#8d9094', metal=.85, rough=.42, vcol=True, noise=.25, noise_scale=5, rough_var=.25); g['white'] = mt('white', base='#dcdedd', rough=.42, vcol=True, noise=.08); g['solar'] = mt('solar', base='#0a1020', rough=.16, coat=1., coat_rough=.03, noise=.2, noise_scale=8)
        g['glass'] = mt('glass', glass=1, thin=1, base='#e6efed', rough=0.); g['glassd'] = mt('glassd', base='#0b1114', rough=.06, spec=.6, coat=1., coat_rough=.02); g['lining'] = mt('lining', base='#cfc8ba', rough=.8, noise=.08); g['carpet'] = mt('carpet', base='#5b554d', rough=.95, noise=.2, noise_scale=20); g['seat'] = mt('seat', base='#c9b79b', rough=.62, noise=.10, noise_scale=9, sheen=.2); g['seat2'] = mt('seat2', base='#8d4f33', rough=.55, noise=.14, noise_scale=9, sheen=.1); g['seam'] = mt('seam', base='#6b5d4a', rough=.8); g['wood'] = mt('wood', base='#a87a4d', rough=.35, coat=.5, coat_rough=.1, noise=.25, noise_scale=14); g['bag'] = mt('bag', base='#39463f', rough=.8, noise=.15); g['folk'] = mt('folk', base=(1, 1, 1), rough=.75, vcol=True, sheen=.15, spec=.3)
        g['orange'] = mt('orange', base='#d8571a', rough=.45, noise=.1); g['yellow'] = mt('yellow', base='#e9b01e', rough=.5, noise=.1); g['screen'] = mt('screen', base='#101820', rough=.1, emit=(.45, .75, .95)); g['glow'] = mt('glow', base='#f2ead8', rough=.5, emit=(5.2, 4.4, 3.3)); g['lw'] = mt('lw', base='#ffffff', rough=.3, emit=(26., 26.5, 27.)); g['lr'] = mt('lr', base='#5a0505', rough=.3, emit=(11., .22, .10)); g['la'] = mt('la', base='#6a3a05', rough=.3, emit=(9., 2.9, .2)); g['sign'] = mt('sign', base='#050505', rough=.2, emit=(7, 7, 7), emit_tex=T+'sign.png')
        for i in range(5): g['cont%d' % i] = mt('cont%d' % i, base=T+'cont%d.png' % i, rough_tex=T+'cont0_r.png', rough=1., spec=.4)
        self.proto = S.load(HERE+'/cars.npz', g, quality=2); self.T = q = Traffic()
        # detail: decided once for the whole film by the nearest approach, so nothing ever pops
        ts = np.arange(L.T_BLACK, L.T_END, .2); best = np.full(q.n, 1e9)
        for t in ts: M, _ = q.mats(t); best = np.minimum(best, np.linalg.norm(M[:, :3, 3]-K.cam(t)['eye'], axis=1))
        self.best = best; near = best < np.where(q.model >= SH, 100., 75.); tint = np.c_[CC[q.col]/.9, q.seed]; self.g = []; self.box = []
        def put(name, ix, tn=None):
            if len(ix): self.g.append((ix, S.scatter(self.proto[name], np.zeros((len(ix), 3, 4))+np.eye(3, 4), np.zeros((len(ix), 3, 4))+np.eye(3, 4)+1e-6, tn)))
        for m, n in enumerate(MODEL):
            ix = np.flatnonzero(near & (q.model == m)); put(n, ix); put('shell_'+n, ix, tint[ix])
        fi = np.flatnonzero(~near); fn = np.array([FAR[m] if m != FR else 'far_freight%d' % q.box[i, 0] for i, m in zip(fi, q.model[fi])])
        for n in np.unique(fn): ix = fi[fn == n]; put(n, ix, np.c_[np.ones((len(ix), 3)), q.seed[ix]] if 'freight' in n else tint[ix])
        ix = np.flatnonzero(near & (q.model == FR)); own = np.r_[ix, ix]; which = np.r_[q.box[ix, 0], q.box[ix, 1]]; y = np.r_[np.full(len(ix), 3.33), np.full(len(ix), -2.86)]
        for b in range(5):
            w = which == b
            if w.any(): A = np.tile(np.eye(4), (w.sum(), 1, 1)); A[:, 1, 3] = y[w]; A[:, 2, 3] = 1.12; put('box%d' % b, own[w]); self.g[-1] = self.g[-1]+(A,)
        self.near_ix = np.flatnonzero(near)
    def update(self, t):
        q = self.T; A, a = q.mats(t); B, b = q.mats(t+self.S.dt); j = np.abs(a-b) > 50; A[j, :3, :3] *= 1e-4; B[j] = A[j]
        for ix, h, *loc in self.g:
            M, N = (A[ix], B[ix]) if not loc else (A[ix]@loc[0], B[ix]@loc[0]); self.S.move(h, M, N)
    def veh(self, t): return [MODEL[m] for m in self.T.model], self.T.mats(t)[0]
    def near(self, t): M = self.T.mats(t)[0]; return [(MODEL[self.T.model[i]], M[i]) for i in self.near_ix]
