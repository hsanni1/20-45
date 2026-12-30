"""The rest of the city: blocks, high buildings, streets with traffic, river, sea, hills. Built by run_build.sh"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path[:0] = [ROOT+'/lume', ROOT]
import numpy as np, lume
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); T = HERE+'/tex/'; SEA = (1.5, 2.0, 1.6)
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; m = lambda n, **k: S.mat('sky_'+n, **k); mats = dict(
            matte=m('matte', base=T+'panel.png', proj='box', tile=9.6, vcol=True, rough=.75, spec=.4, noise=.10, noise_scale=.12, val_var=.14, hue_var=.03, sat_var=.25),
            satin=m('satin', base=T+'panel.png', proj='box', tile=9.6, vcol=True, rough=.42, spec=.5, noise=.06, noise_scale=.15, rough_var=.12, val_var=.08, sat_var=.3),
            metal=m('metal', base=(1, 1, 1), vcol=True, metal=.8, rough=.38, rough_var=.12, noise=.08, noise_scale=.4),
            ga=m('ga', base=T+'win_a.png', vcol=True, rough=.05, metal=.55, spec=.6, nbump=.010, nbump_scale=.35, hue_var=.05, val_var=.22, sat_var=.4),
            gb=m('gb', base=T+'win_b.png', vcol=True, rough=.06, metal=.30, spec=.6, nbump=.010, nbump_scale=.4, val_var=.15),
            rail=m('rail', base=(1, 1, 1), vcol=True, rough=.08, metal=.25, spec=.6), pane=m('pane', base=(.93, .97, .96), glass=1, thin=1, ior=1.5, rough=.02),
            gh=m('gh', base=(.52, .63, .56), rough=.12, spec=.6, trans=.35, noise=.25, noise_scale=.3), solar=m('solar', base=T+'solar.png', rough=.12, spec=.6, coat=.5),
            green=m('green', base=T+'green.png', proj='box', tile=14., vcol=True, rough=.9, spec=.2, noise=.25, noise_scale=.08, nbump=.35, nbump_scale=1.6), leaf=m('leaf', base=(1, 1, 1), vcol=True, rough=.75, spec=.25, trans=.35, noise=.22, noise_scale=.7, hue_var=.03, val_var=.15),
            water=m('water', kind='water', base=(.016, .045, .050), rough=.04, spec=.5, p=(3.2, .10, .8)), foam=m('foam', base=(.60, .66, .66), rough=.8),
            land=m('land', base=T+'green.png', proj='box', tile=160., rough=.95, spec=.15, noise=.35, noise_scale=.004), car=m('car', base=(1, 1, 1), rough=.25, coat=.6, spec=.5), lamp=m('lamp', base=(.8, .8, .8), emit=(9, 9, 8)), lampr=m('lampr', base=(.5, .05, .02), emit=(8, .5, .2)))
        for k, w in enumerate((0, .10, .22, .40, .62, .85, 1.)): mats['sea%d' % k] = m('sea%d' % k, kind='water', base=(.012, .045, .062), rough=.05, spec=.5, p=(9., .12, 1.6), emit=tuple(w*np.array(SEA)))
        for k, (f, e) in enumerate(((.55, (.16, .26, .30)), (.30, (.45, .72, .80)), (.12, (.80, 1.22, 1.28)))): mats['hill%d' % k] = m('hill%d' % k, base=(.10*f, .15*f, .07*f), rough=.95, spec=.1, noise=.5, noise_scale=.004, emit=e)
        for f in os.listdir(T):
            if f.startswith('g_'): mats[f[:-4]] = m(f[:-4], base=T+f, rough=.82, spec=.35, val_var=.06)
        pid = {}; pl = np.load(HERE+'/place.npz'); M = {k[2:]: pl[k] for k in pl.files if k.startswith('m_')}; r = np.random.default_rng(3)
        for f, pre in (('tiles', ''), ('towers', 'T_'), ('land', '')):
            for n, q in S.load(HERE+'/%s.npz' % f, mats, 2, only=[k[len(pre):] for k in M if k.startswith(pre)]+['car', 'bus', 'boat', 'land']).items(): pid[pre+n] = q
        for n, X in M.items():
            k = len(X); v = 1+r.uniform(-.07, .05, (k, 1)); S.scatter(pid[n], X, tint=np.hstack([np.clip(v*(1+r.uniform(-.02, .02, (k, 3))), 0, 1.1), r.random((k, 1))]))
        S.place(pid['land'])
        # street traffic: everyone at one speed on a street, nose to tail in small groups
        A = []; 
        for i, (x, y, dx, dy, l) in enumerate(pl['streets']):
            for s in (-1, 1):
                n = max(int(l/52), 1); g = (np.arange(n)+r.uniform(-.38, .38, n))*l/n; A.append(np.c_[np.tile([x, y, dx, dy, l, s, r.uniform(9, 14)], (n, 1)), g])
        A = np.vstack(A); b = r.random(len(A)) < .07; self.st = [A[~b], A[b]]; col = np.array([(.82, .82, .80), (.75, .76, .78), (.16, .18, .20), (.45, .47, .50), (.70, .16, .06), (.80, .50, .08), (.08, .30, .33), (.86, .84, .78)]); self.h = [S.scatter(pid[n], self._m(a, 0.), tint=np.hstack([col[r.integers(0, 8, len(a))], r.random((len(a), 1))])) for n, a in zip(('car', 'bus'), self.st)]
        R = pl['river']; self.R = R; self.rs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[:, :2], axis=0), axis=1))]; k = 16; self.bs, self.bv, self.bo = r.uniform(0, self.rs[-1], k), r.uniform(5, 9, k)*np.where(np.arange(k) % 2, 1, -1), r.uniform(14, 40, k); self.hb = S.scatter(pid['boat'], self._b(0.), tint=np.c_[np.ones((k, 3)), r.random(k)]); self.cars = len(A)
    def _m(self, a, t):
        x, y, dx, dy, l, s, v, g = a.T; u = (g+v*(t+60)) % l; k = np.clip(np.minimum(u, l-u)/12., 0, 1); k = np.maximum(k, 1e-3); d = np.where(s > 0, u, l-u); X, Y = dx*s, dy*s; M = np.zeros((len(a), 3, 4)); o = 1.95; M[:, 0, 1] = X*k; M[:, 1, 1] = Y*k; M[:, 0, 0] = Y*k; M[:, 1, 0] = -X*k; M[:, 2, 2] = k; M[:, 0, 3] = x+dx*d+Y*o; M[:, 1, 3] = y+dy*d-X*o; M[:, 2, 3] = L.GROUND-.02; return M
    def _b(self, t):
        s = (self.bs+self.bv*t) % self.rs[-1]; p = np.stack([np.interp(s, self.rs, self.R[:, i]) for i in (0, 1)], 1); q = np.stack([np.interp(s+4, self.rs, self.R[:, i]) for i in (0, 1)], 1); f = (q-p)*np.sign(self.bv)[:, None]; f /= np.linalg.norm(f, axis=1, keepdims=True); M = np.zeros((len(s), 3, 4)); M[:, 0, 1], M[:, 1, 1], M[:, 0, 0], M[:, 1, 0] = f[:, 0], f[:, 1], f[:, 1], -f[:, 0]; M[:, 2, 2] = 1; M[:, 0, 3] = p[:, 0]+f[:, 1]*self.bo; M[:, 1, 3] = p[:, 1]-f[:, 0]*self.bo; M[:, 2, 3] = L.GROUND-.3; return M
    def update(self, t):
        d = self.S.dt
        for h, a in zip(self.h, self.st):
            A, C = self._m(a, t), self._m(a, t+d); j = np.linalg.norm(A[:, :2, 3]-C[:, :2, 3], axis=1) > 5; C[j] = A[j]; self.S.move(h, A, C)
        self.S.move(self.hb, self._b(t), self._b(t+d))
