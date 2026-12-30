"""DELIVERY DRONES in thin streams, lifters at the building site, one parcel for the studio. PAD: middle of the landing pad in front of the terrace edge."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np, lume, math
from lume import *
from scipy.interpolate import PchipInterpolator
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); PAD = np.array([1.30, 7.0, -.80])
def _hw(s0, s1, off, up): s = np.linspace(s0, s1, 14); p = L.HWY.at(s, np.full(14, off)); p[:, 2] = L.DECK_A+up; return p
_s = lambda y: float(np.interp(y, L.HWY.P[L.HWY.P[:, 1] > 80][:, 1], L.HWY.S[L.HWY.P[:, 1] > 80]))
#          path, speed, gap, seed
STREAMS = [(_hw(_s(175), _s(470), -8.5, 8.8), 17., 21., 3),       # over the highway, with us, on our left
           (_hw(_s(175), _s(470), 8.5, 9.6)[::-1], 15., 25., 5),   # against us, on our right
           ([(182, 384, 76), (150, 420, 68), (100, 470, 55), (52, 545, 50), (0, 560, 47), (-60, 520, 46), (-112, 418, 48)], 14., 34., 7),
           ([(192, 150, 32), (120, 198, 31), (94, 203, 31), (76, 194, 29), (62, 165, 23), (60, 120, 16), (66, 80, 11), (110, 52, 10), (190, 40, 14)], 13., 28., 9),
           ([(-120, 84, 9), (-60, 66, 4), (-20, 57, 1.6), (14, 56, 1.2), (50, 62, 3), (90, 84, 7), (140, 110, 9)], 11., 30., 11),
           ([(150, 70, 24), (80, 58, 17), (30, 50, 15), (-20, 52, 15), (-70, 74, 19), (-130, 120, 28)], 12., 38., 13),
           ([(-66, 262, 22), (-34, 246, 20), (0, 236, 19), (36, 214, 18), (56, 180, 17), (100, 150, 18), (150, 160, 26)], 12., 36., 15)]
HAUL = [([(-150, 640, 74), (-70, 560, 62), (-30, 512, 53), (-22, 470, 51), (-60, 420, 50), (-112, 418, 47)], 8., 90., 21)]
T0 = 51.9
#               t     x     y    z     yaw     the guest at the terrace
_K = np.array([(51.5, 26, 60, 13, 158), (53.2, 12, 32, 6.5, 157), (54.4, 4.2, 14.5, 2.6, 158), (55.1, 1.75, 8.3, .95, 168), (55.55, 1.32, 7.05, .12, 178), (56.0, 1.30, 7.0, -.27, 180), (56.35, 1.30, 7.0, -.421, 180), (56.75, 1.30, 7.0, -.421, 180), (57.3, 1.29, 7.02, .05, 178), (57.8, 1.0, 7.8, .75, 145), (58.5, -2.2, 13., 2.4, 40), (59.6, -14, 30, 6., 32)], float)
_P = PchipInterpolator(_K[:, 0], _K[:, 1:], axis=0); _W = np.arange(-.2, .201, .05); _G = np.exp(-.5*(_W/.09)**2); _G /= _G.sum()
def guest(t):
    """matrix of the drone that brings the parcel"""
    p, v, c = (sum(g*_P(t+k, d) for g, k in zip(_G, _W)) for d in (0, 1, 2)); air = float(1-L.sm(56.2, 56.35, t)*(1-L.sm(56.72, 56.85, t))); p[2] = max(p[2], -.421); y = math.radians(p[3]); f = np.array([-math.sin(y), math.cos(y)]); r = np.array([math.cos(y), math.sin(y)])
    pit = (np.clip((c[:2] @ f)*1.2+(v[:2] @ f)*.7, -14, 14)+.7*math.sin(3.1*t))*air; rol = (np.clip((c[:2] @ r)*1.2+(v[:2] @ r)*.7, -14, 14)+.8*math.sin(2.3*t+1))*air; return TRS((p[0]+.012*math.sin(2.7*t)*air, p[1], p[2]), (-pit, rol, p[3]))
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; m = lambda n, **k: S.mat('drones_'+n, **k); g = {}
        g['white'] = m('white', base='#e9e8e3', rough=.28, coat=.35, coat_rough=.12, noise=.05, noise_scale=5, rough_var=.2, val_var=.04); g['graphite'] = m('graphite', base='#25282b', rough=.42, noise=.15, noise_scale=8, rough_var=.25); g['seam'] = m('seam', base='#0c0d0e', rough=.6); g['accent'] = m('accent', base='#dd5312', rough=.32, coat=.3, noise=.05); g['yellow'] = m('yellow', base='#e3a216', rough=.36, coat=.3, noise=.10, noise_scale=3, rough_var=.25); g['visor'] = m('visor', base='#07090b', rough=.06, coat=1.); g['lens'] = m('lens', base='#05060c', rough=.02, coat=1., spec=.8); g['ink'] = m('ink', base='#191b1e', rough=.5)
        g['disc'] = m('disc', glass=1, thin=1, ior=1.12, base=(.55, .56, .58), rough=.0); g['disc2'] = m('disc2', glass=1, thin=1, ior=1.12, base=(.74, .75, .77), rough=.0); g['steel'] = m('steel', base='#a9adb0', metal=1, rough=.35)
        g['red'] = m('red', base='#ff3020', emit=(26., 1.6, .8)); g['green'] = m('green', base='#30ff60', emit=(1., 20., 5.)); g['lamp'] = m('lamp', base='#ffffff', emit=(30., 30., 28.)); g['beacon'] = m('beacon', base='#ff9030', emit=(30., 9., 1.))
        g['box'] = m('box', base='#b98a5a', rough=.8, noise=.10, noise_scale=9, val_var=.12, nbump=.03, nbump_scale=60); g['tape'] = m('tape', base='#2c6a69', rough=.4); g['label'] = m('label', base='#efeee9', rough=.5); g['crate'] = m('crate', base='#2b6467', rough=.5, noise=.12, noise_scale=3); g['panel'] = m('panel', base='#d9d8d2', rough=.4, noise=.06); g['pglass'] = m('pglass', base='#24333a', rough=.06, coat=1.)
        g['rubber'] = m('rubber', base='#2d3033', rough=.75, noise=.25, noise_scale=6, nbump=.06, nbump_scale=140); g['padlight'] = m('padlight', base='#d8fff6', emit=(1.6, 7.5, 6.6)); g['mark'] = m('mark', base='#e6e4dc', rough=.6, noise=.15, noise_scale=12)
        o = self.o = S.load(HERE+'/drones.npz', g, 2); r = np.random.default_rng(2); self.q = []
        for lst, body, load in ((STREAMS, 'drone', 'parcel'), (HAUL, 'lifter', 'crate')):
            for pts, v, gap, seed in lst:
                ln = L.Lane(pts); f = L.flow(ln, v, gap, seed, .22); n = len(f(0.)); ph = r.uniform(0, 6.28, (n, 4)); full = r.random(n) < .85; I = np.repeat(np.eye(4)[None], n, 0)
                hb = S.scatter(o[body], I, None, np.c_[np.ones((n, 3)), r.random(n)]); C = np.array([(1, 1, 1), (1.05, 1.1, 1.2), (.75, .72, .7), (1.2, 1.25, 1.3), (.9, .75, .65)])[r.integers(5, size=n)] if load == 'parcel' else np.ones((n, 3)); hp = S.scatter(o[load], I, None, np.c_[C, r.random(n)]); self.q.append((ln, f, v, ph, full, hb, hp, load))
        S.place(o['pad'], TRS(PAD)); self.g = S.place(o['drone'], np.eye(4)); self.gp = S.place(o['parcel'], np.eye(4)); self.lh = S.place(o['lifter'], np.eye(4)); self.lp = S.place(o['panels'], np.eye(4))
    def mats(self, ln, f, v, ph, t):
        s = f(t); M = ln.mats(s, .35*np.sin(.5*t+ph[:, 0]), .22*np.sin(.8*t+ph[:, 1]), .35); a = np.radians(-(6+.35*abs(v))+1.2*np.sin(1.9*t+ph[:, 2])); b = np.radians(2.*np.sin(1.4*t+ph[:, 3])); c, n = np.cos(a)[:, None], np.sin(a)[:, None]; y, z = M[:, :3, 1].copy(), M[:, :3, 2].copy(); M[:, :3, 1] = y*c+z*n; M[:, :3, 2] = z*c-y*n; x, z = M[:, :3, 0].copy(), M[:, :3, 2].copy(); c, n = np.cos(b)[:, None], np.sin(b)[:, None]; M[:, :3, 0], M[:, :3, 2] = x*c-z*n, z*c+x*n; return s, M
    def positions(self, t): return np.vstack([self.mats(ln, f, v, ph, t)[1][:, :3, 3] for ln, f, v, ph, *_ in self.q])
    def hover(self, t):
        """a lifter lets a pack of facade panels down beside the building site"""
        k = float(L.sm5(27.5, 34.5, t)); return TRS((-19.+.10*math.sin(.9*t)-1.5*k, 478.+.08*math.sin(1.2*t+1), 47.5-6.*k), (1.2*math.sin(1.3*t), 1.0*math.sin(1.1*t+2), 62+2*math.sin(.6*t)))
    def update(self, t):
        S, dt = self.S, self.S.dt; X = np.eye(4); X[2, 3] = -.225
        for ln, f, v, ph, full, hb, hp, load in self.q:
            s, A = self.mats(ln, f, v, ph, t); s1, B = self.mats(ln, f, v, ph, t+dt); j = abs(s1-s) > 5; A[j, :3, :3] *= 1e-4; B[j] = A[j]; S.move(hb, A, B); e = ~full
            if load == 'parcel': A, B = A @ X, B @ X
            A = A.copy(); B = B.copy(); A[e, :3, :3] *= 1e-4; B[e, :3, :3] *= 1e-4; S.move(hp, A, B)
        A, B = self.hover(t), self.hover(t+dt); on = 23 < t < 40; S.show(self.lh, on); S.show(self.lp, on); S.move(self.lh, A, B); S.move(self.lp, A, B)
        on = t > T0; S.show(self.g, on); S.show(self.gp, on)
        if on:
            A, B = guest(t), guest(t+dt); S.move(self.g, A, B); td = 56.55
            if t < td: S.move(self.gp, A @ X, B @ X)
            else: k = float(L.sm(td, td+.08, t)); Q = guest(td) @ X; Q[2, 3] += (PAD[2]+.128-Q[2, 3])*k; S.move(self.gp, Q, Q)
