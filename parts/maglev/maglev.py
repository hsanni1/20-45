"""THE MAGNETIC TRAIN: guideway on L.MAGLEV, piers, the station NORTH ARC (s 966..1056), 8-car trains.
API: Part.TRAINS / nose(t): list of (s of the nose, speed) that run at time t. The train is 197 m long behind its nose. No material of ours stands wider than 1.95 m from the lane, 3.9 m above it, 2.9 m below (station 8.2 m, 8.7 m)."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT); sys.path.insert(0, ROOT+'/parts/people')
import numpy as np, lume
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from line import LINE
from lume import *
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); BANK = 1.; PITCH, N = 24.0, 8
def nose(t):
    """two trains at a time: (s, v) or None"""
    a = (725+85*(t-24.7), 85.) if t < 42 else (550-95*(t-47.9), -95.) if t < 52 else (515-45*(t-56.6), -45.); b = (130-95*(t-47.9), -95.) if 38 < t < 52 else None; return [a, b]
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; m = lambda n, **k: S.mat('maglev_'+n, **k); g = {}
        g['white'] = m('white', base='#e6e7e3', rough=.20, coat=.6, coat_rough=.06, noise=.05, noise_scale=.35, rough_var=.18, nbump=.006, nbump_scale=.5); g['skirt'] = m('skirt', base='#2b2e32', rough=.36, noise=.22, noise_scale=1.1, rough_var=.3); g['under'] = m('under', base='#141618', rough=.6); g['black'] = m('black', base='#08090a', rough=.5); g['frame'] = m('frame', base='#0d0f12', rough=.10, coat=.5, coat_rough=.03); g['visor'] = m('visor', base='#07090c', rough=.05, spec=.7, coat=1., coat_rough=.02); g['roof'] = m('roof', base='#a9adaf', rough=.4, noise=.12, noise_scale=1.5, rough_var=.3)
        g['stripe'] = m('stripe', base='#d2440f', rough=.24, coat=.5, coat_rough=.06); g['lamp'] = m('lamp', base='#ffffff', rough=.3, emit=(38., 37., 34.)); g['glass'] = m('glass', glass=1, thin=1, base='#b9c6c4', rough=0.); g['teal'] = m('teal', base='#0f5a58', rough=.4, emit=(.5, 5., 4.4))
        g['floor'] = m('floor', base='#5d5a55', rough=.7); g['inner'] = m('inner', base='#e9e2d4', rough=.6, emit=(1.3, 1.1, .8)); g['tube'] = m('tube', base='#fff3df', rough=.5, emit=(48., 40., 29.)); g['seat'] = m('seat', base='#1f5d63', rough=.8, noise=.15, noise_scale=5); g['folk'] = m('folk', base=(1, 1, 1), vcol=True, rough=.8)
        g['beam'] = m('beam', base='#cfcfc9', rough=.5, noise=.16, noise_scale=.16, rough_var=.3, nbump=.03, nbump_scale=2.5, spec=.4); g['pier'] = m('pier', base='#c9c8c1', rough=.62, noise=.18, noise_scale=.22, rough_var=.25, nbump=.03, nbump_scale=2., spec=.35); g['conc'] = m('conc', base='#8d8b84', rough=.85, noise=.3, noise_scale=.7); g['groove'] = m('groove', base='#33363a', rough=.5)
        g['light'] = m('light', base='#fff6ea', rough=.4, emit=(6., 5.6, 4.8)); g['rail'] = m('rail', base='#7c8286', metal=.9, rough=.32, noise=.2, noise_scale=.8, rough_var=.3); g['duct'] = m('duct', base='#6d7276', metal=.6, rough=.45, noise=.2, noise_scale=1.); g['dark'] = m('dark', base='#26292c', rough=.5, metal=.3, noise=.15); g['coil'] = m('coil', base='#6b4a35', rough=.42, metal=.5, noise=.25, noise_scale=1.6, rough_var=.2); g['plate'] = m('plate', base='#4b5054', rough=.45, metal=.6, noise=.25, noise_scale=.9, rough_var=.3)
        g['beacon'] = m('beacon', base='#ffb060', rough=.4, emit=(9., 4., .8)); g['text'] = m('text', base='#1b1d20', rough=.5); g['deck'] = m('deck', base='#b9b4aa', rough=.6, noise=.12, noise_scale=.6, rough_var=.2); g['strip'] = m('strip', base='#e2a81a', rough=.6); g['sglass'] = m('sglass', glass=1, thin=1, base='#d3e2de', rough=0.); g['steel'] = m('steel', base='#c4c7c8', metal=1, rough=.3); g['pv'] = m('pv', base='#10192c', rough=.15, coat=.8, coat_rough=.03); g['wood'] = m('wood', base='#8b5e38', rough=.6, noise=.25, noise_scale=9); g['screen'] = m('screen', base='#0a1216', rough=.1, emit=(.8, 2.6, 2.8))
        o = S.load(HERE+'/maglev.npz', g, 2); S.place(o['way']); self.h = [(S.scatter(o['mid'], np.repeat(np.eye(4)[None], N-2, 0)), S.scatter(o['nose'], np.repeat(np.eye(4)[None], 2, 0))) for _ in range(2)]
        try:
            import people; P = people.People(S); I = np.load(HERE+'/info.npz')['people']; names = ['talk_a', 'talk_b', 'talk_c', 'walk_woman', 'walk_man', 'walk_elder']; [P.add(names[i % 6], M, lod=1) for i, M in enumerate(I)]
        except Exception as e: print('maglev: no people', e)
    def cars(self, s, v):
        """matrices of the 8 cars: each rides on two points 8 m before and behind its middle"""
        k = np.sign(v); c = s-k*(12.6+PITCH*np.arange(N)); a, b = LINE.mats(c+k*8, 0, 0, BANK), LINE.mats(c-k*8, 0, 0, BANK); p = (a[:, :3, 3]+b[:, :3, 3])/2; f = a[:, :3, 3]-b[:, :3, 3]; f /= np.linalg.norm(f, axis=1, keepdims=True); u = a[:, :3, 2]+b[:, :3, 2]; r = np.cross(f, u); r /= np.linalg.norm(r, axis=1, keepdims=True); u = np.cross(r, f); M = np.tile(np.eye(4), (N, 1, 1)); M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], M[:, :3, 3] = r, f, u, p; M[-1, :3, :2] *= -1; ok = (c > 14) & (c < L.MAGLEV.len-14); M[~ok, 2, 3] = -400; return M
    def update(self, t):
        S, dt = self.S, self.S.dt
        for (hm, hn), q in zip(self.h, nose(t)):
            on = q is not None and -200 < q[0] < L.MAGLEV.len+200; S.show(hm, on); S.show(hn, on)
            if on: A, B = self.cars(*q), self.cars(q[0]+q[1]*dt, q[1]); B[A[:, 2, 3] < -300] = A[A[:, 2, 3] < -300]; A[B[:, 2, 3] < -300] = B[B[:, 2, 3] < -300]; S.move(hm, A[1:-1], B[1:-1]); S.move(hn, A[[0, -1]], B[[0, -1]])
