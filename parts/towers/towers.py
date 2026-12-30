"""The main towers (L.TOWERS2). Tower 4 only up to z 29. Meshes are baked by build_towers.py."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, json, math; sys.path.insert(0, ROOT+'/lume')
import numpy as np, lume
from lume import *
from film import layout as L, camera as K
HERE = os.path.dirname(os.path.abspath(__file__))
def zrot(p, yaw, s=1.):
    """(n,3,4) upright transforms, yaw in radians, s number, (n,) or (n,3)"""
    p = np.asarray(p, float).reshape(-1, 3); n = len(p); a = np.broadcast_to(yaw, n); s = np.broadcast_to(np.reshape(s, (-1, 1)) if np.ndim(s) == 1 else s, (n, 3)); M = np.zeros((n, 3, 4)); M[:, 0, 0] = np.cos(a)*s[:, 0]; M[:, 1, 0] = np.sin(a)*s[:, 0]; M[:, 0, 1] = -np.sin(a)*s[:, 1]; M[:, 1, 1] = np.cos(a)*s[:, 1]; M[:, 2, 2] = s[:, 2]; M[:, :, 3] = p; return M
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; T = HERE+'/tex/'; W = (1, 1, 1)
        m = dict(cer=S.mat('tw_cer', base=W, vcol=True, rough=.40, rough_var=.12, base_tex=T+'panel.png', proj='box', tile=12.6, noise=.03, noise_scale=.05),
                 conc=S.mat('tw_conc', base=W, vcol=True, rough=.82, base_tex=T+'conc.png', proj='box', tile=9.),
                 met=S.mat('tw_met', base=(.86, .86, .86), vcol=True, metal=.85, rough=.34, rough_var=.10, noise=.05, noise_scale=.3),
                 gl=S.mat('tw_gl', base=W, vcol=True, glass=1, thin=1, ior=2.1, rough=0.),
                 int=S.mat('tw_int', base=W, vcol=True, rough=.8), lamp=S.mat('tw_lamp', base=(.5, .5, .5), emit=(4.6, 4.6, 4.6), vcol_emit=True), sig=S.mat('tw_sig', base=(.4, .4, .4), emit=(7, 7, 7), vcol_emit=True),
                 blink=S.mat('tw_blink', base=(.4, .05, .03), emit=(12, 1.6, .8)), leafy=S.mat('tw_leaf', base=W, vcol=True, rough=.55, trans=.35, val_var=.18, hue_var=.03),
                 sol=S.mat('tw_sol', base=W, base_tex=T+'solar.png', proj='box', tile=6.4, vcol=True, rough=.22, coat=1., coat_rough=.04), paint=S.mat('tw_paint', base=W, vcol=True, rough=.6),
                 net=S.mat('tw_net', base=W, vcol=True, rough=.8, trans=.45), dark=S.mat('tw_dark', base=W, vcol=True, rough=.06, coat=1.), screen=S.mat('tw_screen', base=(.02, .02, .02), rough=.35, emit_tex=T+'life.png', emit=(1.25, 1.25, 1.25)))
        self.m = m; A = load_asset(HERE+'/towers.npz'); pr = {}
        for n, ps in A.items(): pr[n] = S.proto([{**q, 'mat': m[q['mat']]} for q in ps], quality=2)
        for i, o in enumerate(L.TOWERS2): S.place(pr['t%d' % i], TRS((o[0], o[1], L.GROUND)))
        S.place(pr['bridges'], TRS((0, 0, L.GROUND))); E = json.load(open(HERE+'/extras.json')); r = np.random.default_rng(4)
        def many(kind, protos, X, yaw, s, tint=None):
            if len(X):
                for k, p in enumerate(protos): j = np.arange(k, len(X), len(protos)); S.scatter(pr[p], zrot(X[j], yaw[j], s[j]), tint=None if tint is None else tint[j])
        t = np.array(E['trees']); many('tree', ('tree0', 'tree1'), t[:, :3], r.uniform(0, 6.28, len(t)), t[:, 3]*r.uniform(.9, 1.1, len(t)))
        t = np.array(E['shrubs']); far = K.path_distance(t[:, :3])[0]; t = t[(far < 330)]; many('shrub', ('shrub0', 'shrub1'), t[:, :3], t[:, 3], r.uniform(.75, 1.15, len(t)))
        t = np.array([p[:3]+[p[3]] for p in E['people']]); n = len(t); t[:, 2] += np.where(t[:, 2] > 60-26+200, 0, 0); far = K.path_distance(t[:, :3])[0]; t = t[far < 260]; many('man', ('man0', 'man1', 'man2', 'man3'), t[:, :3], t[:, 3], r.uniform(.95, 1.05, len(t)))
        t = np.array(E['pods']); S.scatter(pr['pod'], zrot(t[:, :3], np.radians(t[:, 3])), tint=np.array([[1, 1, 1], [.75, .34, .18], [.45, .60, .62], [.9, .86, .72]])[np.arange(len(t)) % 4])
        self.lf = np.array(E['lifts']); self.tb = np.array(E['turb']); self.hl = S.scatter(pr['cabin'], self.lifts(30.)); self.ht = S.scatter(pr['rotor'], self.turbs(30.))
    def lifts(self, t):
        q = self.lf; ph = (t/q[:, 5]+q[:, 6]*2) % 2; k = np.where(ph < 1, ph, 2-ph); s = L.sm5(.06, .94, k)*.35+.65*np.clip((k-.08)/.84, 0, 1); p = q[:, :3].copy(); p[:, 2] += q[:, 3]*s; return zrot(p, np.radians(q[:, 4]))
    def turbs(self, t):
        q = self.tb; return zrot(q[:, :3], q[:, 5]*2.4*t+q[:, 6], np.stack([q[:, 3], q[:, 3], q[:, 4]], 1))
    def update(self, t):
        d = self.S.dt; self.S.move(self.hl, self.lifts(t), self.lifts(t+d)); self.S.move(self.ht, self.turbs(t), self.turbs(t+d)); b = .25+.75*float((t*.8) % 1 < .35); self.S.mat_update(self.m['blink'], emit=(14*b, 1.8*b, .9*b))
