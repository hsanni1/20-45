"""The stacked smart highways: structure of all L.ROADS, two interchange ramps, the green strip along HWY.
build: python3 build_tex.py; python3 build_roads.py
API: rgeo.RAMP_A, rgeo.RAMP_B (layout.Lane, one lane, traffic along +s, offset 0): free curves for more cars. place.npz: matrices of trees, lamps, gantries."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np, lume
from lume import *
HERE = os.path.dirname(os.path.abspath(__file__)); T = HERE+'/tex/'
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; m = lambda n, **k: S.mat('roads_'+n, **k); g = {}
        for n, r in (('hwy', .92), ('r15', 1.), ('r12', 1.), ('r8', 1.), ('ramp', 1.)): g[n] = m(n, base=T+n+'.png', rough_tex=T+n+'_r.png', rough=r, bump_tex=T+n+'_h.png', bump=.004, spec=.5, noise=.10, noise_scale=.05)
        g['conc'] = m('conc', base=T+'conc.png', rough_tex=T+'conc_r.png', rough=1., bump_tex=T+'conc_h.png', bump=.006, uv=(1/8, 1/8), vcol=True, noise=.10, noise_scale=.12, spec=.35)
        g['concb'] = m('concb', base=T+'conc.png', rough_tex=T+'conc_r.png', rough=1., bump_tex=T+'conc_h.png', bump=.006, proj='box', tile=8., vcol=True, noise=.12, noise_scale=.15, spec=.35)
        g['comp'] = m('comp', base=T+'panel.png', bump_tex=T+'panel_h.png', bump=.004, rough=.42, uv=(1/4, 1/4), vcol=True, noise=.06, noise_scale=.3, rough_var=.2, coat=.25, coat_rough=.2)
        g['comp2'] = m('comp2', base='#d9d9d5', rough=.40, vcol=True, noise=.06, noise_scale=.8, rough_var=.2, coat=.25, coat_rough=.2)
        g['steel'] = m('steel', base='#8f9599', metal=.8, rough=.45, noise=.2, noise_scale=3, rough_var=.25); g['alu'] = m('alu', base='#b9bdbf', metal=1., rough=.33, noise=.1, noise_scale=3, rough_var=.2); g['dark'] = m('dark', base='#1d2022', rough=.40, noise=.12, noise_scale=3, rough_var=.2); g['black'] = m('black', base='#0b0c0d', rough=.6)
        g['orange'] = m('orange', base='#cf5a1e', rough=.5, noise=.1); g['teal'] = m('teal', base='#0f5a58', rough=.4, emit=(.25, 2.2, 2.0)); g['teal2'] = m('teal2', base='#1d5f60', rough=.45, noise=.12); g['wood'] = m('wood', base='#8b5e38', rough=.6, noise=.25, noise_scale=9)
        g['line'] = m('line', base='#f3efe6', rough=.4, emit=(3.2, 3.0, 2.6)); g['lamp'] = m('lamp', base='#fff6e6', rough=.4, emit=(34., 29., 22.)); g['sig'] = m('sig', base='#e8fffb', rough=.4, emit=(1.2, 8., 6.6)); g['text'] = m('text', base='#08090a', rough=.35, emit=(5.5, 5.5, 5.5), emit_tex=T+'signs.png')
        g['pane'] = m('pane', glass=1, thin=1, base='#dcebe8', rough=0.); g['soil'] = m('soil', base='#55662f', rough=.95, noise=.4, noise_scale=3); g['hedge'] = m('hedge', base='#46602c', rough=.9, noise=.5, noise_scale=1.6, nbump=.5, nbump_scale=5)
        g['grass'] = m('grass', base=(1, 1, 1), vcol=True, rough=.6, trans=.4, hue_var=.03, val_var=.15, spec=.3); g['leaf'] = m('leaf', base=(1, 1, 1), vcol=True, rough=.55, trans=.45, hue_var=.05, val_var=.22, spec=.35); g['bark'] = m('bark', base='#6a5a48', rough=.9, noise=.3, noise_scale=6)
        g['park'] = m('park', base=T+'park.png', bump_tex=T+'park_h.png', bump=.05, rough=.95, noise=.22, noise_scale=.03, spec=.2); g['gravel'] = m('gravel', base='#7d766a', rough=.95, noise=.35, noise_scale=.6)
        # light in the lanes: each lane has its own speed, the pulses run along with the traffic
        A = lume.load_asset(HERE+'/roads.npz'); self.str = []
        for n in A:
            if n.startswith('s_'): v = float(n.split('|')[2]); g[n] = m(n, base='#4d7d7a', rough=.35, emit=(4.6, 4.9, 4.9), emit_tex=T+('pulse.png' if v > 0 else 'pulse_b.png')); self.str.append((g[n], v))
        pr = lambda n, q=2: S.proto([{**p, 'mat': g[n if n.startswith('s_') else p['mat']]} for p in A[n]], q)
        # all that stands still and is not repeated goes into ONE proto: overlapping whole-city boxes would slow every ray
        S.place(S.proto([{**p, 'mat': g[n if n.startswith('s_') else p['mat']]} for n in A if not n.startswith('m_') for p in A[n]], 2)); self.h = {}
        with np.load(HERE+'/place.npz') as z:
            r = np.random.default_rng(5)
            for n in z.files:
                k = z[n]
                if len(k): self.h[n] = S.scatter(pr('m_'+n), k, None, np.c_[np.ones((len(k), 3)), r.random(len(k))])
    def update(self, t):
        for i, v in self.str: self.S.mat_update(i, uv_off=(0., (v*(t+self.S.dt/2)/48.) % 1.))
