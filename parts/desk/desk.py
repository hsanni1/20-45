"""The desk, the lamp, the house plant, the jar. room and world."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume')
import numpy as np, lume
from lume import *
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); TX = HERE+'/tex/'
LAMP_L = np.array([1., .66, .36])*900.; LAMP_R = .030
class Part:
    SCENES = ('room', 'world')
    def __init__(self, S, scene):
        self.S = S; self.W = W = scene == 'world'; k = scene; self.up = []
        top = S.mat('desk_top', base=TX+'desk_col_%s.png' % k, rough=1., rough_tex=TX+'desk_rgh_%s.png' % k, normal_tex=TX+'desk_nrm_%s.png' % k, bump=.5, spec=.5)
        M = dict(top=top, body=S.mat('desk_body', base=(.085, .045, .024), rough=.45, noise=.5, noise_scale=14, rough_var=.15), knob=S.mat('desk_knob', base=(.45, .31, .13), metal=1, rough=.38, rough_var=.2, noise=.4, noise_scale=90), dirt=S.mat('desk_dirt', base=(.02, .014, .010), rough=.95))
        for i in S.load(HERE+'/desk.npz', {**M, '*': M['body']}, 2).values(): S.place(i)
        q = np.load(HERE+'/lamp_info.npz'); self.q = q; en = dict(base=(.17, .235, .185), rough=.26, coat=.4, coat_rough=.12, noise=.22, noise_scale=40, rough_var=.12)
        m = dict(enamel=S.mat('desk_enamel', **en), enamel_base=S.mat('desk_enamel_b', **en), inner=S.mat('desk_inner', base=(.50, .42, .29), rough=.4, noise=.15), black=S.mat('desk_black', base=(.01, .01, .01), rough=.7), steel=S.mat('desk_steel', base=(.42, .40, .37), metal=1, rough=.34, rough_var=.25, noise=.35, noise_scale=120), rubber=S.mat('desk_rubber', base=(.018, .016, .015), rough=.55), cable=S.mat('desk_cable', base=(.060, .036, .022), rough=.8, nbump=.25, nbump_scale=900, sheen=.2))
        for p in lume.load_asset(HERE+'/lamp.npz')['lamp'] if not W else ():      # after: daylight, the lamp is gone
            mask = CAM | SHADOW if p['mat'] == 'inner' and not W else 7          # bounce rays must not hunt for the small glowing inside: that is noise. the lens sees it
            S.place(S.proto([{**p, 'mat': m[p['mat']], 'mask': mask}], 2))
        if not W: S.sphere_light(tuple(q['bulb']), LAMP_R, LAMP_L)
        try:
            from importlib.util import spec_from_file_location, module_from_spec
            f = HERE+'/green.py'
            if os.path.exists(f): sp = spec_from_file_location('desk_green', f); g = module_from_spec(sp); sp.loader.exec_module(g); self.up.append(g.Green(S, scene, q))
        except Exception: import traceback; traceback.print_exc()
    def update(self, t):
        for g in self.up: g.update(t)
