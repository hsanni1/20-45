"""the lane with our own banking: gentle lean everywhere, nearly level where we look up at it from the highway (s 690..900). LINE.frame / .mats / .at like layout.Lane; bank=True or a number uses it"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, copy, numpy as np; sys.path.insert(0, ROOT)
from film import layout as L
class Line(L.Lane):
    def __init__(self, a): self.__dict__.update(a.__dict__)
    def frame(self, s, bank=0.):
        p, f, r, u = L.Lane.frame(self, s, 0.)
        if bank: s = np.asarray(s, float); k = .35*(1-.9*L.sm(650, 700, s)*(1-L.sm(880, 940, s))); a = np.clip(k*np.arctan(self._i(self.curv, s)*45**2/9.8), -.35, .35)[..., None]; r, u = r*np.cos(a)+u*np.sin(a), u*np.cos(a)-r*np.sin(a)
        return p, f, r, u
LINE = Line(L.MAGLEV)
