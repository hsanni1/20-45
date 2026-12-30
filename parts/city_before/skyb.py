"""low rain cloud at night, lit from below by the city"""
import numpy as np
from lume import fbm
def sky(h=512):
    v = (np.arange(h)+.5)/h*np.pi; u = ((np.arange(2*h)+.5)/(2*h)-.5)*2*np.pi; U, V = np.meshgrid(u, v); d = np.stack([np.sin(V)*np.cos(U), np.sin(V)*np.sin(U), np.cos(V)], -1); z = np.maximum(d[..., 2], 0); q = d[..., :2]/(z+.13)[..., None]
    n = fbm(np.dstack([q*.9, 0*z]), 5, seed=3); m = fbm(np.dstack([q*2.6+3*n[..., None]*.35, 0*z]), 5, seed=8); c = np.clip(.5+.75*n+.38*m, 0, 1.25)[..., None]
    g = np.exp(-z/.085)[..., None]; az = np.degrees(np.arctan2(d[..., 0], d[..., 1])); hot = (np.exp(-((az-12)/26)**2)+.55*np.exp(-((az+44)/20)**2))[..., None]
    lit = np.array([.060, .034, .0185])*(.30+.75*g)*(.55+.8*hot); cool = np.array([.0085, .0105, .0155]); x = cool*(1.15-.35*c)+lit*(.30+1.0*c); below = d[..., 2] < 0; x[below] = (.018, .012, .009); return x.astype(np.float32)
