"""The black hole over time: one place for its size, tilt, heat and spin, used by the disc, the lights, the rope and the coffee surface."""
import math, numpy as np
from film import layout as L
sm, sm5 = L.sm, L.sm5
RCUP = .0345                                # the disc has to stay inside this as long as it is in the mug
OMEGA = 7.0                                 # rad/s at the inner edge of the burning disc
def axis(t):
    """the disc lies level in the cup, then tips towards us and a little to one side"""
    k = float(sm5(17.35, 19.2, t)); w = max(t-17.6, 0.); a = np.array([.150*k+.012*math.sin(1.7*w)*k, -.075*k+.010*math.sin(1.3*w+1)*k, 1.]); return a/np.linalg.norm(a)
def frame(t):
    n = axis(t); x = np.cross([0, 1., 0], n); x /= np.linalg.norm(x); return x, np.cross(n, x), n
def radii(t):
    c, rs = L.hole(t); rin = rs*(2.25+.45*float(sm(17.5, 19.0, t))-.62*float(sm(20.3, 21.1, t))); free = float(sm(17.45, 18.5, t)); full = min(rs*(9.6-1.2*float(sm(19., 20.2, t))), .47); rout = min(max(6.*rs, .006+.030*float(sm(15.9, 16.9, t))), RCUP); return rs, rin, max(rout+(full-rout)*free, rin*1.25)
def heat(t): return float(sm(16.9, 18.7, t))
def phase(t):
    """angle the inner edge has turned"""
    return OMEGA*(t-15.)
def fade(t): return 1-float(sm(21.12, 21.36, t))
def hole(t):
    if t <= L.T_OPEN+.02: return None
    c, rs = L.hole(t); rs = max(rs, 2e-5); _, rin, rout = radii(t); x, y, n = frame(t); h = heat(t)
    return dict(centre=c, rs=rs, axis=n, xaxis=x, rin=rin, rout=rout, reach=float(np.clip(24*rs, .10, 1.0)), gain=(2.5+11.*float(sm(17.1, 19.3, t)))*(1-.45*float(sm(20.4, 21.0, t)))*fade(t)+1e-4, phase=phase(t), opac=float(sm(16.55, 17.15, t))*fade(t), hot=(1.0, .72, .34), warm=(1.0, .325, .004), cool=(.80, .125, .0), swirl=2.6, doppler=1.0, grain=1., seed=1-h)
