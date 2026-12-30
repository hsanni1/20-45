"""the whirl in the cup: shared by the cream bake and the moving surface"""
import numpy as np
RS = .0355; T_WIND = 14.6; DRIFT = .8; N_DRIFT = 20; N_WIND = 121; RC = .0100
def spin(a):
    """rad/s of the middle, a seconds after T_WIND"""
    a = np.maximum(a, 0.); return np.minimum(1.0*a+3.4*a*a, 21.)
def sink(a): return .75*np.clip((a-.5)/1.2, 0, 1)**1.5          # 1/s, drawn in towards the middle
def omega(r, a): return spin(a)/(1+(r/RC)**2)*np.clip((RS*1.02-r)/(.12*RS), 0, 1)**.5
def phi0(t): return .21*t                                    # everything turns lazily as one piece from the start
def follow_back(t, n=700, dt=1/240):
    """for the radii rad now: the radius they had at T_WIND, and the angle turned since then"""
    rad = np.linspace(0, RS*1.25, n); r = rad.copy(); ph = np.zeros(n); T = t-T_WIND; k = int(round(T/dt))
    for i in range(k): a = T-(i+.5)*dt; ph += omega(r, a)*dt; r = r*(1+sink(a)*dt*np.clip(1-r/RS, 0, 1))
    return rad, r, ph
