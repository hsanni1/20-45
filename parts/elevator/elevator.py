"""The space elevator (base station, transfer ring at 514 m, tether, climbers), the ship that climbs from the pad with its white column, two freighters and a liner.
ship_state(t) -> (position of the engines (3,), speed m/s, 4x4). liftoff T_LIFT: it is 5.5 s before L.LAUNCH['t0'], the time sound needs for the 2 km to us; at 34.6 s it is 340 m up, at 36.8 s 600 m, with a real 1.6 g."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np, lume
from lume import TRS, axis_rot
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); G = L.GROUND
E0 = np.array([*L.ELEVATOR['pos'], G]); RING_H = 540.
T_LIFT = L.LAUNCH['t0']-5.4; ACC = 15.4; PAD = np.array([*L.LAUNCH['pos'], G+16.])
# ---------------------------------------------------------------- the ship
def climb(t): return .5*ACC*np.maximum(np.asarray(t, float)-T_LIFT, 0)**2
def lean(h): return -2.6e-5*np.asarray(h, float)**2      # gravity turn, away from the elevator (metres in x)
def ship_state(t):
    h = float(climb(t)); a = math.degrees(math.atan(-5.2e-5*h)); M = TRS(PAD+[float(lean(h)), 0, h]) @ axis_rot((0, 1, 0), a) @ axis_rot((0, 0, 1), 18.); return M[:3, 3], ACC*max(t-T_LIFT, 0.), M
# ---------------------------------------------------------------- smoke: every puff has its birth time, everything after is a function of its age
_r = np.random.default_rng(21); NC = 270; NF = 130
_hc = np.linspace(0, 1500, NC)+_r.uniform(-3, 3, NC); _tc = T_LIFT+np.sqrt(np.maximum(_hc, 0)*2/ACC)
_tf = T_LIFT-1.1+4.9*_r.random(NF)**1.25; _af = _r.uniform(0, 2*np.pi, NF); _af = np.where(_r.random(NF) < .62, np.where(_r.random(NF) < .5, 0., np.pi)+_r.normal(0, .42, NF), _af); _vf = _r.uniform(.25, 1., NF)**.7
N = NC+NF; _id = _r.integers(0, 6, N); _dir = _r.normal(size=(N, 3)); _ax = _r.normal(size=(N, 3)); _ax /= np.linalg.norm(_ax, axis=1, keepdims=True); _an = _r.uniform(0, 360, N); _sp = _r.normal(0, 7, N); _sz = _r.uniform(.72, 1.32, N); _sq = _r.uniform(.82, 1.2, (N, 3))
def rots(ax, deg):
    a = np.radians(deg); K = np.zeros((len(a), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -ax[:, 2], ax[:, 1], ax[:, 2], -ax[:, 0], -ax[:, 1], ax[:, 0]; return np.eye(3)+np.sin(a)[:, None, None]*K+(1-np.cos(a))[:, None, None]*(K @ K)
def wind(z): return np.stack([-(1.6+.0052*z), .8+.0016*z, 0*z], 1)
def puffs(t):
    """(N,4,4)"""
    P = np.zeros((N, 3)); a = np.zeros(N)
    # column: thrown down behind the ship, stops, swells, drifts
    ac = t-_tc; h = _hc; a[:NC] = ac; q = np.maximum(ac, 0); s = 5.2+17*(1-np.exp(-q/2.6))+1.15*q**.9; s *= _sz[:NC]; P[:NC] = PAD+np.stack([lean(h), 0*h, h], 1); P[:NC, 2] -= 118+34*(1-np.exp(-q/.8)); wob = (1-np.exp(-q/3.))*(7+.75*q); P[:NC] += _dir[:NC]*wob[:, None]*[1, 1, .55]+wind(np.maximum(P[:NC, 2], 0))*q[:, None]
    big = np.sin(h[:, None]/np.array([210., 140.])+[1., 2.6])*(1-np.exp(-q/9))[:, None]*16; P[:NC, :2] += big; s = np.where((P[:NC, 2] < G+6) & (h < 118), s*.55, s); P[:NC, 2] = np.maximum(P[:NC, 2], G+s*.35)
    s = np.where(ac > 0, s*np.clip(.55+q*1.6, 0, 1), 0.); s *= np.clip(1.25-.010*np.maximum(q-6, 0)*(1+_dir[:NC, 0]*.6), .35, 1)
    # foot: out of the flame trench both ways, and all round
    af = t-_tf; q = np.maximum(af, 0); d = 8+_vf*128*(1-np.exp(-q/2.4))+1.1*q; g = (11+29*(1-np.exp(-q/2.6))+.55*q)*_sz[NC:]*(1.12-.38*_vf); up = .30*g+(1-_vf)*(26+1.6*q)*(1-np.exp(-q/3.5))+np.abs(_dir[NC:, 2])*4*np.minimum(q, 3)
    P[NC:] = np.stack([PAD[0]+np.cos(_af)*d, PAD[1]+np.sin(_af)*d*.86, G+up], 1)+wind(up)*q[:, None]*.8; g = np.where(af > 0, g*np.clip(.3+q, 0, 1), 0.); s = np.r_[s, g]
    R = rots(_ax, _an+_sp*np.minimum(np.maximum(np.r_[ac, af], 0), 60)); M = np.zeros((N, 4, 4)); M[:, :3, :3] = R*(np.maximum(s, 1e-3)[:, None]*_sq)[:, None, :]; M[:, :3, 3] = np.where(s[:, None] > 0, P, [PAD[0], PAD[1], G-60.]); M[:, 3, 3] = 1; return M
# ---------------------------------------------------------------- climbers: up on the right track, down on the left one
CL_V, CL_GAP, CL_N = 84., 430., 8; CL_L = CL_GAP*CL_N
def climbers(t):
    M = []
    for s, ph in ((1, 36.), (-1, 262.)):
        for i in range(CL_N): z = 130+(i*CL_GAP+ph+s*CL_V*(t-34.6)) % CL_L; k = 1. if z < 130+CL_L-90 else 1e-3; M.append(TRS(E0+[s*12., 0, z], (0, 0, 0 if s > 0 else 180), k))
    return np.array(M)
# ---------------------------------------------------------------- the big carriers: place at t = 36, velocity (m/s), heading from it
FLEET = [('freighterA', (640., 1330., 292.), (-9., 2.), 1.), ('liner', (-385., 1760., 352.), (-7., -9.), 1.), ('freighterB', (540., 2700., 372.), (-20., -1.), 1.15)]
def carrier(i, t):
    n, p, v, s = FLEET[i]; k = t-36.; yaw = math.degrees(math.atan2(-v[0], v[1])); return TRS((p[0]+v[0]*k, p[1]+v[1]*k, p[2]+1.2*math.sin(.21*t+i*2)), (.5*math.sin(.17*t+i), .6*math.sin(.13*t+i*3), yaw), s)
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; m = lambda n, **k: S.mat('elev_'+n, **k); em = dict(base=(0, 0, 0), spec=0., cam_emit=True)
        M = dict(skin=m('skin', base=(.80, .79, .77), base_tex=HERE+'/tex/panel.png', proj='box', tile=40., rough=.42, noise=.10, noise_scale=.03, rough_var=.2, coat=.25, coat_rough=.25), hull=m('hull', base=(.84, .83, .81), base_tex=HERE+'/tex/skin.png', proj='box', tile=26., rough=.36, noise=.08, noise_scale=.05, rough_var=.2, coat=.3, coat_rough=.2),
                 graph=m('graph', base=(.055, .06, .068), rough=.5, metal=.4, noise=.2, noise_scale=.2), glass=m('glass', base=(1, 1, 1), vcol=True, rough=.07, spec=1., coat=1., coat_rough=.03), stone=m('stone', base=(.50, .49, .46), rough=.8, noise=.25, noise_scale=.06), road=m('road', base=(.16, .165, .175), rough=.8, noise=.2, noise_scale=.05), paint=m('paint', base=(.85, .84, .80), rough=.6),
                 grass=m('grass', base=(.075, .125, .035), rough=.95, noise=.5, noise_scale=.12), leaf=m('leaf', base=(1, 1, 1), vcol=True, rough=.9, trans=.3, noise=.3, noise_scale=.6), pool=m('pool', base=(.02, .07, .08), rough=.05, spec=.6), box=m('box', base=(1, 1, 1), vcol=True, rough=.55, noise=.22, noise_scale=.25), yellow=m('yellow', base=(.80, .47, .06), rough=.45, noise=.15, noise_scale=.2), orange=m('orange', base=(.82, .20, .035), rough=.42, noise=.1, noise_scale=.1),
                 teal=m('teal', base=(.03, .26, .27), rough=.4, noise=.1, noise_scale=.1), ink=m('ink', base=(.05, .055, .065), rough=.5), cable=m('cable', base=(.62, .64, .66), rough=.45, metal=.3), ribbon=m('ribbon', base=(1, 1, 1), vcol=True, rough=.36, metal=.35), far=m('far', base=(.40, .47, .56), emit=(.55, .85, 1.3), rough=.7),
                 glow=m('glow', emit=(12., 10., 7.4), **em), lamp=m('lamp', emit=(34., 31., 26.), **em), jet=m('jet', emit=(9., 13., 17.), **em), red=m('red', base=(.5, .02, .01), emit=(26., 2.2, 1.2), cam_emit=True), green=m('green', base=(.02, .4, .1), emit=(1.5, 20., 6.), cam_emit=True), flame=m('flame', base=(0, 0, 0), spec=0., emit=(85., 85., 85.), vcol=True, vcol_emit=True, cam_emit=True),
                 smoke=m('smoke', base=(.95, .945, .935), rough=1., spec=0., trans=.25, emit=(.46, .45, .46)))
        A = S.load(HERE+'/elevator.npz', M, 2); B = S.load(HERE+'/ships.npz', M, 2); I = TRS(E0)
        for n in ('base', 'cables', 'tether'): S.place(A[n], I)
        S.place(A['ring'], TRS(E0+[0, 0, RING_H], (0, 0, 9))); S.place(A['station'], TRS(E0+[0, 0, 7000.], (0, 0, 20))); self.cl = S.scatter(A['climber'], climbers(24.))
        P0 = np.array([*L.LAUNCH['pos'], G]); S.place(B['pad'], TRS(P0)); self.ship = S.place(B['rocket'], ship_state(24.)[2]); self.flame = S.place(B['flame'], TRS((0, 0, G-400)))
        self.fl = [S.place(B[n], carrier(i, 24.)) for i, (n, *_) in enumerate(FLEET)]; q = puffs(24.); self.ix = [np.where(_id == k)[0] for k in range(6)]; self.pf = [S.scatter(B['puff%d' % k], q[ix]) for k, ix in enumerate(self.ix)]; self.update(24.)
    def update(self, t):
        S = self.S; u = t+S.dt; a, b = climbers(t), climbers(u); j = np.abs(a[:, 2, 3]-b[:, 2, 3]) > 100; b[j] = a[j]; S.move(self.cl, a, b)
        for i, h in enumerate(self.fl): S.move(h, carrier(i, t), carrier(i, u))
        A, B = ship_state(t)[2], ship_state(u)[2]; S.move(self.ship, A, B); on = t > T_LIFT-1.2 and A[2, 3] < 9000; S.show(self.flame, on)
        if on: f = (.93+.07*math.sin(t*61)+.05*math.sin(t*97+1))*min(1., (t-T_LIFT+1.2)/1.0); k = TRS(s=(1, 1, max(f, .05))) @ axis_rot((0, 0, 1), (t*2333) % 360); S.move(self.flame, A @ TRS((0, 0, -2.5)) @ k, B @ TRS((0, 0, -2.5)) @ k)
        a, b = puffs(t), puffs(u); j = a[:, 2, 3] < G-50; b[j] = a[j]
        for h, ix in zip(self.pf, self.ix): S.move(h, a[ix], b[ix])
