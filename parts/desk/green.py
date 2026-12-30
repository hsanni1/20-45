"""Runtime of everything that grows. pure functions of t"""
import os, math, numpy as np, lume
from lume import *
from film import layout as L, camera as K
from scipy.interpolate import PchipInterpolator, CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); TX = HERE+'/tex/'
def rd(f):
    z = np.load(f); o = {}
    for k in z.files: m, i = k.split('|'); o.setdefault(m, {})[int(i)] = z[k]
    return o
PIV = np.array([L.PLANT['pos'][0], L.PLANT['pos'][1], .098])
def lean(t):
    """how far the hole pulls the plant over: angle in degrees at the tips, and the direction"""
    c, _ = L.hole(max(t, L.T_OPEN)); d = np.array([c[0]-PIV[0], c[1]-PIV[1], 0]); d /= np.linalg.norm(d); a = max(0., t-16.9); e = float(L.sm(17., 18.6, t)); ang = 46*float(L.sm(17.2, 20.4, t))+e*(3.4*math.sin(41*a)+2.6*math.sin(26.3*a+1)+2.*math.sin(67*a+2)); return ang, d
def bend(P, N, t, w):
    a, d = lean(t)
    if abs(a) < 1e-4: return P, N
    ax = np.cross([0, 0, 1.], d).astype(np.float32); th = np.radians(a*w).astype(np.float32); c, s = np.cos(th)[:, None], np.sin(th)[:, None]; Q = P-PIV.astype(np.float32); rot = lambda v: v*c+np.cross(ax, v)*s+ax*(v@ax)[:, None]*(1-c); return rot(Q)+PIV.astype(np.float32), rot(N)
def weight(z): return np.clip((z-.105)/.24, 0, 1.25)**1.15
# the dry leaf: where it is on the picture of 14 s (x, y in -1..1) and how far away; it drops, swings left, then sails to the right over the clock and stops dead
_c = K.cam(14.); _e = np.array(_c['eye']); _z = np.array(_c['target'])-_e; _z /= np.linalg.norm(_z); _x = np.cross(_z, (0, 0, 1)); _x /= np.linalg.norm(_x); _y = np.cross(_x, _z); _t = math.tan(math.radians(_c['fov']/2))
def at(x, y, w): return _e+w*(_z+_x*x*_t+_y*y*_t*9/16)
KEY = [(12.60, at(-.60, 1.60, 1.02)), (12.85, at(-.64, 1.36, .99)), (13.10, at(-.76, 1.02, .955)), (13.35, at(-.865, .70, .93)), (13.55, at(-.80, .545, .91)), (13.78, at(-.62, .515, .89)), (14.00, at(-.405, .555, .875)), (14.2, at(-.24, .63, .87))]
_p = CubicSpline([k[0] for k in KEY], np.array([k[1] for k in KEY]), bc_type=((1, (0, 0, 0)), (2, (0, 0, 0))))
def leaf_pose(t):
    t = max(12.60, min(t, L.T_FLIP)); a = t-12.6; k = float(L.sm(0, .35, a)); M = TRS((0, 0, 0), (0, 0, 35)) @ TRS((0, 0, 0), (-28+k*(95*a+22*math.sin(6.2*a)), 18+k*(46*math.sin(4.3*a+.4)), k*(170*a)-20), order='zxy'); M[:3, 3] = _p(t); return M
class Green:
    def __init__(self, S, scene, q):
        self.S = S; self.W = W = scene == 'world'; g = S.mat; lf = dict(base=TX+'leaf_col.png', bump_tex=TX+'leaf_hgt.png', vcol=True, spec=.5)
        m = dict(leaf=g('desk_leaf', **lf, rough=.36 if W else .55, trans=.46 if W else .30, bump=.0006 if W else .0009), dry=g('desk_dry', **lf, rough=.62, trans=.30, bump=.0011), stem=g('desk_stem', base=(1, 1, 1), vcol=True, rough=.5, trans=.18 if W else 0., noise=.12, noise_scale=300), petal=g('desk_petal', base=(1, 1, 1), vcol=True, rough=.5, trans=.52, sheen=.25, nbump=.04, nbump_scale=700),
                 pot=g('desk_pot', base=(1, 1, 1), vcol=True, rough=.82, noise=.16, noise_scale=130, nbump=.05, nbump_scale=420), soil=g('desk_soil', base=(1, 1, 1), vcol=True, rough=.95 if not W else .75, nbump=.3, nbump_scale=600), glass=g('desk_jar', base=(.985, .995, .99), glass=1, ior=1.36, rough=0.), leaf_v=g('desk_leaf_v', base=(1, 1, 1), vcol=True, rough=.38, trans=.5, nbump=.05, nbump_scale=260))
        m['still_dry'] = m['dry']; m['still_stem'] = m['stem']; self.dyn = []; self.at_rest = True
        for k, d in rd(HERE+('/green_clean.npz' if W else '/green_%s.npz' % scene)).items():
            P, I, U, C_, w, ph, fl = [d[i] for i in range(7)]; N = lume.smooth_normals(P, I).astype(np.float32); mv = k in (('stem', 'leaf', 'petal', 'leaf_v') if W else ('stem', 'leaf', 'dry')); p = dict(P=P, I=I, N=N, UV=U, C=C_, mat=m[k])
            if mv: p['P1'] = P.copy()
            c = P[I].mean(1); jar = np.zeros(len(I), bool)
            for sel, mask in ((~jar, 7), (jar, 3)):      # lead: the bouquet casts no shadow, so that the drawing in front of it stays clear
                if not sel.any(): continue
                q_ = {**p, 'I': I[sel], 'mask': mask if k != 'glass' else 3}; S.place(S.proto(q_, 0 if mv else 2))
                if mv: self.dyn.append((S.last_parts[0], P, N, w, ph, fl, weight(P[:, 2]).astype(np.float32), (P[:, 0]-w*0).astype(np.float32)))
        if W:
            self.bulk = None      # after: only the healthy geranium, made by parts/studio/build_green.py
        else:
            f = rd(HERE+'/fall.npz'); self.lf = S.proto([dict(P=d[0], I=d[1], N='smooth', UV=d[2], C=d[3], mat=m[k]) for k, d in f.items()], 2); self.fall = S.place(self.lf, leaf_pose(0)); r = np.random.default_rng(5); D = [d for d in self.dyn if d[0] is not None][1:]; V = np.concatenate([d[1] for d in D]); V = V[V[:, 2] > .24]; self.torn = []
            for i in range(9): p = V[r.integers(len(V))].astype(float); M = TRS(p, r.uniform(0, 360, 3), r.uniform(.6, .95)); self.torn.append((S.place(self.lf, M), M, 17.35+.23*i+r.uniform(0, .15), 50+i))
    def green(self, t, d):
        P, N, w, ph, fl, wt = d[1:7]
        if not self.W: return bend(P, N, t, wt)
        g = .55+.45*math.sin(.9*t)*math.sin(.37*t+1); a = np.sin(1.7*t+ph*.8+P[:, 0]*3)*.6+.4*np.sin(3.1*t+ph*1.7); b = np.sin(1.3*t+ph*1.3)*.7+.3*np.sin(4.3*t+ph); f = np.sin(6.5*t+ph*2.3)*fl; D = np.empty_like(P); D[:, 0] = w*(a*.8+.35)*g; D[:, 1] = w*b*.45*g; D[:, 2] = f-w*np.abs(a)*.12; return P+D, N
    def torn_pose(self, M, t, t0, sd):
        def rest(u):
            a, d = lean(u); w = float(weight(M[2, 3])); return axis_rot(np.cross([0, 0, 1.], d), a*w, PIV) @ M
        return rest(t) if t <= t0 else L.swirl(rest(t0), t, sd, 1., t0)
    def update(self, t):
        S = self.S; dt = S.dt
        if self.W or t+dt > 16.9 or not self.at_rest:
            for d in self.dyn: A, N = self.green(t, d); B, _ = self.green(t+dt, d); S.deform(d[0], A, B, N)
            self.at_rest = not self.W and t+dt <= 16.9
        if not self.W:
            M0 = leaf_pose(L.T_FLIP); po = lambda u: leaf_pose(u) if u < 16.3 else L.swirl(M0, u, 321, 1., 16.35); S.move(self.fall, po(t), po(t+dt))
            for h, M, t0, sd in self.torn: S.move(h, self.torn_pose(M, t, t0, sd), self.torn_pose(M, t+dt, t0, sd))
