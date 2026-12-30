"""The flip clock. 20:44 -> 20:45 at T_FLIP, LI|FE at T_LIFE. Shapes: build_mesh.py, pictures: build_tex.py, label: build_label.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume')
import numpy as np, math, lume, importlib.util
from lume import *
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); TX = HERE+'/tex/'
_s = importlib.util.spec_from_file_location('clock_geo', HERE+'/geo.py'); G = importlib.util.module_from_spec(_s); _s.loader.exec_module(G)
# ---- how a flap falls: an upside-down pendulum let go with a small push, then one tiny bounce. share of the fall time -> degrees
def _fall():
    th, w, T = math.radians(2.), 1.2, [0.]; dt = 2e-4; A = [math.degrees(th)]
    while th < math.pi: w += (1.5*9.81/.032*math.sin(th)-1.3*w)*dt; th += w*dt; T.append(T[-1]+dt); A.append(math.degrees(th))
    T = np.array(T)/T[-1]; A = np.array(A); A[0] = 0; return T, np.minimum(A, 180.)
_FT, _FA = _fall()
def theta(a, d):
    """degrees and lag of the free end, a seconds after release, d = fall time"""
    if a <= 0: return 0., 0.
    if a < d: th = float(np.interp(a/d, _FT, _FA)); return th, 40.*math.sin(math.radians(min(th, 170.)))**1.2*min(1., th/60.)+12*float(L.sm(100, 165, th))
    b = a-d; bt = .085
    if b < bt: q = b/bt; return 180.-9.*4*q*(1-q), 12.*(1-q)**3-5*math.sin(math.pi*min(q*2, 1))
    b -= bt; return 180.-2.2*math.sin(math.pi*min(b/.045, 1)), 0.
FLIPS = dict(room=dict(h=(['h20'], []), m=(['m44', 'm45'], [(L.T_FLIP, .22)])),
    world=dict(h=(['wh20', 'w_daisy', 'w_bird', 'w_heart', 'w_leaf', 'w_sun', 'wLI'], [(L.T_LIFE+.03+.092*k, .135) for k in range(5)]+[(L.T_LIFE+.50, .17)]), m=(['wm45', 'w_tulip', 'w_whale', 'w_sun', 'w_daisy', 'w_heart', 'wFE'], [(L.T_LIFE+.098*k, .14) for k in range(5)]+[(L.T_LIFE+.52, .19)])))
def rattle(t):
    """the clock is pulled towards the hole, shakes, slides a little, stays. 4x4 on top of its place"""
    c = np.array(L.CLOCK['pos']); yaw = L.CLOCK['yaw']
    if not 16.3 < t < L.T_BLACK: return TRS(c, (0, 0, yaw))
    k = float(L.sm(16.5, 18.2, t)*.55+L.sm(18.0, 20.8, t)*.45); f = float(L.sm(16.5, 18.6, t))*(.55+.45*math.sin(2.3*t)**2); n = lambda w, s: math.sin(w*t+s)*.6+math.sin(w*1.71*t+2.1*s)*.4
    d = np.array(L.hole(20.)[0])-c; d[2] = 0; d /= np.linalg.norm(d); hop = abs(n(41., 1))*f; p = c+d*.0075*k+np.array([n(57, 2), n(49, 3), 0])*.0005*f; tilt = 1.0*f*n(43., .5); p[2] = .0004*hop+abs(math.sin(math.radians(tilt)))*.075
    return TRS(p, (.35*f*n(52., 4), tilt, yaw-2.2*k+.9*f*n(37., 5)))
class Part:
    SCENES = ('room', 'world')
    def __init__(self, S, scene):
        self.S, self.scene = S, scene; R = scene == 'room'; m = lambda n, **k: S.mat('clock_'+n, **k); pre = '' if R else 'w'; self.H = []
        mats = dict(shell=m('shell', base=TX+pre+'shell.png', rough=1., rough_tex=TX+pre+'shell_r.png', bump_tex=TX+pre+'shell_h.png', bump=.00004, spec=.55, nbump=.010, nbump_scale=420),
            chrome=m('chrome', base=(.62, .60, .57), metal=1., rough=.16, rough_var=.10, noise=.10, noise_scale=160, nbump=.02, nbump_scale=500), tunnel=m('tunnel', base=(.013, .0125, .012), rough=.62, spec=.4, nbump=.10, nbump_scale=1500, noise=.25, noise_scale=90),
            mask=m('mask', base=(.017, .0165, .016), rough=.55, rough_var=.10, spec=.45, nbump=.16, nbump_scale=1700, noise=.35, noise_scale=130), screw=m('screw', base=(.30, .27, .23), metal=1., rough=.36, rough_var=.15, noise=.5, noise_scale=500, nbump=.08, nbump_scale=1300),
            disc=m('disc', base=(.50, .46, .37), rough=.45, noise=.25, noise_scale=200), dark=m('dark', base=(.006, .006, .006), rough=.8), pin=m('pin', base=(.55, .44, .25), metal=1., rough=.28), steel=m('steel', base=(.52, .50, .47), metal=1., rough=.25, rough_var=.1, nbump=.03, nbump_scale=900),
            edge=m('edge', base=(1, 1, 1), vcol=True, rough=.65), runner=m('runner', base=TX+'runner.png', rough=.5), foot=m('foot', base=(.012, .012, .012), rough=.5), rubber=m('rubber', base=(.01, .01, .01), rough=.8), knob=m('knob', base=(.016, .015, .015), rough=.34, rough_var=.08, spec=.5),
            glass=m('glass', base=(.965, .965, .955), glass=1, thin=1, ior=1.49, rough=.16, rough_tex=TX+'glass_r.png'), dust=m('dust', base=(.42, .38, .31), rough=.9, trans=.2), label=m('label', base=(.72, .66, .53), rough=.45))
        mats['*'] = mats['label']; P = S.load(HERE+'/clock.npz', mats, 2); P.update(S.load(HERE+'/label.npz', mats, 2)); skip = () if R else ('dust_glass', 'dust_mask')
        self.H = [S.place(p) for n, p in P.items() if n not in skip+('runner',)]; self.run = S.place(P['runner'])
        # flaps
        rim = m('rim', base=(.085, .078, .066), rough=.6, noise=.5, noise_scale=900); lf = G.leaf(13); fm = {}; self.cols = []
        def face(n):
            if n not in fm: hi = n in ('m44', 'h20', 'm45'); fm[n] = m('f_'+n, base=TX+n+'.png', spec=.42, **(dict(rough=1., rough_tex=TX+n+'_r.png', bump_tex=TX+n+'_h.png', bump=.00011) if hi else dict(rough=.58)))
            return fm[n]
        blank = m('blank', base=(.0155, .015, .0145), rough=.62, nbump=.05, nbump_scale=2500, spec=.4); rng = np.random.default_rng(8 if R else 9)
        for key, cx in (('h', -G.CX), ('m', G.CX)):
            F, fl = FLIPS[scene][key]; leaves = []
            for k in range(-1, len(F)):
                fr = face(F[k]) if k >= 0 else blank; bk = face(F[k+1]) if k+1 < len(F) else blank; ps = []
                for nm, mt in (('front', fr), ('back', bk), ('rim', rim)): p, T, N, UV = lf[nm]; q = (p*.001).astype(np.float32); ps.append(dict(P=q, P1=q.copy(), I=T, N=N.astype(np.float32), UV=UV.astype(np.float32), mat=mt))
                pid = S.proto(ps, quality=0); ids = list(S.last_parts); leaves.append(dict(k=k, ids=ids, h=S.place(pid), jx=rng.normal(0, .10), tw=rng.normal(0, .10), on=True))
            self.cols.append((key, cx, fl, leaves))
        self.lf = lf; self.last = {}
        # the little lamp under the roof
        self.lampc, self.lampu, self.lampv = np.array([0, -.0290, .1064]), np.array([.071, 0, 0]), np.array([0, -.0014, 0]); self.lampL = np.array([1., .74, .44])*46.
        if R:
            c, u, v = self.lampc, self.lampu, self.lampv; self.li = S.quad_light(c, u, v, self.lampL, visible=False); self.lm = S.mat(base=(0, 0, 0), emit=tuple(self.lampL), light=self.li, one_sided=True, spec=0.); self.lh = S.place(S.proto(dict(P=np.array([c-u-v, c+u-v, c+u+v, c-u+v]), I=[[0, 1, 2], [0, 2, 3]], mat=self.lm, mask=3)))
    def pose(self, key, cx, fl, lf, t):
        """theta, phi, slot offsets of one flap at time t. None = hidden"""
        k = lf['k']; n = len(fl); jx, tw = lf['jx'], lf['tw']; sm = lambda a, b: float(L.sm(a, b, t))
        rel = lambda j: fl[j][0] if 0 <= j < n else (-1e9 if j < 0 else 1e9); land = lambda j: fl[j][0]+fl[j][1] if 0 <= j < n else (-1e9 if j < 0 else 1e9)
        if t < rel(k):       # standing, waiting
            i = k-sum(sm(rel(j)+.015, rel(j)+.06) for j in range(max(k-6, 0), k)); i = max(i, 0.)
            if i > 1.5: return None
            th, ph = -.35-.5*i+tw, .5
            if self.scene == 'room':
                if key == 'm' and k == 0 and t > 13.45: a = float(L.sm(13.45, 13.98, t)); th += 1.7*a*a*(.45+.55*math.sin(2*math.pi*17*t))+.9*a; ph += 2.2*a*a     # the catch lets go
                if t > 16.5: a = float(L.sm(16.5, 18.6, t)); th += a*1.4*(math.sin(83*t+cx)+.6*math.sin(131*t))
                if key == 'm' and k == 1 and t < rel(0)+.3: th += 1.2*math.exp(-max(t-rel(0)-.05, 0)*24)*math.sin(90*(t-rel(0)))*(t > rel(0))
            return th, ph, G.YC+.40*i, .62*i, jx
        a = t-rel(k) if 0 <= k < n else 1e9; d = fl[k][1] if 0 <= k < n else 1.; i = sum(sm(land(j)-.05, land(j)+.01) for j in range(max(k+1, 0), n))
        if i > 1.5: return None
        th, ph = theta(a, d); r = float(L.sm(90, 180, th)); return th-(.25-.9*i+tw)*r, ph, G.YC-.22*r+.40*i, -.62*i, jx
    def update(self, t):
        S = self.S; dt = S.dt; M, M1 = rattle(t), rattle(t+dt); mv = lambda h: S.move(h, M, M1)
        for h in self.H: mv(h)
        s = L.frozen(t) if self.scene == 'room' else t; s1 = L.frozen(t+dt) if self.scene == 'room' else t+dt; D = lambda q: TRS((.0797, .0008, .058), (0, 0, 40.*q)); S.move(self.run, M @ D(s), M1 @ D(s1))
        for key, cx, fl, leaves in self.cols:
            for lf in leaves:
                a = self.pose(key, cx, fl, lf, t); b = self.pose(key, cx, fl, lf, t+dt) or a; a = a or b; S.show(lf['h'], a is not None)
                if a is None: continue
                mv(lf['h'])
                if self.last.get(id(lf)) == (a, b): continue
                self.last[id(lf)] = (a, b)
                for nm, pid in zip(('front', 'back', 'rim'), lf['ids']):
                    p, T, N, UV = self.lf[nm]; Q, Nn = G.bend(p, N, a[0], a[1], a[2], G.ZC+a[3]); Q1, _ = G.bend(p, N, b[0], b[1], b[2], G.ZC+b[3]); Q[:, 0] += cx+a[4]; Q1[:, 0] += cx+b[4]; S.deform(pid, (Q*.001).astype(np.float32), (Q1*.001).astype(np.float32), Nn.astype(np.float32))
        if self.scene == 'room':
            f = 1.
            if t > 16.8: k = float(L.sm(16.8, 18.5, t)); f = 1-k*(.25+.35*max(0., math.sin(31*t)*math.sin(17.3*t+1)))
            Lr = self.lampL*f; X = M[:3, :3]; S.quad_light(X @ self.lampc+M[:3, 3], X @ self.lampu, X @ self.lampv, Lr, idx=self.li); S.mat_update(self.lm, emit=tuple(Lr)); mv(self.lh)
