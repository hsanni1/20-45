"""THE FLYING CARS. four vehicles (see build_fly.py), endless traffic on L.SKY, and the hero flights near the camera. everything is a pure function of t."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, json, math; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [ROOT+'/lume', ROOT, HERE]
import numpy as np, importlib.util
from lume import TRS
from film import layout as L, camera as K
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d as gauss
_sp = importlib.util.spec_from_file_location('fly_mats', HERE+'/mats.py'); mats = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(mats)
NAMES = ['sport', 'family', 'taxi', 'bus']; HALF = np.array([2.6, 3.0, 3.3, 7.2]); HZ = 96.
PAL = np.array([(1.05, 1.05, 1.04), (.62, .64, .66), (.13, .14, .155), (.36, .022, .014), (.030, .062, .16), (.030, .20, .20), (.72, .19, .025), (.62, .50, .35), (.34, .50, .58), (.10, .15, .11)]); PW = np.array([.27, .15, .11, .10, .09, .08, .06, .06, .06, .02])
nrm = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
# ---------------------------------------------------------------- traffic
class Traffic:
    ROWS = (-10.5, -3.4, 3.4, 10.5); UPS = (0., 5.5, 11.)
    def __init__(s):
        r = np.random.default_rng(2045); A = []; base = 0; TP, TT, TB = [], [], []; s.ds, s.len = [], []
        for li, l in enumerate(L.SKY):
            n = len(l.S); P = l.P.copy(); R = nrm(np.cross(l.T, [0, 0, 1.])); sh = np.zeros(n)
            for x, y, h, rad, _ in L.TOWERS2:                                   # the whole stream swings round a tower that stands too near
                d = np.hypot(P[:, 0]-x, P[:, 1]-y); i = d.argmin(); need = rad+20-d[i]
                if need > 0 and P[i, 2] < h-26+10: q = np.sign((np.array([x, y])-P[i, :2]) @ R[i, :2]); sh -= q*need*np.exp(-.5*((l.S-l.S[i])/75)**2)
            P = P+R*sh[:, None]; T = nrm(np.gradient(P, axis=0)); T = nrm(gauss(T, 8, axis=0, mode='nearest')); hd = np.unwrap(np.arctan2(T[:, 1], T[:, 0])); bank = np.clip(np.arctan(gauss(np.gradient(hd)/np.gradient(l.S), 14, mode='nearest')*45**2/9.8), -.62, .62)
            TP.append(P); TT.append(T); TB.append(bank); s.ds.append(l.S[1]-l.S[0]); s.len.append(l.len)
            for ui, up in enumerate((0., 8.) if li < 4 else (0.,)):
                for ri, off in enumerate(s.ROWS):
                    if li > 3 and ri in (0, 3): continue                    # the far, high lanes: two columns only
                    v = (38, 47, 52, 41)[ri]+(0, 3, -2)[ui]+r.uniform(-1.5, 1.5); x = r.uniform(0, 120); prev = 0; left = 0; gp = 20.
                    while x < l.len-25:
                        k = r.choice(4, p=((0, .45, .55, 0), (.5, .5, 0, 0), (.45, .55, 0, 0), (0, .2, .45, .35))[ri] if ui < 2 else ((.2, .5, .3, 0), (.6, .4, 0, 0), (.5, .5, 0, 0), (.2, .5, .3, 0))[ri])
                        new = left == 0
                        if new: left = int(r.integers(2, 6)); gp = r.uniform(15, 26)            # columns of 2 to 5 at an even distance, then a long gap
                        left -= 1; g = r.uniform(90, 215)*(1.3 if li > 3 else 1.) if new else gp+r.normal(0, 1.2); x += g+HALF[k]+HALF[prev]; prev = k; c = PAL[r.choice(len(PAL), p=PW)] if k < 2 or r.random() < .12 else PAL[0]*r.uniform(.9, 1.05); A.append((li, base, k, x, v, off+r.normal(0, .2), up+r.normal(0, .15), *r.uniform(0, 2*np.pi, 4), *(c*r.uniform(.88, 1.1)), r.random()))
            base += n
        s.P, s.T, s.B = np.vstack(TP), np.vstack(TT), np.concatenate(TB); s.set(np.array(A)); s.nlast = None
    def set(s, A): s.A = A; s.li = A[:, 0].astype(int); s.base = A[:, 1].astype(int); s.k = A[:, 2].astype(int); s.L = np.array(s.len)[s.li]; s.inv = 1/np.array(s.ds)[s.li]; s.nn = np.round(s.L*s.inv).astype(int)
    def at(s, t, full=True):
        A = s.A; p1, p2, p3, p4 = A[:, 7:11].T; S = (A[:, 3]+A[:, 4]*t+1.6*np.sin(.23*t+p1)) % s.L; x = S*s.inv; i = np.clip(x.astype(int), 0, s.nn-1); w = (x-i)[:, None]; i = i+s.base; P = s.P[i]+(s.P[i+1]-s.P[i])*w; F = nrm(s.T[i]+(s.T[i+1]-s.T[i])*w); R = nrm(np.cross(F, [0, 0, 1.])); U = np.cross(R, F)
        off = A[:, 5]+.35*np.sin(.41*t+p2); up = A[:, 6]+.28*np.sin(.63*t+p3)+.12*np.sin(1.37*t+p4); C = P+R*off[:, None]+U*up[:, None]
        if not full: return C, S
        a = (s.B[i]+(s.B[i+1]-s.B[i])*w[:, 0])*(.92+.12*np.sin(p4))+.022*np.sin(.55*t+p1)+.013*np.sin(1.21*t+p3); c, z = np.cos(a)[:, None], np.sin(a)[:, None]; R, U = R*c+U*z, U*c-R*z; b = -.035+.014*np.sin(.5*t+p2); F, U = F+U*b[:, None], U-F*b[:, None]      # nose a little down, as they pull forward
        e0, e1 = np.where(s.li == 1, 620., 0.), np.where(s.li == 0, 520., 0.); g = np.clip(np.minimum((S-e0)/np.where(e0 > 0, 260., 110.), (s.L-e1-S)/np.where(e1 > 0, 260., 110.)), 0, 1)[:, None]; M = np.empty((len(A), 3, 4), np.float32); M[:, :, 0] = R*g; M[:, :, 1] = F*g; M[:, :, 2] = U*g; M[:, :, 3] = C; return M, S
# ---------------------------------------------------------------- hero flights
def keys(ts, tab):
    a = np.asarray(tab, float); v = PchipInterpolator(a[:, 0], a[:, 1:], axis=0)(np.clip(ts, a[0, 0], a[-1, 0])); return v
class Flight:
    """one vehicle on its own path: positions P at times ts (HZ per second). attitude follows from the flight itself"""
    def __init__(s, kind, tint, ts, P, show, phase=0., sm=.22, climb=.42, bank=1., lean=None):
        s.kind, s.tint, s.t0, s.show = kind, tint, ts[0], show; P = gauss(P, sm*HZ, axis=0, mode='nearest'); f = phase*1.7+ts; P = P+np.stack([.10*np.sin(.83*f)+.05*np.sin(1.9*f), 0*f, .11*np.sin(1.07*f+1)+.05*np.sin(2.3*f)], 1)*s.calm(ts, P)[:, None]; s.P = P; V = np.gradient(P, 1/HZ, axis=0); V = gauss(V, .15*HZ, axis=0, mode='nearest'); sp = np.linalg.norm(V[:, :2], axis=1)
        H = V.copy(); H[:, 2] = 0; H0 = getattr(s, 'h0', None); w = np.clip(sp/6, 0, 1)[:, None]; H = nrm(H)*w+nrm(np.asarray(s.rest))*(1-w); H = nrm(gauss(nrm(H), .18*HZ, axis=0, mode='nearest')); A = gauss(np.gradient(V, 1/HZ, axis=0), .25*HZ, axis=0, mode='nearest'); R = np.cross(H, [0, 0, 1.]); lat = np.sum(A*R, 1); fw = np.sum(A*H, 1); roll = np.clip(np.arctan(lat/14.), -.50, .50)*(1, 1, .85, .5)[kind]*(bank(ts) if callable(bank) else bank)+(0 if lean is None else lean(ts))*np.clip(sp/12, 0, 1)
        pitch = np.clip(np.arctan2(V[:, 2], np.maximum(sp, 8))*climb, -.42, .40)-np.clip(fw/9.8*.07, -.12, .16); roll, pitch = gauss(roll, .2*HZ, mode='nearest'), gauss(pitch, .2*HZ, mode='nearest')
        cp, sp_ = np.cos(pitch)[:, None], np.sin(pitch)[:, None]; F = H*cp+np.array([0, 0, 1.])*sp_; U = np.cross(R, F); c, z = np.cos(roll)[:, None], np.sin(roll)[:, None]; R2, U2 = R*c-U*z, U*c+R*z; s.M = np.zeros((len(P), 4, 4)); s.M[:, :3, 0] = R2; s.M[:, :3, 1] = F; s.M[:, :3, 2] = U2; s.M[:, :3, 3] = P; s.M[:, 3, 3] = 1; s.speed = sp; s.fw = fw
    rest = (-.35, -.94, 0.)
    def calm(s, ts, P): return np.ones(len(ts))
    def at(s, t):
        x = np.clip((t-s.t0)*HZ, 0, len(s.P)-1.001); i = int(x); M = s.M[i]*(1-x+i)+s.M[i+1]*(x-i); a = nrm(M[:3, :3].T).T; M[:3, :3] = a; return M
    def val(s, A, t): return float(np.interp((t-s.t0)*HZ, np.arange(len(A)), A))
class Parked(Flight):
    def calm(s, ts, P): return np.clip(ts-46.8, 0, 1)
PAD = np.array([L.PLAZA['pos'][0]-5., L.PLAZA['pos'][1]-3., L.PLAZA['pos'][2]+.33])       # the pad our air taxi stands on until 46.3 s
def flights():
    O = []; T0, T1 = 31.5, 47.; ts = np.arange(T0, T1, 1/HZ); E = np.array([K.cam(t)['eye'] for t in ts]); E = gauss(E, .22*HZ, axis=0, mode='nearest'); D = np.array([(lambda c: c['target']-c['eye'])(K.cam(t)) for t in ts]); yaw = gauss(np.unwrap(np.arctan2(D[:, 0], D[:, 1])), .5*HZ, mode='nearest'); yaw = np.where(ts > 36.2, yaw[np.searchsorted(ts, 36.2)], yaw)      # we turn away at 36.8, they fly on
    def rel(t0, t1, tab, h=None):
        k = (ts >= t0) & (ts <= t1); y = yaw[k] if h is None else np.full(k.sum(), h); o = keys(ts[k], tab); f = np.stack([np.sin(y), np.cos(y), 0*y], 1); r = np.stack([np.cos(y), -np.sin(y), 0*y], 1); return ts[k], E[k]+r*o[:, :1]+f*o[:, 1:2]+np.array([0, 0, 1.])*o[:, 2:3]
    # (a) we join the stream. (right, ahead, up) of our eye
    a = lambda k, c, tab, sh, p, **w: O.append(Flight(k, c, *rel(32., 38.6, tab), sh, p, **w))
    a(1, (.50, .74, .80), [(32., -26, -22, -4), (33.0, -14, -5, -2.2), (33.7, -8.8, 11.5, -1.5), (34.3, -7.4, 13.0, -1.7), (35.3, -7.3, 13.4, -1.9), (36.0, -8.2, 17, -2.4), (36.6, -13, 40, -8), (37.6, -30, 105, -22), (38.6, -50, 170, -26)], (32.4, 38.5), 1, climb=.24, bank=lambda t: .12+.7*L.sm(35.9, 36.8, t), lean=lambda t: .17*(1-L.sm(35.7, 36.7, t)))      # leans a little towards us: we see the family
    a(0, (.42, .022, .014), [(32., 16, -40, -2), (33.4, 9.2, -16, -.8), (34.1, 7.3, 1, -.7), (34.6, 6.9, 12, -.9), (35.3, 7.0, 25, -1.5), (36.1, 10, 52, -8), (37.2, 22, 140, -26), (38.6, 40, 240, -30)], (32.9, 38.5), 2)
    a(3, (1, 1, .99), [(32., 6, -58, 11), (33.0, 5, -24, 9.6), (33.7, 3.0, 12, 9.0), (34.4, .0, 32, 8.4), (35.4, -3, 42, 7.4), (36.2, -8, 60, -2), (37.2, -14, 120, -20), (38.6, -20, 200, -24)], (32.4, 38.5), 3)
    a(2, (1, 1, .99), [(32., 30, -6, -2), (33.2, 17, 19, -2.6), (34.4, 13.5, 24, -2.8), (35.4, 15, 33, -5), (36.2, 19, 52, -12), (37.2, 30, 104, -28), (38.6, 50, 180, -34)], (32., 38.5), 4)
    a(1, (.80, .78, .72), [(32., -26, 24, 6), (33.2, -17, 31, 4.6), (34.6, -13, 36, 3.8), (35.6, -15, 45, .5), (36.4, -20, 72, -12), (37.4, -30, 130, -28), (38.6, -40, 200, -30)], (32., 38.5), 5)
    a(0, (.045, .085, .20), [(32., 3, 50, 1), (33.4, 1, 47, 1.5), (34.8, 4, 52, -.5), (35.8, 6, 72, -9), (36.8, 9, 120, -26), (38.6, 20, 230, -34)], (32., 38.5), 6)
    a(2, (1, 1, .99), [(32., -40, 20, -9), (33.4, -25, 30, -8), (34.8, -22, 34, -8.5), (35.8, -26, 50, -16), (36.8, -36, 92, -32), (38.6, -60, 180, -36)], (33., 38.5), 7)
    a(1, (.68, .17, .022), [(32., 34, 26, 9), (33.4, 24, 38, 7), (34.8, 20, 44, 5.5), (35.8, 23, 60, -4), (36.8, 30, 105, -22), (38.6, 48, 200, -30)], (32., 38.5), 8)
    # (b) the dive home, fixed heading. at 41 s we brake for the hall and they do not: three swing right and join sky2, three swing left and fly off
    s2 = L.SKY[2]; h = math.atan2(-.30, -.953); TB = 40.9
    def dive(k, c, tab, p, end, te, off=0., up=0.):
        """end: where on sky2 (x) it is at te, or (position, velocity) of a free way out"""
        tr = np.arange(37.4, TB+1.5/HZ, 1/HZ); q = np.searchsorted(ts, 37.4); E1 = E[q:q+len(tr)]; o = gauss(keys(tr, [(a, b, f, z-.235*f*float(L.sm(37.8, 38.8, a))) for a, b, f, z in tab]), .15*HZ, axis=0, mode='nearest'); P = E1+np.array([math.cos(h), -math.sin(h), 0])*o[:, :1]+np.array([math.sin(h), math.cos(h), 0])*o[:, 1:2]+np.array([0, 0, 1.])*o[:, 2:3]
        if np.ndim(end): W = lambda t: np.asarray(end[0], float)+np.asarray(end[1], float)*(np.atleast_1d(t)-te)[:, None]
        else: i = np.argmin(np.abs(s2.P[:, 0]-end)); W = lambda t: s2.at(np.clip(s2.S[i]+50*(np.atleast_1d(t)-te), 0, s2.len), np.full(np.size(t), float(off)), np.full(np.size(t), float(up)))
        t0 = tr[-1]; p0, v0 = P[-1], (P[-1]-P[-13])*HZ/12; p1 = W(te)[0]; v1 = (W(te+.05)-W(te-.05))[0]/.1; D = te-t0; tm = np.arange(t0+1/HZ, te, 1/HZ); x = ((tm-t0)/D)[:, None]; mid = p0*(1-10*x**3+15*x**4-6*x**5)+v0*D*(x-6*x**3+8*x**4-3*x**5)+v1*D*(-4*x**3+7*x**4-3*x**5)+p1*(10*x**3-15*x**4+6*x**5); y = np.clip((tm-t0)/1.0, 0, 1); zz = p0[2]+v0[2]*(y-y**3+.5*y**4); mid[:, 2] = zz+(p1[2]-zz)*L.sm5(.15, 1, x[:, 0]); tz = np.arange(tm[-1]+1/HZ, 58., 1/HZ); t = np.r_[tr, tm, tz]; O.append(Flight(k, c, t, np.vstack([P, mid, W(tz)]), (37.4, 57.8), p, climb=.95))
    dive(0, (.72, .19, .025), [(37.4, -22, 26, 8), (38.6, -14, 14, 3.5), (39.5, -9.5, 15, .6), (40.5, -9.5, 18, -1.2), (41.2, -12, 22, 0)], 11, ((214, 296, 62), (50, -12, 0)), 44.4)
    dive(1, (.95, .95, .93), [(37.4, 4, 30, 6), (38.6, 13, 24, 1), (39.5, 13.5, 25, -1.6), (40.5, 13, 26.5, -2.2), (41.2, 17, 27, -1)], 12, -60, 44.8, -10, 14)
    dive(2, (1, 1, .99), [(37.4, 20, 40, 10), (38.6, 21, 34, 6.5), (39.6, 20, 33, 5.4), (40.6, 21, 35, 5.2), (41.2, 24, 37, 6)], 13, -105, 45.0, 6, 20)
    dive(3, (1, 1, .99), [(37.4, -20, 60, 12), (38.6, -19, 45, 8), (39.6, -18, 40, 6), (40.6, -18, 42, 6), (41.2, -21, 45, 8)], 14, ((204, 226, 86), (50, -20, 0)), 44.5)
    dive(0, (.04, .075, .19), [(37.4, 20, -40, 6), (39.0, 13, -30, 3), (39.8, 7.6, -10, 1.4), (40.3, 6.6, 5, .6), (40.8, 5, 20, -.5), (41.2, 5, 34, -1)], 15, -135, 45.0, -6, 13)
    dive(1, (.030, .20, .20), [(37.4, 0, 66, -4), (38.6, 0, 52, -6), (39.6, -2, 46, -6.4), (40.6, -3, 47, -5), (41.2, -5, 50, -3)], 16, ((268, 206, 57), (50, -20, 0)), 44.8)
    # (c) an air taxi leaves the sky plaza: skids off at 46.4, past the edge at 47.8 s, ahead of us on the left, then over to the stream across the river
    t = np.arange(23., 59.6, 1/HZ); p = PAD; Z = L.PLAZA['pos'][2]; P = keys(t, [(23., *p), (46.3, *p), (46.9, p[0], p[1]-.6, Z+1.7), (47.4, p[0]-1., p[1]-5.5, Z+2.7), (47.8, p[0]-3, p[1]-14.5, Z+3.1), (48.1, p[0]-7, p[1]-25, Z+2.7), (48.4, p[0]-13, p[1]-38, Z+2.2), (48.8, p[0]-22.5, p[1]-57, Z+2.6), (49.2, p[0]-36, p[1]-73, Z+5), (49.7, p[0]-59, p[1]-83, Z+9.5), (50.5, p[0]-101, p[1]-82, Z+11), (51.6, p[0]-157, p[1]-60, Z+12)]); i = np.argmin(np.abs(s2.P[:, 0]-(p[0]-157))); W = s2.at(np.clip(s2.S[i]+50*(t-51.6), 0, s2.len), np.full(len(t), 0.), np.full(len(t), 14.)); q = L.sm5(49.8, 52.4, t)[:, None]
    f = Parked(2, (1, 1, .99), t, P*(1-q)+W*q, (23., 59.5), 21, sm=.16); f.skid = lambda x: .33*(1-L.sm(46.9, 47.8, x)); O.append(f)
    # (d) the family comes past the terrace, looks in, and turns away
    t = np.arange(46.8, 54.2, 1/HZ); Flight.rest = (1, 0, 0.); O.append(Flight(1, (.50, .74, .80), t+5.8, keys(t, [(46.8, -84, 44, -6), (48.4, -42, 32, -1.4), (49.3, -22.5, 28.5, .5), (50.1, -5.5, 27, 1.4), (50.9, 6.5, 29, 2.0), (51.7, 16.5, 37, 3.2), (52.5, 25, 52, 5.2), (53.3, 31, 73, 8), (54.2, 36, 99, 11)]), (53., 59.8), 31, sm=.3, bank=lambda t: .10+.75*L.sm(56.7, 58.0, t), lean=lambda t: .15*(1-L.sm(56.4, 57.6, t)))); Flight.rest = (-.35, -.94, 0.); return O
def spin(a): c, s = math.cos(a), math.sin(a); M = np.eye(4); M[0, 0] = M[1, 1] = c; M[0, 1] = -s; M[1, 0] = s; return M
def rotx(a): c, s = math.cos(a), math.sin(a); M = np.eye(4); M[1, 1] = M[2, 2] = c; M[1, 2] = -s; M[2, 1] = s; return M
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; m = mats.make(S); A = S.load(HERE+'/flyers.npz', m); meta = json.load(open(HERE+'/meta.json')); self.F = flights(); q = self.q = Traffic()
        # take vehicles out of the traffic that would ever meet us or a hero flight, and find those that come near enough for the full model
        tt = np.arange(L.T_BLACK, L.T_END+.1, 1/20.); eye = np.array([K.cam(t)['eye'] for t in tt]); mind = np.full(len(q.A), 1e9); bad = np.zeros(len(q.A), bool); need = HALF[q.k]
        for t, e in zip(tt, eye):
            C, _ = q.at(t, False); d = np.linalg.norm(C-e, axis=1); mind = np.minimum(mind, d); bad |= d < need+6.5+(3. if t > 38 else 0)
            for f in self.F:
                if f.show[0] <= t <= f.show[1]: bad |= np.sum((C-f.at(t)[:3, 3])**2, 1) < (need+HALF[f.kind]*.8+2.5)**2
        q.set(q.A[~bad]); mind = mind[~bad]; near = mind < 190; self.g = []; seen = []
        M, _ = q.at(30.)
        for k, n in enumerate(NAMES):
            i = np.where((q.k == k) & near)[0]; j = np.where((q.k == k) & ~near)[0]; ti = q.A[:, 11:15].astype(np.float32)
            self.g.append((i, S.scatter(A[n+'_allp'], M[i], M[i], ti[i]))); self.g.append((i, S.scatter(A[n+'_allr'], M[i], M[i]))); self.g.append((j, S.scatter(A[n+'_lo'], M[j], M[j], ti[j])))
        self.count = (len(q.A), int(near.sum()), int(bad.sum())); self.h = []
        for f in self.F:
            n = NAMES[f.kind]; I = np.eye(4); c = np.asarray(f.tint, float); f.meta = meta[n]; self.h.append(dict(body=[S.place(A[n+'_paint'], I, I, c), S.place(A[n+'_rest'], I, I)], sk=S.place(A[n+'_skids'], I, I), d=[S.place(A['%s_d%d' % (n, d[0])], I, I, c) for d in f.meta['ducts']], r=[S.place(A['%s_r%d' % (n, d[0])], I, I) for d in f.meta['ducts']]))
    def tilt(self, f, t): v = f.val(f.speed, t); return math.radians(np.interp(v, [0, 6, 22, 70], [0, 8, 26, f.meta['cruise']])+np.clip(f.val(f.fw, t)*1.0, -14, 16)*min(v/10, 1))
    def update(self, t):
        S = self.S; dt = S.dt; M, s0 = self.q.at(t); M1, s1 = self.q.at(t+dt); j = s1 < s0-1000; M1[j] = M[j]
        for i, h in self.g: S.move(h, M[i], M1[i])
        for f, h in zip(self.F, self.h):
            on = f.show[0] <= t <= f.show[1]
            for x in h['body']+[h['sk']]+h['d']+h['r']: S.show(x, on)
            if not on: continue
            A, B = f.at(t), f.at(t+dt); [S.move(x, A, B) for x in h['body']]; a, b = self.tilt(f, t), self.tilt(f, t+dt); z = getattr(f, 'skid', lambda x: 0.); S.move(h['sk'], A @ TRS((0, 0, -float(z(t)))), B @ TRS((0, 0, -float(z(t+dt)))))
            for n, (d, hd, hr) in enumerate(zip(f.meta['ducts'], h['d'], h['r'])):
                o = TRS(d[1:4]); X, Y = A @ o @ rotx(-a), B @ o @ rotx(-b); S.move(hd, X, Y); w = 1. if n in (0, 3, 4) else -1.; ph = n*.7+t*3.; S.move(hr, X @ spin(ph), Y @ spin(ph+w*math.radians(40)))
