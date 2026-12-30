"""The city outside the window, before: a baked rainy night (main.py, near.py, comp.py) with live traffic, wet reflections, rain and beacons on top."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume'); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, lume, cv2, numba
from lume import *
from film import layout as L
import cars, skyb
HERE = os.path.dirname(os.path.abspath(__file__))
FX = .7536; GAIN = 7.
_g = np.linspace(0, 1, 4096); _lin = _g*(_g*(_g*.305306011+.682171111)+.012522878); LUT = (np.interp(np.linspace(0, 1, 16384)**2, _lin, _g)*255+.5).astype(np.uint8)
@numba.njit(cache=True, fastmath=True)
def splat(A, W, S):
    """S rows: u v (px) half width, length down, rise up, r g b. bright streaks under the lamps, broken by the wet road W"""
    h, w = A.shape[0], A.shape[1]
    for i in range(S.shape[0]):
        u, v, s, l, up, r, g, b = S[i]; x0 = max(0, int(u-3*s-1)); x1 = min(w, int(u+3*s+2)); y0 = max(0, int(v-3*up-1)); y1 = min(h, int(v+4*l+2))
        for y in range(y0, y1):
            dy = y+.5-v; k = math.exp(-dy/l) if dy > 0 else math.exp(-(dy/up)**2); ss = s*(1+.35*max(dy, 0.)/l)
            for x in range(x0, x1): dx = (x+.5-u)/ss; q = k*math.exp(-.5*dx*dx)*W[y, x]; A[y, x, 0] += r*q; A[y, x, 1] += g*q; A[y, x, 2] += b*q
@numba.njit(cache=True)
def encode(A, lut, k):
    o = np.empty(A.shape, np.uint8)
    for y in range(A.shape[0]):
        for x in range(A.shape[1]):
            for c in range(3): o[y, x, c] = lut[min(16383, int(math.sqrt(max(A[y, x, c], 0.)*k)*16383+.5))]
    return o
def creep(t, ph, per, step):
    """stop and go: distance rolled at time t, and speed"""
    f = lambda t: (np.floor((t+ph)/per)+L.sm5(.10, .62, ((t+ph)/per) % 1))*step; return f(t)-f(0*t), (f(t+.05)-f(t-.05))/.1
class Part:
    SCENES = ('room',)
    def __init__(self, S, scene):
        self.S = S; self.rot = [np.eye(4)]; r = np.random.default_rng(5); sky = skyb.sky(); S.env(sky, which='seen'); el = cv2.GaussianBlur(sky, (0, 0), 6); S.env(cv2.resize(el, (256, 128), interpolation=cv2.INTER_AREA)*1.0, which='light')
        Z = np.load(HERE+'/relief.npz'); self.w, self.h = [int(x) for x in Z['size']]; self.top = self.h*FX/self.w; mm = S.mat(base=0, emit=(GAIN,)*3, emit_tex=HERE+'/tex/main.png', cam_emit=True, spec=0.); mn = S.mat(base=0, emit=(GAIN,)*3, emit_tex=HERE+'/tex/near.png', cam_emit=True, spec=0.)
        main = S.proto(dict(P=Z['main_P'], I=Z['main_I'], UV=Z['main_UV'], mat=mm), 2); near = S.proto(dict(P=Z['near_P'], I=Z['near_I'], UV=Z['near_UV'], mat=mn), 2); occ = S.proto(dict(P=Z['occ_P'], I=Z['occ_I'], UV=Z['occ_UV'], mat=mm), 2); e = L.H_EYE; R = lambda a: axis_rot((0, 0, 1), a, e); self.side = [R(68), R(-68)]
        self.H = dict(main=[S.place(main)], near=[S.place(near)], occ=[S.place(occ)], side=[S.place(main, m) for m in self.side])
        # the road wears a living texture: baked wet asphalt plus the light of every car
        img = S._img(HERE+'/tex/main.png')[..., :3].astype(np.float32)/255; lin = img*(img*(img*.305306011+.682171111)+.012522878)*GAIN; s = np.arange(40, 1500, 3.); v = np.linspace(-11.3, 11.3, 9); q, d = L.river_at(s); n = np.c_[-d[:, 1], d[:, 0]]; P = np.concatenate([np.c_[q+n*o, np.full(len(s), -25.87)] for o in v]); uv = self.px(P); vis = (P[:, 1] > 60) & (uv[:, 0] < self.w-3) & (uv[:, 0] > 2) & (uv[:, 1] < self.h-3); u0, v0 = np.floor(uv[vis].min(0)-4).astype(int).clip(0); u1, v1 = np.ceil(uv[vis].max(0)+4).astype(int); self.o = np.array([u0, v0]); self.base = lin[v0:v1, u0:u1].copy(); H, W = self.base.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); k = 1920./self.w; self.wet = np.clip(.85+.9*fbm(np.dstack([xx*k/34., yy*k/3.2, 0*xx]), 4)+.35*fbm(np.dstack([xx*k/160., yy*k/22., 0*xx]), 3, seed=4), .15, 2.2).astype(np.float32); self.tx = S.tex(np.zeros((H, W, 3), np.uint8)); rm = S.mat(base=0, emit=(GAIN,)*3, emit_tex=self.tx, cam_emit=True, spec=0.); ns = len(s); i = np.arange(len(P)).reshape(9, ns); a, b, c, e_ = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; T = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, e_], -1).reshape(-1, 3)]); T = T[vis[T].all(1)]; UV = np.c_[(uv[:, 0]-u0)/W, 1-(uv[:, 1]-v0)/H]; rp = S.proto(dict(P=P, I=T, UV=UV, mat=rm), 2); self.H['road'] = [S.place(rp)]+[S.place(rp, m) for m in self.side]
        Bm = TRS((-24., 152., 0), (0, 0, -9)); S.place(S.proto(dict(P=np.array([[-13.2, 0, -5.8], [13.2, 0, -5.8], [13.2, 0, 5.8], [-13.2, 0, 5.8]]), I=[[0, 1, 2], [0, 2, 3]], UV=[[0, 0], [1, 0], [1, 1], [0, 1]], mat=S.mat(base=0, emit=(1.75, 1.72, 1.7), emit_tex=HERE+'/tex/ad.png', cam_emit=True, spec=0.))), Bm @ TRS((0, -5.6, -5.8)), mask=3)
        # cars
        self.C = []; kinds = ['sedan', 'hatch', 'suv', 'van', 'bus', 'bike']; bins = [0, 260, 420, 700, 3000]; air = np.array([.050, .030, .0185]); self.pr = {}
        for b in range(4):
            Tm = math.exp(-(bins[b]+60 if b else 170)/1000.); f = air*(1-Tm); m = dict(body=S.mat(base=(1, 1, 1), rough=.35, coat=.6, coat_rough=.12, emit=f+np.array([.020, .012, .007])*Tm), dark=S.mat(base=(.02,)*3, rough=.12, emit=f+.002), win=S.mat(base=0, vcol_emit=True, emit=np.array([.26, .22, .145])*Tm, cam_emit=True), plate=S.mat(base=(.6,)*3, emit=(.12*Tm,)*3))
            for k in kinds: self.pr[k, b] = S.proto(cars.car(k).parts(m))
        for lane, off in enumerate((2.6, 6.2, 9.8, -2.6, -6.2, -9.8)):
            x = 62.+r.uniform(0, 5); i = 0
            while x < 1350: k = kinds[r.choice(6, p=[.38, .20, .20, .10, .055, .065])]; x += cars.LEN[k]/2; self.C.append((lane, off+r.uniform(-.22, .22)+(1.4 if k == 'bike' else 0), x, i, kinds.index(k), r.random(), *(cars.COL[r.integers(len(cars.COL))]*r.uniform(.7, 1.2) if k != 'bus' else (.45, .12, .08)))); x += cars.LEN[k]/2+r.uniform(1.2, 3.2)*(1+max(0, x-500)/900); i += 1
        C = self.C = np.array(self.C); self.L2 = np.array([cars.LEN[k]/2 for k in kinds])[C[:, 4].astype(int)]; self.Wd = np.array([cars.W2[k] for k in kinds])[C[:, 4].astype(int)]; self.yb = np.digitize(L.river_at(C[:, 2])[0][:, 1], bins)-1; self.ch = []; I = np.eye(4)[None, :3]
        for (k, b), p in self.pr.items():
            ix = np.where((C[:, 4] == kinds.index(k)) & (self.yb == b))[0]
            if len(ix): self.ch.append((ix, S.scatter(p, np.repeat(I, len(ix), 0), tint=C[ix][:, [6, 7, 8, 5]])))
        q4 = np.array([[0, -1, -1], [0, 1, -1], [0, 1, 1], [0, -1, 1.]]); L4 = lambda c: S.proto(dict(P=q4, I=[[0, 1, 2], [0, 2, 3]], mat=S.mat(base=0, emit=c, cam_emit=True, spec=0.))); self.lh = [[S.scatter(L4(c), I*0) for _ in range(2)] for c in ((5.5, .25, .10), (26., 1.3, .45), (30., 26., 19.))]
        self.H['cars'] = [h for _, h in self.ch]; self.H['carlights'] = [h for q in self.lh for h in q]; self.H['heads'] = []
        # lamp heads that really burn, beacons, rain
        hd = Z['heads']; sp, st = icosphere(1); col = hd[:, 3:]/hd[:, 3:].max(1, keepdims=True); od = hd[:, 3] > hd[:, 5]*2; ds = np.linalg.norm(hd[:, :3]-e, axis=1)
        for w_, c in ((od, (30, 15, 5.5)), (~od, (26, 25, 22))): self.H['heads'] += [S.scatter(S.proto(dict(P=sp, I=st, mat=S.mat(base=0, emit=c, cam_emit=True, spec=0.))), scatter_mats(hd[w_, :3], yaw=0, scale=np.maximum(.24, ds[w_]*.00062)*1.5))]
        self.bc = []
        for i, (x, y, h, q_, a_) in enumerate(L.TOWERS): m = S.mat(base=0, emit=(20, 1, .5), cam_emit=True); S.place(S.proto(dict(P=sp, I=st, mat=m)), TRS((x, y-.5, -26+h+4+.09*h), s=max(.45, y*.0011))); self.bc.append((m, r.uniform(0, 2.4), 2.2+.5*r.random()))
        n = 2600; self.rn = np.c_[r.uniform(-7, 7, n), 1.0+9*r.random(n)**.8, r.uniform(-3.5, 4.5, n)]; self.rn[:, 0] *= .25+self.rn[:, 1]/7; self.rv = r.uniform(6.5, 8.8, n); P, T, _ = lathe([(0, -.5), (.5, -.35), (.5, .35), (0, .5)], 5); self.rs = r.uniform(.0009, .0018, n); self.rh = S.scatter(S.proto(dict(P=P, I=T, mat=S.mat(base=0, emit=(.125, .108, .092), cam_emit=True, spec=0.))), np.repeat(I, n, 0)); self.H['rain'] = [self.rh]
        # a late train: only ever a string of soft lights behind the clock, it stops dead at 20:45
        self.tw = S.scatter(S.proto(dict(P=np.array([[-.42, 0, -.34], [.42, 0, -.34], [.42, 0, .34], [-.42, 0, .34]]), I=[[0, 1, 2], [0, 2, 3]], mat=S.mat(base=0, emit=(1.25, .85, .46), cam_emit=True, spec=0.))), np.repeat(I, 22, 0)); self.H['train'] = [self.tw]
        for hs in self.H.values(): [S.show(h, True, 3) for h in hs]      # nothing here blocks the light of the sky
    def px(self, P): v = np.asarray(P, float)-L.H_EYE; y = np.maximum(v[:, 1], 1.); k = self.w/(2*FX); return np.c_[(v[:, 0]/y+FX)*k, (self.top-v[:, 2]/y)*k]
    def update(self, t):
        S = self.S; tz = L.frozen(t); C = self.C; go = C[:, 1] > 0; ph = C[:, 0]*2.3+7-C[:, 3]*.55*np.where(go, -1, 1); per = 5.6+C[:, 0]*.45; ph = 200*per-(C[:, 3]*np.where(go, -1, 1)*-.42)+C[:, 0]*2.3; dx, sp = creep(np.full(len(C), tz), ph, per, 3.4+.3*C[:, 0]); s = C[:, 2]+np.where(go, 1, -1)*dx; q, d = L.river_at(s); n = np.c_[-d[:, 1], d[:, 0]]; p = q+n*C[:, 1:2]; f = d*np.where(go, 1, -1)[:, None]; g = np.c_[-f[:, 1], f[:, 0]]
        M = np.zeros((len(C), 3, 4)); M[:, :2, 0] = f; M[:, :2, 1] = g; M[:, 2, 2] = 1; M[:, :2, 3] = p; M[:, 2, 3] = -25.86; [S.move(h, M[ix]) for ix, h in self.ch]
        far = np.maximum(1., p[:, 1]/330.); ac = creep(np.full(len(C), tz+.5), ph, per, 3.4)[1]-sp; brake = (sp < .9) & (ac < .12) | (ac < -.35); Tr = np.exp(-p[:, 1]/1000.); toe = L.H_EYE[:2]-p; seef = (f*toe).sum(1) > 0
        def lamps(back, w): e = p+f*(np.where(back, -1, 1)*(self.L2+.02))[:, None]; z = np.where(self.L2 > 5, .95, .74); return [np.c_[e+g*(sd*w*self.Wd)[:, None], z-25.86] for sd in (1, -1)]
        def mats(P, ix, sy, sz): m = M[ix].copy(); m[:, :, 1] *= (sy*far[ix])[:, None]; m[:, :, 2] *= (sz*far[ix])[:, None]; m[:, :, 3] = P[ix]; return m
        tail, head = lamps(True, .74), lamps(False, .68); I0 = np.zeros((1, 3, 4)); jobs = (([~brake & ~seef], tail, .19, .095), ([brake & ~seef], tail, .22, .115), ([seef], head, .15, .10)); [S.move(self.lh[a][0], np.vstack([mats(P, ix, sy, sz) for P in lp] or [I0]) if ix.any() else I0) for a, ((ix,), lp, sy, sz) in enumerate(jobs)]
        def side(A): B = (self.side[0] @ A)[:, :3]; o = B[:, 0, 3] < -.79*np.maximum(B[:, 1, 3], 0); return B[o] if o.any() else I0
        Q = np.vstack([mats(P, ix, sy*1.5, sz*1.5) for (ix,), lp, sy, sz in jobs[:2] for P in lp[:1] if ix.any()]+[I0]); A = np.zeros((len(Q), 4, 4)); A[:, :3] = Q; A[:, 3, 3] = 1; S.move(self.lh[1][1], side(A)); hq = mats(head[0], seef, .2, .13); A = np.zeros((len(hq), 4, 4)); A[:, :3] = hq; A[:, 3, 3] = 1; S.move(self.lh[2][1], side(A))
        # their light on the wet road
        A = self.base.copy(); rows = []; k = self.w/(2*FX)
        def add(P, ix, w, ln, up, c):
            G = P[ix].copy(); G[:, 2] = -25.87; u = self.px(G)-self.o; dd = G[:, 1]; m = k/dd; vert = k*26.3/dd**2; rows.append(np.c_[u, np.maximum(w*m, .7), np.maximum(ln*vert, .8), np.maximum(up*vert, .7), np.asarray(c)[None]*Tr[ix][:, None]*np.ones((ix.sum(), 1))])
        for P in tail: add(P, ~seef & brake, .30, 5.5, .8, (2.4, .15, .05)); add(P, ~seef & ~brake, .28, 4., .7, (.75, .05, .018))
        for P in head: add(P, seef, .34, 7.5, 1.2, (3.2, 2.7, 1.95)); add(P+np.c_[f*3.2, 0*sp], ~seef, .8, 1.8, 2., (.42, .36, .26))
        c0 = np.c_[p, 0*sp]; add(c0, sp > -1, .95, .8, 1.6, (-.035, -.022, -.012)); splat(A, self.wet, np.vstack(rows).astype(np.float64)); S.tex_update(self.tx, encode(A.astype(np.float32), LUT, 1/GAIN))
        for m, a, per in self.bc: x = ((tz+a)/per) % 1; S.mat_update(m, emit=np.array([24., 1.1, .5])*(.04+float(L.sm(0, .12, x)*(1-L.sm(.38, .62, x)))))
        on = 12.6 < t < 15.3; S.show(self.tw, on, 3)
        if on: X = np.zeros((22, 3, 4)); X[:, 0, 0] = X[:, 1, 1] = X[:, 2, 2] = 1; X[:, 0, 3] = -20.5-5.2*(14-tz)-np.arange(22)*1.75-.9*(np.arange(22)//7); X[:, 1, 3] = 34; X[:, 2, 3] = -1.55; Y = X.copy(); Y[:, 0, 3] += 5.2*S.dt*(t < L.T_FLIP); S.move(self.tw, X, Y)
        fz = t >= L.T_FLIP; z = (self.rn[:, 2]+3.5-self.rv*tz) % 8-3.5; ln = np.full(len(z), .0042) if fz else self.rv*S.dt; X = np.zeros((len(z), 3, 4)); w = self.rs*(1.6 if fz else 1); X[:, 0, 0] = w; X[:, 1, 1] = w; X[:, 2, 2] = ln; X[:, 0, 2] = 0 if fz else ln*.07; X[:, 0, 3] = self.rn[:, 0]+(z+3.5)*.07; X[:, 1, 3] = self.rn[:, 1]; X[:, 2, 3] = z; S.move(self.rh, X)
