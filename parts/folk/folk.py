"""the people of the world after: a family with a porcelain robot, boats on the river, kites, balloons"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume')
import numpy as np, math, lume, importlib.util
from lume import *
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); AS = HERE+'/assets/'
def _mod(n):
    s = importlib.util.spec_from_file_location('folk_'+n, '%s/%s.py' % (HERE, n)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
mats, mo = _mod('mats'), _mod('motion'); A = lambda *a: np.array(a, float)
def from_H(x, y, d): t = math.tan(math.radians(L.H_FOV/2)); return L.H_EYE+(L.H_DIR+A(1, 0, 0)*x*t+L.H_UP*y*t*9/16)*d
# people that never move of their own: (asset, seat y, turned to the bow?)            rowers and wavers are listed apart
#   boat: s at 26 s, side (+ left bank), speed along the river, mesh, heading +1 downstream | the seated | moving ones | hero: s, side, speed after 38 s
BOATS = [dict(s=630.5, o=4.6, v=-.9, m='b0', h=-1, still=[('lean', 1.40, 0, -.27), ('guy', -1.5, 0, 0)], move=[('row1', 0., 1)], hero=(572., 7., .5)),
         dict(s=625., o=-9.4, v=.7, m='b1', h=1, still=[('point', -1.6, 0, .28)], move=[('wave1', -.5, 0), ('wave2', -1.05, 1)], hero=(590., 4., .4)),
         dict(s=655., o=6.0, v=-.6, m='b2', h=-1, still=[('old1', 1.40, 1, -.24), ('old2', 1.40, 1, .30)], move=[('row1', 0., 1)], hero=(608., 10., -.4)),
         dict(s=663., o=-7.5, v=.6, m='b3', h=1, still=[('wom', -1.6, 0, 0), ('guy', 1.45, 1, 0)], move=[], hero=(738., -6., .4)),
         dict(s=684., o=1.5, v=-.5, m='b4', h=-1, still=[('wom', -1.5, 0, -.2), ('point', 1.40, 1, 0)], move=[('wave2', -1.0, 0)], hero=(766., 3., -.4)),
         dict(s=706., o=-8., v=.5, m='b5', h=1, still=[('old1', -1.6, 0, -.2), ('old2', -1.6, 0, .3)], move=[], hero=(800., -5., .4)),
         dict(s=735., o=4., v=-.5, m='b1', h=-1, still=[('guy', -1.6, 0, 0), ('wom', 1.45, 1, 0)], move=[], hero=(632., 10., .3)),
         dict(s=790., o=-3., v=.4, m='b2', h=1, still=[('point', -1.5, 0, 0), ('wom', 1.4, 1, 0)], move=[], hero=(835., 3., .3))]
KITES = [dict(kid='kid1', at=(6.7, 15.6), kite='kite0', to=tuple(from_H(.385, .60, 46.)), seed=0), dict(kid='kid2', at=(8.0, 16.2), kite='kite1', to=tuple(from_H(.80, .80, 52.)), seed=3)]
BALLS = [('ball0', (.40, .36), 780., 1), ('ball1', (-.19, .50), 900., 4)]
RISE = .24         # they stand on a low flat stone, so that the grass does not swallow the child
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; self.m = m = mats.make(S); o = lume.load_asset(AS+'boats.npz'); P = lambda ps: S.proto([{**q, 'mat': m[q['mat']]} for q in ps], 2); self._cache = {}
        self.c = L.on_ground(*L.FAMILY['pos'])+A(0, 0, RISE); self._stone(); self.fam = [self._strip(n) for n in ('parent', 'girl')]; self._robot(); self.base = TRS(self.c)
        self.loops = {n: self._loop(n) for n in ('row1', 'wave1', 'wave2')}; ps = {}; oar = P(o['oar']); self.boats = []
        for b in BOATS:
            q = list(o[b['m']])
            for n, y, fw, x in b['still']:
                M = TRS((x, y, 0), (0, 0, 0 if fw else 180)) if n != 'lean' else TRS((x, y, 0), (0, 0, 180)); M = M if b['m'] else M
                q += [{**k, 'P': xform(k['P'], M)} for k in self._still(n)]
            e = dict(b, h=b['h']); e['id'] = S.place(P(q), TRS((0, 0, -200))); e['mv'] = []
            for n, y, bow in b['move']:
                l = self.loops[n]; M = TRS((0, y-.02, 0), (0, 0, 180)) if n == 'row1' else TRS((.0 if n == 'wave1' else .34, y, 0), (0, 0, 180 if not bow else 200)); hs = [S.place(l['body'], TRS((0, 0, -200))), S.place(l['head'], TRS((0, 0, -200)))]; e['mv'].append((n, M, hs, [S.place(oar, TRS((0, 0, -200))) for _ in (0, 1)] if n == 'row1' else []))
            self.boats.append(e)
        self.kites = []
        for k in KITES:
            g = L.on_ground(*k['at'])+A(0, 0, .85); to = A(*k['to']); yaw = math.degrees(math.atan2(-(to[0]-g[0]), to[1]-g[1])); S.place(P(self._still(k['kid'])), TRS(g, (0, 0, yaw))); hand = (TRS(g, (0, 0, yaw)) @ A(.12, .34, 1.30, 1))[:3]; n = 34; w = .055; T = np.concatenate([[[2*i, 2*i+1, 2*i+3], [2*i, 2*i+3, 2*i+2]] for i in range(n-1)]); X = np.zeros((2*n, 3), np.float32); X[:, 0] = np.arange(2*n)*.01; Y = np.tile([[0, 0, 1.]], (2*n, 1)); ta = S.proto(dict(P=X, P1=X.copy(), I=T, N=Y, mat=m['coral' if k['seed'] == 0 else 'orange']), 0); tp = S.last_parts[0]; S.place(ta); lp, lt, _ = tube(np.stack([np.linspace(0, 1, 24), 0*np.arange(24), 0*np.arange(24)], 1), .005, 4); li = S.proto(dict(P=lp, P1=lp.copy(), I=lt, N=np.tile([[0, 0, 1.]], (len(lp), 1)), mat=m['rope']), 0); lpt = S.last_parts[0]; S.place(li); self.kites.append(dict(k, id=S.place(P(o[k['kite']]), TRS(to)), tail=(tp, T, n, w), line=(lpt, lt), hand=hand, p=to))
        self.balls = [(S.place(P(o[n]), TRS((0, 0, -500))), xy, d, s) for n, xy, d, s in BALLS]
    def _stone(self):
        c = self.c; n, k = 72, 16; a = np.linspace(0, 2*np.pi, n, endpoint=False); P = [[0, 0]]; Z = [0.]
        for j in range(1, k): r = min(j/9., 1.)+max(j-9, 0)*.035; w = r*(1+.10*np.sin(2*a+1)+.06*np.sin(5*a+2)); P += list(np.stack([1.12*w*np.cos(a)-.03, .50*w*np.sin(a)], 1)); Z += [-max(j-8.4, 0)**1.6*.026]*n
        P = np.array(P); g = L.ground(c[0]+P[:, 0], c[1]+P[:, 1])-(c[2]-RISE); X = np.c_[P, g+np.array(Z)-.004+.006*fbm(P*4, 3)*(np.array(Z) == 0)+.05*fbm(P*3, 3, seed=2)*(np.array(Z) < 0)]; T = [[0, 1+i, 1+(i+1) % n] for i in range(n)]
        for j in range(k-2): p = 1+j*n; T += [t for i in range(n) for i2 in [(i+1) % n] for t in ([p+i, p+n+i, p+n+i2], [p+i, p+n+i2, p+i2])]
        self.S.place(self.S.proto(dict(P=X, I=np.array(T), N='smooth', mat=self.m['rock']), 2), TRS(c))
    def _still(self, n, fr=0):
        if n not in self._cache:
            z = np.load(AS+n+'.npz'); r = []; M = z['MH'][fr]
            for i, q in enumerate(z['meta']):
                w, mt = str(q).split('|'); P = z['%dX' % i][fr] if w == 'b' else xform(z['%dP' % i], M); r.append(dict(P=P, I=z['%dT' % i], N='smooth', mat=mt, **{k: z['%d%s' % (i, k)] for k in ('UV', 'C') if '%d%s' % (i, k) in z.files}))
            self._cache[n] = [{**q, 'N': lume.smooth_normals(q['P'], q['I'])} for q in r]
        return self._cache[n]
    def _figure(self, z, X0):
        """deforming body + rigid head from a baked strip. X0: list of first shapes"""
        S, m = self.S, self.m; meta = [str(q).split('|') for q in z['meta']]; bi = [i for i, q in enumerate(meta) if q[0] == 'b']; hi = [i for i, q in enumerate(meta) if q[0] == 'h']; opt = lambda i: {k: z['%d%s' % (i, k)] for k in ('UV', 'C') if '%d%s' % (i, k) in z.files}
        T = [z['%dT' % i] for i in bi]; b = S.proto([dict(P=x, P1=np.array(x), I=t, N='smooth', mat=m[meta[i][1]], **opt(i)) for i, x, t in zip(bi, X0, T)], 0); ids = list(S.last_parts); h = S.proto([dict(P=z['%dP' % i], I=z['%dT' % i], N='smooth', mat=m[meta[i][1]], **opt(i)) for i in hi], 2); return b, ids, T, h
    def _strip(self, n):
        z = np.load(AS+n+'.npz'); X = np.load(AS+n+'_x.npy', mmap_mode='r'); c = np.cumsum([0]+[int(z[k][0]) for k in ['%dX' % i for i, q in enumerate(z['meta']) if str(q)[0] == 'b']]); get = lambda k: X[k].astype(np.float32)/2e4+np.array([0, 0, .9], np.float32); x = get(0); b, ids, T, h = self._figure(z, [x[a:e] for a, e in zip(c, c[1:])]); return dict(get=get, c=c, ids=ids, T=T, MH=z['MH'], n=len(X), hb=self.S.place(b, TRS(self.c)), hh=self.S.place(h, TRS(self.c)))
    def _loop(self, n):
        z = np.load(AS+n+'.npz'); X = [z['%dX' % i] for i, q in enumerate(z['meta']) if str(q)[0] == 'b']; b, ids, T, h = self._figure(z, [x[0] for x in X]); return dict(X=X, ids=ids, T=T, MH=z['MH'], fps=abs(float(z['fps'])), body=b, head=h)
    def _robot(self):
        z = np.load(AS+'robot.npz'); G = {}
        for j, q in enumerate(z['meta']): i, mt = str(q).split('|'); G.setdefault(int(i), []).append(dict(P=z['%dP' % j], I=z['%dT' % j], N='smooth', mat=self.m[mt], **({'C': z['%dC' % j]} if '%dC' % j in z.files else {})))
        self.rM = z['M']; self.rh = {i: self.S.place(self.S.proto(ps, 2), TRS(self.c)) for i, ps in G.items()}
    @staticmethod
    def _at(X, f, wrap=False):
        n = len(X); f = f % n if wrap else min(max(f, 0.), n-1.001); i = int(f); k = f-i; j = (i+1) % n; return X[i]*(1-k)+X[j]*k
    def boat(self, b, t):
        late = t > 38.; s0, o, v = b['hero'] if late else (b['s'], b['o'], b['v']); t0 = 45. if late else 26.; i = BOATS.index(next(x for x in BOATS if x['s'] == b['s'])); s = s0+v*(t-t0); p, d = L.river_at(s); q = p+np.array([-d[1], d[0]])*o; yaw = math.degrees(math.atan2(-d[0], d[1]))+(0 if b['h'] > 0 else 180)+5*math.sin(.23*t+i*2.1); f = 1.1+.13*i
        return TRS((q[0], q[1], L.WATER_Z+.035*math.sin(f*t+i)+.015*math.sin(2.3*f*t+2*i)), (1.3*math.sin(.9*f*t+i*1.7), 2.2*math.sin(.8*f*t+i*2.9), yaw), order='yxz')
    def update(self, t):
        S = self.S; dt = S.dt; B = self.base
        if t > 38. or not hasattr(self, '_once'):
            self._once = 1; fr = (t-mo.F0)*mo.FPS; f1 = fr+dt*mo.FPS
            for g in self.fam:
                a, b = [min(max(q, 0.), g['n']-1.001) for q in (fr, f1)]; i = int(a); j = min(int(b), g['n']-2); x0, x1 = g['get'](i), g['get'](i+1); xa = x0+(x1-x0)*(a-i); y0, y1 = (x0, x1) if j == i else (g['get'](j), g['get'](j+1)); xb = y0+(y1-y0)*(b-j)
                for id, T, u, w in zip(g['ids'], g['T'], g['c'], g['c'][1:]): S.deform(id, xa[u:w], xb[u:w], lume.smooth_normals(xa[u:w], T))
                S.move(g['hh'], B @ self._at(g['MH'], a), B @ self._at(g['MH'], b))
            for i, h in self.rh.items(): S.move(h, B @ self._at(self.rM[:, i], fr), B @ self._at(self.rM[:, i], f1))
        for n, l in self.loops.items():
            K = len(l['MH']); a, b = t*l['fps'], (t+dt)*l['fps']
            for id, T, X in zip(l['ids'], l['T'], l['X']): x = self._at(X, a, True); S.deform(id, x, self._at(X, b, True), lume.smooth_normals(x, T))
            l['now'] = self._at(l['MH'], a, True), self._at(l['MH'], b, True)
        off = .35*mo.ROW       # the loop was recorded from 35 % on
        for b in self.boats:
            M0, M1 = self.boat(b, t), self.boat(b, t+dt); S.move(b['id'], M0, M1)
            for n, M, hs, oars in b['mv']:
                h0, h1 = self.loops[n]['now']; S.move(hs[0], M0 @ M, M1 @ M); S.move(hs[1], M0 @ M @ h0, M1 @ M @ h1)
                for o, s in zip(oars, (1, -1)): S.move(o, M0 @ M @ mo.oar_mat((t+off)/mo.ROW, s), M1 @ M @ mo.oar_mat((t+dt+off)/mo.ROW, s))
        for k in self.kites:
            sd = k['seed']; pose = lambda t: TRS(k['p']+A(1.1*math.sin(.7*t+sd), .4*math.sin(.5*t+sd), .7*math.sin(1.1*t+2*sd)), (-18+5*math.sin(1.7*t+sd), 14*math.sin(.9*t+sd)+(12 if sd else -14), 6*math.sin(.6*t))); M0, M1 = pose(t), pose(t+dt); S.move(k['id'], M0, M1); tp, T, n, w = k['tail']; q = np.linspace(0, 1, n)
            def tail(t, M): r = (M @ A(0, 0, -1.05, 1))[:3]; a = q*7.5; c = r+np.stack([-(a*.60)+.38*np.sin(a*1.6-4.2*t+sd)*q, a*.10+.2*np.sin(a*1.1-3*t), -a*.62+.30*np.sin(a*1.3-3.6*t+1+sd)*q], 1); u = np.stack([np.cos(a*1.9+2*t), .3+0*a, np.sin(a*1.9+2*t)], 1); u /= np.linalg.norm(u, axis=1, keepdims=True); return np.stack([c-u*w, c+u*w], 1).reshape(-1, 3).astype(np.float32)
            x = tail(t, M0); S.deform(tp, x, tail(t+dt, M1), lume.smooth_normals(x, T)); lp, lt = k['line']
            def line(M): e = M[:3, 3]; c = np.linspace(0, 1, 24)[:, None]; g = k['hand']*(1-c)+e*c; g[:, 2] -= (1.3*4*c*(1-c))[:, 0]; return tube(g, .005, 4)[0]
            x = line(M0); S.deform(lp, x, line(M1), lume.smooth_normals(x, lt))
        for h, xy, d, s in self.balls: f = lambda t: TRS((A(430., 800., 78.) if s == 1 and t < 38. else from_H(xy[0], xy[1], d))+A(.35*(t-44), 0, 1.2*math.sin(.25*t+s)), (0, 0, 20*s+1.2*t)); S.move(h, f(t), f(t+dt))
