"""SKY PLAZA: round deck tied to tower 1, three landing pads, trees, benches, people and robots. Passed at T_PLAZA, seen small from the desk."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math, importlib.util; sys.path[:0] = [p for p in (ROOT+'/lume', ROOT) if p not in sys.path]
import numpy as np, lume; from lume import *; from film import layout as L, kit; from parts.robot import robot as RB
HERE = os.path.dirname(os.path.abspath(__file__)); UPP = os.path.dirname(HERE)
def ring(r0, r1, z0, z1, n=96): return lathe([(r0, z0), (r1, z0), (r1, z1), (r0, z1), (r0, z0)], n)
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; m = lambda n, **k: S.mat('plaza_'+n, **k); C = np.array(L.PLAZA['pos'], float); R = L.PLAZA['r']; W = TRS(C)
        M = dict(stone=m('stone', base='#cfc9bd', rough=.6, noise=.10, noise_scale=.8, nbump=.03, nbump_scale=30, coat=.15, coat_rough=.25), white=m('white', base=(.78, .77, .74), rough=.34, coat=.3, noise=.04, rough_var=.1), graph=m('graph', base='#34383d', rough=.5, noise=.12, noise_scale=1.5), wood=m('wood', base='#b07c4a', rough=.55, noise=.22, noise_scale=6),
                 pad=m('pad', base='#3b4046', rough=.7, noise=.2, noise_scale=1.2, nbump=.05, nbump_scale=60), mark=m('mark', base='#f2b01e', rough=.5), line=m('line', base=(.8, .8, .8), emit=(1.2, 7., 6.2)), lamp=m('lamp', base=(.8, .8, .8), emit=(6, 5.4, 4.4)), glass=m('glass', base=(.95, .98, .97), glass=1, thin=1, ior=1.5), steel=m('steel', base=(.62, .63, .64), metal=1, rough=.3),
                 grass=m('grass', base='#4e7a2c', rough=.8, trans=.3, noise=.5, noise_scale=3), soil=m('soil', base='#43331f', rough=.95), bark=m('bark', base='#6a5a45', rough=.9), leaf=m('leaf', base=(1, 1, 1), vcol=True, rough=.55, trans=.45, val_var=.2, hue_var=.05), concb=m('concb', base='#c8c3b8', rough=.7))
        B = kit.Bag(); add = lambda mt, g, X=None: B.add(mt, (g[0], g[1], smooth_normals(g[0], g[1]) if len(g) > 3 else None), X)
        # deck: paving rings with joints, sculpted belly with ribs
        for a, b in ((0, 3.4), (3.44, 7.4), (7.44, 11.2), (11.24, R-.5)): add('stone', lathe([(max(a, .01), -.05), (max(a, .01), 0), (b, 0), (b, -.05)], 120))
        add('white', lathe([(R-.5, -.06), (R-.5, .10), (R-.44, .14), (R, .14), (R+.06, .06), (R+.02, -.55), (R-1.6, -1.0), (8.5, -2.1), (4.2, -4.6), (2.6, -8.0), (.01, -8.2)], 120)); add('line', ring(R+.055, R+.09, -.18, -.10, 120)); add('graph', lathe([(.01, -.06), (R-.45, -.06)], 90))
        for i in range(24): a = i*math.tau/24; q = kit.bbox((.09, 3.4, .28), .05); add('white', q, TRS((math.cos(a)*10.6, math.sin(a)*10.6, -1.62), (0, 0, math.degrees(a)-90)) @ TRS(r=(18, 0, 0)))
        for i in range(12): add('lamp', kit.bbox((.35, .08, .02), .0), TRS((math.cos(i*math.tau/12+.13)*12.8, math.sin(i*math.tau/12+.13)*12.8, -.93), (8, 0, math.degrees(i*math.tau/12)+.13*57-90)))
        # column to the ground, forked
        for a in (90, 210, 330): p = np.array([(0, 0, -7.), (math.cos(math.radians(a))*2.2, math.sin(math.radians(a))*2.2, -22), (math.cos(math.radians(a))*5.5, math.sin(math.radians(a))*5.5, -53.1)]); t = np.linspace(0, 1, 14)[:, None]; add('white', tube((1-t)**2*p[0]+2*t*(1-t)*p[1]+t*t*p[2], np.linspace(1.25, .8, 14), 18))
        # rail: glass panes, steel posts, timber hand rail, open towards the tower
        ta = math.atan2(L.TOWERS2[1][1]-C[1], L.TOWERS2[1][0]-C[0]); k = 64
        for i in range(k):
            a = i*math.tau/k; da = (a-ta+math.pi) % math.tau-math.pi
            if abs(da) < .17: continue
            X = TRS((math.cos(a)*(R-.22), math.sin(a)*(R-.22), 0), (0, 0, math.degrees(a)-90)); add('steel', kit.bbox((.025, .035, .52), .01), X @ TRS((.72, 0, .62))); add('glass', kit.bbox((.67, .006, .42), 0), X @ TRS((0, 0, .64))); add('wood', kit.bbox((.735, .05, .028), .015), X @ TRS((0, 0, 1.15)))
        # pads
        self.pads = [(-5., -3.), (4.6, 6.6), (6.2, -5.6)]
        for x, y in self.pads:
            X = TRS((x, y, 0)); add('white', lathe([(4.5, 0), (4.5, .24), (4.42, .30), (4.2, .32), (4.2, .30)], 80), X); add('pad', lathe([(.01, .325), (4.2, .325), (4.2, .2)], 80), X); add('line', ring(4.22, 4.34, .31, .335, 80), X); add('mark', ring(2.9, 3.1, .32, .333, 72), X)
            for s in (-1, 1): add('mark', kit.bbox((.11, 1.05, .006), 0), X @ TRS((s*.62, 0, .331)))
            add('mark', kit.bbox((.55, .11, .006), 0), X @ TRS((0, 0, .331)))
            for i in range(8): a = i*math.tau/8; add('lamp', kit.bbox((.09, .09, .06), .02), X @ TRS((math.cos(a)*4.36, math.sin(a)*4.36, .37)))
        # planters, benches, a small pavilion with a glass roof
        self.tr = [(-2.5, 9.6), (-9.4, 5.6), (11.4, 1.6), (.8, -11.2), (-11.6, -1.0), (1.2, 1.2)]
        for i, (x, y) in enumerate(self.tr): X = TRS((x, y, 0), (0, 0, 40*i)); add('white', kit.bbox((1.25, 1.25, .28), .12), X @ TRS((0, 0, .28))); add('soil', kit.bbox((1.12, 1.12, .02), 0), X @ TRS((0, 0, .555))); add('wood', kit.bbox((1.25, .24, .03), .02), X @ TRS((0, -1.52, .45))); add('steel', kit.bbox((1.1, .04, .21), .01), X @ TRS((0, -1.52, .21)))
        r = np.random.default_rng(4); P = []; T = []
        for x, y in self.tr:
            for j in range(260): a = r.uniform(0, math.tau); p = np.array([x, y, .56])+[*r.uniform(-1., 1., 2), 0]; h = r.uniform(.15, .42); w = np.array([math.cos(a), math.sin(a), 0])*.012; k = 3*len(P); P.append([p-w, p+w, p+[r.normal(0, .08), r.normal(0, .08), h]]); T.append([k, k+1, k+2])
        add('grass', (np.array(P).reshape(-1, 3), np.array(T)))
        for x, y in ((-8.2, 9.2), (9.4, 9.4)): X = TRS((x, y, 0), (0, 0, math.degrees(math.atan2(y, x))-90)); add('white', kit.bbox((2.6, 1.2, .10), .08), X @ TRS((0, 0, 2.85))); add('wood', kit.bbox((2.5, 1.1, .03), .01), X @ TRS((0, 0, 2.73))); add('lamp', kit.bbox((2.0, .06, .012), 0), X @ TRS((0, 0, 2.695))); [add('steel', kit.bbox((.05, .05, 1.38), .01), X @ TRS((s*2.3, .8, 1.38))) for s in (-1, 1)]; add('glass', kit.bbox((2.3, .01, 1.1), 0), X @ TRS((0, .8, 1.25))); add('graph', kit.bbox((.6, .05, .42), .02), X @ TRS((-1.2, .74, 1.6)))
        S.place(S.proto(B.parts(M), 2), W); T = S.load(UPP+'/roads/roads.npz', {**M, '*': M['white']}, only=('m_tree0', 'm_tree1', 'm_tree3')); ks = list(T)
        for i, (x, y) in enumerate(self.tr): S.place(T[ks[i % 3]], W @ TRS((x, y, .5), (0, 0, 67*i), .42+.05*(i % 3)))
        # people and robots, turned mostly to the flight path (-x)
        sp = importlib.util.spec_from_file_location('plaza_people', UPP+'/people/people.py'); PL = importlib.util.module_from_spec(sp); sp.loader.exec_module(PL); X = PL.People(S); self.w = []
        for n, x, y, a in (('talk_a', -8.6, 2.2, 60), ('talk_b', -9.6, 2.9, 235), ('talk_c', -.4, 5.0, 100), ('bench_man', -2.5+.98, 9.6-1.16, 40+180-180), ('child', -6.2, -9.2, 120)): X.add(n, W @ TRS((x, y, 0), (0, 0, a)))
        for n, x, y, a in (('walk_woman', -4.6, 6.4, 150), ('walk_man', -1.5, -9.0, 65), ('walk_elder', -10.6, -5.0, 20)): self.w.append((X.walker(n), x, y, a))
        R = RB.Robot(S, 'studio', 1); self.rb = [(R.add(W @ TRS((x, y, 0), (0, 0, a)), RB.POSES[p]), x, y, a, p) for x, y, a, p in ((-7.3, -8.7, 285, 'relaxed'), (1.0, 5.6, 280, 'tablet'), (-9.2, -7.4, 100, 'wave'), (-3.4, 3.2, 30, 'carry'))]; self.R = R; self.W = W
        self.update(48.)
    def update(self, t):
        d = self.S.dt; u = min(max(t, 40.), 50.)
        for w, x, y, a in self.w:
            M = lambda q: self.W @ TRS((x, y, 0), (0, 0, a)) @ TRS((0, w.speed*(q-47.5), 0)); w.set(u, M(u), M(u+d)) if u < 49.9 else w.set(u, M(u), None)
        h, x, y, a, p = self.rb[3]; q = lambda s: self.W @ TRS((x, y, 0), (0, 0, a)) @ TRS((0, self.R.STRIDE*.8*(s-47.5), 0)); k = lambda s: RB.walk((.8*s) % 1.); h.set(q(u), k(u), q(u+d), k(u+d))
