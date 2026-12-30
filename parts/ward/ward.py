"""THE HOSPITAL WHERE CANCER IS CURED. A glass hall high over the city, 43.2 to 47.3 s. Still meshes: build_ward.py, letters: build_text.py, textures: build_tex.py, hall frame: geo.py.
Moments: number on the screen reaches 0 at T_ZERO, CURED lights up on the end wall when the bell rings (L.T_BELL)."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math, importlib.util; sys.path[:0] = [p for p in (ROOT+'/lume', ROOT) if p not in sys.path]
import numpy as np, cv2, lume; from lume import *; from film import layout as L; from parts.robot import robot as RB
HERE = os.path.dirname(os.path.abspath(__file__)); TX = HERE+'/tex/'
def _mod(n, f): sp = importlib.util.spec_from_file_location(n, f); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
G = _mod('ward_geo', HERE+'/geo.py'); H = G.H
T_COUNT, T_ZERO = 42.4, 44.3; N0 = 4102338
def number(t):
    if t >= T_ZERO: return 0
    k = max((t-T_COUNT)/(T_ZERO-T_COUNT), 0.); return max(int(round(N0*(1-k)**1.5)), 1)
def aim(a, b, side):
    """frame at a with z towards b and y near `side`"""
    z = b-a; z = z/np.linalg.norm(z); y = side-z*(side @ z); y /= np.linalg.norm(y); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = np.cross(y, z), y, z, a; return M
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; m = lambda n, **k: S.mat('ward_'+n, **k); W = (1, 1, 1)
        wd = dict(base=W, base_tex=TX+'wood.png', bump_tex=TX+'wood_b.png', bump=.0002, rough=.42, coat=.15, coat_rough=.25, rough_var=.08)
        self.m = M = dict(floor=m('floor', base=W, base_tex=TX+'floor.png', rough_tex=TX+'floor_r.png', rough=.62, bump_tex=TX+'floor_b.png', bump=.0004, coat=.35, coat_rough=.12, noise=.05, noise_scale=.6),
            wood=m('wood', **wd), woodb=m('woodb', **wd, proj='box', tile=1.1), white=m('white', base=(.74, .73, .70), rough=.36, coat=.25, coat_rough=.15, rough_var=.10, noise=.03, noise_scale=1.5), cream=m('cream', base=(.76, .71, .62), rough=.62, noise=.03, noise_scale=2., nbump=.012, nbump_scale=90),
            glass=m('glass', base=(.965, .985, .98), glass=1, thin=1, ior=1.52, rough=0.), graph=m('graph', base='#33373b', rough=.42, rough_var=.1, metal=.3), dark=m('dark', base='#1b1d1f', rough=.6), steel=m('steel', base=(.70, .70, .69), metal=1, rough=.28, rough_var=.12), brass=m('brass', base=(.86, .56, .20), metal=1, rough=.17, rough_var=.10, noise=.05, noise_scale=25),
            lamp=m('lamp', base=(.8, .8, .8), emit=(3.4, 3.1, 2.7)), lampw=m('lampw', base=(.8, .8, .8), emit=(3.4, 3.1, 2.7)), teal=m('teal', base='#1f8a83', rough=.4), teal_l=m('teal_l', base='#1f8a83', rough=.4, emit=(.25, 2.6, 2.1)), ringl=m('ringl', base=(.5, .6, .6), emit=(1.2, 7.5, 6.6)), gloss=m('gloss', base=(.012, .014, .017), rough=.12, coat=1., coat_rough=.04),
            green=m('green', base='#0c5a45', rough=.38, coat=.3, noise=.03), letter=m('letter', base=(.85, .85, .83), rough=.4, emit=(2.6, 2.6, 2.5)), ink=m('ink', base='#1d2f3a', rough=.45), cured=m('cured', base=(.66, .68, .62), rough=.35), soil=m('soil', base='#3d3022', rough=.95, noise=.3, noise_scale=30), solar=m('solar', base='#0e1a2e', rough=.15, coat=1.),
            pad=m('pad', base='#7fb3ae', rough=.62, nbump=.03, nbump_scale=400), padt=m('padt', base='#c98a5b', rough=.8, sheen=.3, nbump=.08, nbump_scale=300), linenw=m('linenw', base=(.80, .79, .75), rough=.9, trans=.05, sheen=.3, nbump=.05, nbump_scale=350), blanket=m('blanket', base='#d9a05a', rough=.95, sheen=.5, nbump=.16, nbump_scale=160, noise=.08, noise_scale=14), rubber=m('rubber', base='#2b2c2e', rough=.8), curtain=m('curtain', base=(.80, .76, .67), rough=.9, trans=.5, nbump=.05, nbump_scale=250),
            bag=m('bag', base=(.86, .90, .90), rough=.12, trans=.6), tubing=m('tubing', base=(.72, .76, .77), rough=.2, trans=.4), waterg=m('waterg', base=(.80, .88, .88), rough=.06, trans=.5), vase=m('vase', base='#e9e4d8', rough=.25, coat=.6), bark=m('bark', base='#7a6247', rough=.9, noise=.2, noise_scale=40), leaf=m('leaf', base=W, vcol=True, rough=.38, trans=.42, val_var=.08, coat=.15), stem=m('stem', base='#5c7f38', rough=.5), petal=m('petal', base=W, vcol=True, rough=.6, trans=.5), cord=m('cord', base='#b8402e', rough=.85, nbump=.2, nbump_scale=300),
            vitals=m('vitals', base=(.01, .01, .012), rough=.15, emit_tex=TX+'vitals.png', emit=(3., 3., 3.)))
        self.a, self.b = [cv2.imread(TX+f)[..., ::-1].copy() for f in ('scr_count.png', 'scr_cured.png')]; z = np.load(TX+'digits.npz'); self.dg = {('/' if k == 'dc' else k[1:]): z[k].astype(np.float32)[..., None]/255 for k in z.files}; tu = cv2.imread(TX+'tumour.png')[..., ::-1].astype(np.float32)/255; self.tu = tu; self.txy = np.load(TX+'body_xy.npy')
        self.tex = S.tex(self.screen(43.)); M['screen'] = m('screen', base=(.012, .013, .015), rough=.18, spec=.4, emit_tex=self.tex, emit=(3.6, 3.6, 3.6)); self.ks = None
        self.p = p = S.load(HERE+'/ward.npz', M, quality=2); pl = lambda n, X=np.eye(4), **k: S.place(p[n], H @ X, **k)
        pl('cured', TRS((0, 0, 3.40*.24), s=(1, 1, .76)))
        for n in ('hall', 'below', 'table', 'screen', 'scrface', 'bed', 'board'): pl(n)
        # ---- plants, curtains, furniture
        for n, x, y, a in (('plant0', 5.3, 4.9, 0), ('plant1', -5.4, 6.9, 180), ('plant1', 5.4, 11.4, 0), ('plant0', -5.5, 25.0+3.3, 0), ('plant1', 5.4, 27.2, 180), ('plant0', 5.3, 32.6, 0)): pl(n, TRS((x, y, 0), (0, 0, a)))
        for n, x, y, a in (('bench', 5.2, 8.1, 0), ('bench', 5.2, 29.9, 0), ('panel', -3.95, 16.95, 6), ('mon', -5.25, 14.7, 24), ('mon', 5.0, 22.5, -30)): pl(n, TRS((x, y, 0), (0, 0, a)))
        pl('monface', TRS((-5.25, 14.7, 0), (0, 0, 24))); pl('monface', TRS((5.0, 22.5, 0), (0, 0, -30))); pl('iv', G.PSIT @ TRS((-.72, -1.12, 0), (0, 0, 40))); pl('flowers', G.PSIT @ TRS((-1.08, -.60, .703), s=1.15)); pl('flowers', TRS((5.2, 29.2, .50), (0, 0, 80), 1.2))
        for s, i, k in ((-1, 1, 1), (-1, 3, 0), (-1, 4, 0), (-1, 5, 1), (-1, 7, 0), (-1, 10, 1), (-1, 11, 0), (1, 1, 0), (1, 3, 1), (1, 5, 0), (1, 7, 0), (1, 8, 1), (1, 10, 0)): pl('curtain%d' % k, TRS((s*5.93, G.RIBS[i]+(.62 if k else -.5), .03), (0, 0, 0 if s > 0 else 180)))
        r = np.random.default_rng(3); n = 420; q = np.c_[r.uniform(-2.9, 2.9, n), r.uniform(1.9, G.LEN-1.9, n), np.full(n, 5.3)]; q[:n//2, 0] = np.where(q[:n//2, 0] > 0, 1, -1)*r.uniform(1.6, 2.95, n//2); Q = np.zeros((n, 4, 4)); Q[:, 3, 3] = 1; Q[:, :3] = scatter_mats(q, scale=r.uniform(.8, 1.7, n)); S.scatter(p['tuft'], H @ Q, tint=np.c_[r.uniform(.8, 1.2, (n, 1))*np.array([1, 1, .9]), r.random(n)])
        # ---- moving things
        self.ring = pl('ring', G.SCAN); self.arm = [[pl(n) for n in ('link1', 'link2', 'tool')] for _ in (0, 1)]; self.bell = pl('bell'); self.cord = [pl('cord'), pl('cord')]; self.knob = pl('knob')
        P, I, _ = grid(4, 3, (-.021, .021), (-.013, .013)); P = P.copy(); P[:, 2] = 9*P[:, 0]**2+3*P[:, 1]*P[:, 0]; self.nc = n = 70; col = np.array([lume.srgb(c) for c in ('#2aa39a', '#f2b632', '#ef6a4c', '#f4f1ea', '#58b368')]); self.cf = S.scatter(S.proto(dict(P=P, I=I, N='smooth', mat=m('confetti', base=W, rough=.6, trans=.35))), np.tile(np.eye(4)*1e-4, (n, 1, 1)), tint=np.c_[col[np.arange(n) % 5], r.random(n)])
        d = r.normal(size=(n, 3))*[1.0, .9, .55]+[.0, -1.25, .15]; self.cv = d*r.uniform(2.6, 5.2, (n, 1)); self.c0 = np.array([-3.1, 35.4, 4.15])+r.normal(size=(n, 3))*[.9, .05, .05]; self.cw = r.uniform(-1, 1, (n, 3))*700; self.ca = r.uniform(0, 360, (n, 3))
        # ---- people
        PL = _mod('ward_people', os.path.dirname(HERE)+'/people/people.py'); X = PL.People(S); PL.materials(S); keep = dict(S._mats); self.w = []
        S._mats['people_cotton_plum'] = S.mat('ward_shirt', **{**PL._C['cotton'], 'base': '#2d7c86'}); S._mats['people_skin'] = S.mat('ward_skin', **{**PL._defs()['skin'], 'base': (1.9, 1.65, 1.5)}); d2 = X.walker('doctor'); S._mats.update({k: keep[k] for k in ('people_cotton_plum', 'people_skin')})
        self.w += [(d2, H @ TRS((-2.42, 14.72, 0), (0, 0, 156)), (42., 45.), .3)]; add = lambda n, M_, a, b, ph=0.: self.w.append((X.walker(n), H @ M_, (a, b), ph))
        add('patient_sit', G.PSIT, 43., 45.7); add('nurse', TRS((2.95, 22.45, 0), (0, 0, 186)), 43., 45.9, .2); add('bell_girl', G.GIRL, 44., 47.2); self.girl = self.w[-1][0]; add('bell_mother', TRS((-3.12, 32.15, 0), (0, 0, 204)), 44., 47.2); add('bell_father', TRS((-4.02, 33.75, 0), (0, 0, 199)), 44., 47.2); add('doctor', TRS((-3.02, 34.25, 0), (0, 0, 190)), 44., 47.2, .6); self.kw = [None]*len(self.w)
        X.add('patient_lie', H @ G.SCAN @ TRS((0, 0, G.TAB_Z)))
        # ---- robots
        R = RB.Robot(S, 'studio', 0); po = RB.pose; k = RB.K; soft = dict(fingers=(10, 14, 9), thumb=(4, 0, 8, 8), spread=2)
        base = {**RB.POSES['relaxed']}; f = lambda q, **kw: {**q, **{n: v for n, v in po(**kw).items() if n in _keys(kw)}}
        cols = lambda x, y, z, c: np.array([[x[i], y[i], z[i], c[i]] for i in range(3)]+[[0, 0, 0, 1.]])
        A = TRS((.70, -.12, 0), (0, 0, 90)); self.MA = H @ G.SCAN @ A; pt = np.linalg.inv(A) @ [.215, -.36, 1.150, 1]; pa = f(base, nod=26, look=10, bend=10, **soft); pa = RB.reach(np.eye(4), pa, 'l', cols((0, 0, -1), (0, 1, 0), (1, 0, 0), pt), body=.5); self.pa = pa; self.pa1 = {**pa, 'nod': 22, 'look': 18}; self.ra = R.add(self.MA, pa)
        hd = (G.PSIT @ np.r_[PL.INFO('patient_sit')['hand'], 1])[:3]; th = -80.; dr = np.array([-math.sin(math.radians(th)), math.cos(math.radians(th)), 0]); bp = hd-dr*.50; B = TRS((bp[0], bp[1], 0), (0, 0, th)); self.MB = H @ B; ht = np.linalg.inv(B) @ np.r_[hd, 1]
        q = po(z=-.445, y=-.03, lean=3, bend=9, nod=-4, look=-4, r_shoulder=52, l_shoulder=58, r_out=10, l_out=10, elbow=58, r_fore=-60, l_fore=60, fingers=(16, 22, 14), thumb=(20, 0, 14, 12)); q = k._kneel(k.plant(q, (.13, -.30, 6), (-.13, .33, 8)), 'r'); T1 = cols((0, 0, -1), (0, 1, 0), (1, 0, 0), ht[:3]+[0, -.02, .000]); T2 = cols((0, 0, -1), (0, 1, 0), (1, 0, 0), ht[:3]+[-.03, -.06, .030])
        q = RB.reach(np.eye(4), q, 'r', T1, body=.3); q = RB.reach(np.eye(4), q, 'l', T2, body=0.); self.pb = q; self.pb1 = {**q, 'nod': 1, 'look': -7}; self.rb = R.add(self.MB, q)
        self.MC = H @ TRS((-4.92, 34.0, 0), (0, 0, 203)); c = f(base, nod=6, look=-8, fingers=(4, 6, 4), thumb=(2, 0, 5, 5), shoulder=40, elbow=80); t_ = lambda g: (cols((1, 0, 0), (0, .77, .64), (0, -.64, .77), (g, .33, 1.20)))
        def clap(g): return RB.reach(np.eye(4), RB.reach(np.eye(4), c, 'r', t_(g)), 'l', t_(-g))
        self.c0p, self.c1p = clap(-.030), clap(.085); self.rc = R.add(self.MC, self.c1p)
        self.update(46.)
    # ---------------------------------------------------------------- the big screen
    def screen(self, t):
        n = number(t)
        if n == 0:
            im = self.b; a = t-T_ZERO
            if a < .7: im = im.copy(); x, y = self.txy; cv2.circle(im, (int(x), int(y)), int(20+330*a), (int(70*(1-a/.7)), int(250*(1-a/.7)), int(130*(1-a/.7))), 9, cv2.LINE_AA)
            return im
        im = self.a.copy(); s = (n/N0)**.5*(1+.06*math.sin(t*9)); w = max(int(210*s), 8); g = cv2.resize(self.tu, (w, w), interpolation=cv2.INTER_AREA); x, y = int(self.txy[0]-w/2), int(self.txy[1]-w/2); q = im[y:y+w, x:x+w].astype(np.float32)/255; c, h, k = g[..., :1], g[..., 1:2], g[..., 2:3]; q = q*(1-.92*k)+c*np.array([1., .36, .10])+h*np.array([.62, .13, .02])*(1-k); im[y:y+w, x:x+w] = np.clip(q*255, 0, 255).astype(np.uint8)
        cv2.circle(im, (int(self.txy[0]), int(self.txy[1])), 118, (255, 214, 120), 3, cv2.LINE_AA); st = format(n, ',').replace(',', '/'); W = sum(self.dg[c].shape[1] for c in st); X = 1432-W; col = np.array([255., 206., 96.])
        for c in st: d = self.dg[c]; h_, w_ = d.shape[:2]; r = im[400:400+h_, X:X+w_]; r[:] = (r*(1-d)+col*d).astype(np.uint8); X += w_
        return im
    def bell_state(self, t):
        a = t-L.T_BELL; ang = 25*math.exp(-1.0*a)*math.sin(2*math.pi*1.7*a) if a > 0 else 0.; B = TRS(tuple(G.BELL), (0, ang, 0)); c = (B @ [0, 0, -.20, 1])[:3]; h = (G.GIRL @ np.r_[self.girl.hand(min(max(t, 44.), 47.2)), 1])[:3]; return B, c, h
    def confetti(self, t):
        a = t-L.T_BELL+.02; M = np.zeros((self.nc, 4, 4)); M[:, 3, 3] = 1
        if a <= 0: M[:, 0, 0] = M[:, 1, 1] = M[:, 2, 2] = 1e-4; M[:, :3, 3] = self.c0; return H @ M
        k = 2.6; p = self.c0+self.cv*(1-math.exp(-k*a))/k+np.array([0, 0, -1.])*(1.1*(a-(1-math.exp(-k*a))/k)); w = self.ca+self.cw*a
        for i in range(self.nc): M[i] = TRS(p[i], w[i])
        near = np.maximum(np.abs(p[:, 0])-.9, 0); M[:, :3, :3] *= np.where(near > 0, 1., 1e-3)[:, None, None]; return H @ M
    def update(self, t):
        S = self.S; d = S.dt; ts = float(np.clip(t, 41.5, 47.5)); k = (number(ts), round(ts, 4) if ts < T_ZERO+.7 else 0)
        if k != self.ks: S.tex_update(self.tex, self.screen(ts)); self.ks = k
        lit = float(L.sm(L.T_BELL+.02, L.T_BELL+.12, t)); S.mat_update(self.m['cured'], base=tuple(L.lerp((.66, .68, .62), (.03, .50, .16), lit)), emit=(.10*lit, 3.6*lit, .85*lit))
        # scanner
        def scan(u):
            y = .04+.16*float(L.sm(41.5, 45.5, u)); out = [H @ G.SCAN @ TRS((0, y, 0))]
            for i, s in enumerate((-1, 1)):
                b = np.array([s*.575, y-.02, 1.945]); q = u*1.5+i*2.1; w = np.array([s*.13+.05*math.sin(q), -.17+.07*math.sin(q*.8+1), 1.60+.03*math.sin(q*1.7)]); v = w-b; D = min(np.linalg.norm(v), .875); v = v/np.linalg.norm(v); w = b+v*D; a = (.46**2-.42**2+D*D)/(2*D); h = math.sqrt(max(.46**2-a*a, 0)); up = np.array([s*.35, 0, 1.]); up = up-v*(up @ v); up /= np.linalg.norm(up); e = b+v*a+up*h; n = np.cross(v, up); out += [H @ G.SCAN @ m for m in (aim(b, e, n), aim(e, w, n), aim(w, w+[0, 0, -1.], n))]
            return out
        for h, a, b in zip([self.ring]+self.arm[0]+self.arm[1], scan(t), scan(t+d)): S.move(h, a, b)
        # bell and cord
        def cord(u):
            B, c, h = self.bell_state(u); v = h-c; l = np.linalg.norm(v); M = aim(c, c-v, np.array([0, 1., 0])); M[:3, 2] *= l; h2 = TRS(tuple(h), s=(1, 1, .15)); return [H @ q for q in (B, M, h2, TRS(tuple(h-[0, 0, .15])))]
        for h, a, b in zip([self.bell]+self.cord+[self.knob], cord(t), cord(t+d)): S.move(h, a, b)
        S.move(self.cf, self.confetti(t), self.confetti(t+d))
        # people: only those we can see move
        for i, (w, M, (a, b), ph) in enumerate(self.w):
            u = float(np.clip(t, a, b))
            if u != self.kw[i]: w.set(u, M, None, ph); self.kw[i] = u
        # robots
        e = lambda u, f, p: .5+.5*math.sin(u*f+p); self.ra.set(self.MA, RB.blend(self.pa, self.pa1, e(t, 1.3, 0)), pose1=RB.blend(self.pa, self.pa1, e(t+d, 1.3, 0))); self.rb.set(self.MB, RB.blend(self.pb, self.pb1, e(t, 1.6, 1)), pose1=RB.blend(self.pb, self.pb1, e(t+d, 1.6, 1)))
        cl = lambda u: abs(math.sin(math.pi*3.1*(u-L.T_BELL)))**.8*float(L.sm(45.5, 45.9, u))+1-float(L.sm(45.5, 45.9, u)); self.rc.set(self.MC, RB.blend(self.c0p, self.c1p, cl(t)), pose1=RB.blend(self.c0p, self.c1p, cl(t+d)))
def _keys(kw):
    o = set()
    for n in kw: o |= {n, 'r_'+n, 'l_'+n} | ({s+f for s in ('r_', 'l_') for f in RB.K.FN} if n == 'fingers' else set())
    return o
