"""The mug of cold coffee, and the black hole that opens in it. The disc itself is painted by disc_colour in lume.ispc (source kept in disc_colour.ispc)."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume')
import numpy as np, cv2, lume
from lume import *
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import hole_fx as FX, whirl as W
T = HERE+'/tex/'; sm, sm5 = L.sm, L.sm5; CX, CY = L.CUP['pos'][:2]; Z0 = L.CUP['coffee_z']; TAU = 2*np.pi
def _lut():
    k = np.linspace(0, 1, 256); c = np.stack([np.interp(k, [0, .10, .30, .60, 1], q) for q in ((.0100, .040, .17, .46, .82), (.0036, .0140, .078, .285, .69), (.0013, .0042, .026, .135, .49))], 1)
    s = np.where(c < .0031, c*12.92, 1.055*c**(1/2.4)-.055); return np.c_[np.clip(s*255+.5, 0, 255), np.full(256, 255)].astype(np.uint8)
def level(t): return Z0-.034*float(sm(17.2, 20.6, t))                                      # the cup is drunk dry
def surface(r, t):
    """height of the coffee: lazy and flat, a whirl with a dip, then a thread is pulled up out of the middle"""
    d = .0125*float(sm(14.9, 16.7, t))*(1-float(sm(16.95, 17.6, t))); h = .024*float(sm(17.3, 18.2, t)); e = np.clip(1-r/W.RS, 0, 1)
    z = level(t)-d*(1/(1+(r/.0085)**2)-1/(1+(W.RS/.0085)**2))+.0020*d/.0125*(r/W.RS)**2+h*np.exp(-(r/.0050)**.85); return z+.0011*np.exp(-e*W.RS/.0009)
def _cup():
    """after: parts/studio/cup.py says where the cup is (cup(t) -> 4x4 of its foot) and where the saucer stands (SAUCER)"""
    import importlib.util as U
    try: sp = U.spec_from_file_location('studio_cup', os.path.join(HERE, '..', 'studio', 'cup.py')); m = U.module_from_spec(sp); sp.loader.exec_module(m); return m.cup, m.SAUCER
    except Exception: M = TRS(L.CUP2['pos']); return (lambda t: M), M
class Part:
    SCENES = ('room', 'world')
    def __init__(self, S, scene):
        self.S = S; self.room = R = scene == 'room'; q = '' if R else '_clean'; b = T+'body%s.png' % q
        m = {'body': S.mat('coffee_body', base=b, rough=1., rough_tex=T+'body_rough%s.png' % q, bump_tex=T+'body_bump.png', bump=.00022, spec=.55, nbump=.025, nbump_scale=900),
             'handle': S.mat('coffee_handle', base=T+'glaze.png', proj='box', tile=.07, rough=.18, rough_var=.07, noise_scale=40, vcol=True, nbump=.03, nbump_scale=700, spec=.55),
             'saucer': S.mat('coffee_saucer', base=T+'saucer%s.png' % q, rough=1., rough_tex=T+'saucer_rough%s.png' % q, bump_tex=T+'saucer_bump.png', bump=.00022, spec=.55, nbump=.025, nbump_scale=900),
             'spoon': S.mat('coffee_spoon', base=(.66, .60, .52), metal=1., rough=.30, rough_var=.08, noise_scale=60, vcol=R, bump_tex=T+'steel.png', bump=.00001),
             'crumb': S.mat('coffee_crumb', base=(.42, .24, .10), rough=.9, noise=.4, noise_scale=900)}
        a = S.load(HERE+'/mug.npz', m, 2); M = TRS((CX, CY, 0)); self.back = TRS((-CX, -CY, 0)); self.cup_at, sau = (None, M) if R else _cup(); self.hb = S.place(a['body'], M); S.place(a['saucer'], sau)
        az = math.radians(110); p = np.array([.0545*math.cos(math.radians(200)), .0545*math.sin(math.radians(200))])-.012*np.array([math.cos(az), math.sin(az)]); self.Ms = TRS((CX+p[0], CY+p[1], .0172), (6.5, 0, 20)); self.spoon = S.place(a['spoon'], self.Ms if R else sau@self.back@self.Ms)
        if R: S.place(a['crumbs'], M)
        # the coffee
        nr, na = 84, 168; self.r = r = W.RS*np.r_[0, np.linspace(.012, 1, nr-1)**np.linspace(1.25, 1., nr-1)]; an = np.linspace(0, TAU, na, endpoint=False); self.an = an; self.rr = np.repeat(r, na); self.aa = np.tile(an, nr); i = np.arange(nr*na).reshape(nr, na); j = np.roll(i, -1, 1); self.I = np.concatenate([np.stack([i[:-1], i[1:], j[1:]], -1).reshape(-1, 3), np.stack([i[:-1], j[1:], j[:-1]], -1).reshape(-1, 3)]).astype(np.uint32); self.nr, self.na = nr, na
        self.lut = _lut(); self.wm = cv2.getRotationMatrix2D((511.5, 511.5), 152, .60); self.ct = S.tex(self._cream(0. if R else 9.)); mc = S.mat('coffee_liquid', base_tex=self.ct, rough=.05, spec=.27, nbump=.012, nbump_scale=140); P, P1, N, UV = self._surf(0. if R else 45.); self.hl = S.place(S.proto(dict(P=P, P1=P1, I=self.I, N=N, UV=UV, mat=mc), 0), M); self.sp = S.last_parts[0]
        # bubbles along the wall
        g = np.random.default_rng(4); n = 30; ba = np.r_[g.normal(2.4, .22, 14), g.normal(-.6, .16, 8), g.uniform(0, TAU, 8)]; self.bs = g.uniform(.0004, .0013, n)*np.r_[np.ones(22), np.full(8, .7)]; br = W.RS-.0004-self.bs*g.uniform(.9, 2.2, n); self.bp = np.stack([CX+br*np.cos(ba), CY+br*np.sin(ba), np.full(n, Z0+.0001)], 1); self.bt = g.uniform(15.0, 16.2, n); bp, bi = icosphere(2); self.bub = S.scatter(S.proto(dict(P=bp, I=bi, N=bp, mat=S.mat('coffee_bubble', base=(.93, .87, .78), glass=1, thin=1, ior=1.33, rough=0))), self._bub(0.))
        if R: self._room(S)
        else: self._world(S)
    # ---- coffee
    def _bub(self, t): s = self.bs*np.clip((self.bt-t)*12, 1e-4, 1) if self.room else self.bs; M = np.zeros((len(s), 3, 4)); M[:, 0, 0] = M[:, 1, 1] = s; M[:, 2, 2] = s*.8; M[:, :, 3] = self.bp; return M
    def _cream(self, t):
        rd = lambda n: cv2.imread(T+'cream/'+n, 0)
        if t < W.T_WIND: x = max(t, 0.)/W.T_WIND*(W.N_DRIFT-1); i = min(int(x), W.N_DRIFT-2); f = x-i; c = cv2.addWeighted(rd('a_%03d.jpg' % i), 1-f, rd('a_%03d.jpg' % (i+1)), f, 0)
        else: c = rd('b_%03d.jpg' % min(int((t-W.T_WIND)*30+.01), W.N_WIND-1))
        c = np.maximum(c, cv2.warpAffine(c, self.wm, (1024, 1024), flags=cv2.INTER_AREA))                                       # a second, smaller plume nearer the middle
        s = cv2.GaussianBlur(cv2.resize(c, (128, 128), interpolation=cv2.INTER_AREA), (0, 0), 5); s = cv2.resize(s, (1024, 1024), interpolation=cv2.INTER_LINEAR); return self.lut[cv2.addWeighted(c, .92, s, .42, 0)]                       # the cloud of cream that hangs below the threads
    def _surf(self, t):
        dt = self.S.dt; r, a = self.rr, self.aa; ph = W.phi0(t); w = W.omega(r, t-W.T_WIND)+.21 if t < 17.6 else 9./(1+(r/.012)**2)
        if t > W.T_WIND+(W.N_WIND-1)/30.: ph += 5.*(t-W.T_WIND-(W.N_WIND-1)/30.)
        if not self.room: w = 0*r; ph = .6
        z0 = surface(self.r, t if self.room else 0.); z1 = surface(self.r, t+dt if self.room else 0.); z0, z1 = np.repeat(z0, self.na), np.repeat(z1, self.na); x, y = r*np.cos(a), r*np.sin(a); a1 = a+w*dt; P = np.stack([x, y, z0], 1); c, s = math.cos(ph), math.sin(ph); UV = np.stack([(x*c+y*s)/(2*W.RS)+.5, (-x*s+y*c)/(2*W.RS)+.5], 1); g = np.repeat(np.gradient(surface(self.r, t if self.room else 0.), self.r), self.na); N = np.stack([-g*np.cos(a), -g*np.sin(a), np.ones_like(g)], 1); N[:self.na] = (0, 0, 1); N /= np.linalg.norm(N, axis=1, keepdims=True); return P, np.stack([r*np.cos(a1), r*np.sin(a1), z1], 1), N, UV
    # ---- before: hole, rope, lights
    def _room(self, S):
        self.n = 130; path = np.stack([np.zeros(self.n), np.zeros(self.n), np.linspace(0, .2, self.n)], 1); P, I, UV = tube(path, .002, 14); self.rI = I; self.rt = S.tex(np.zeros((512, 64, 3), np.uint8)); self.re = S.tex(np.zeros((512, 64, 3), np.uint8)); m = S.mat('coffee_rope', base_tex=self.rt, rough=.10, spec=.35, emit=(9., 4.2, .9), emit_tex=self.re); self.rope = S.place(S.proto(dict(P=P, P1=P.copy(), I=I, N='smooth', UV=UV, mat=m), 0)); self.rp = S.last_parts[0]; S.show(self.rope, False)
        yy, xx = np.meshgrid(1-(np.arange(512)+.5)/512, (np.arange(64)+.5)/64, indexing='ij'); self.tv, self.tu = yy.astype(np.float32), xx.astype(np.float32)
        g = np.random.default_rng(8); n = 90; self.dn = n; self.dphase, self.dper, self.dsz, self.dst = g.random(n), g.uniform(1.1, 2.0, n), .0005+.0016*g.random(n)**2.5, g.uniform(17.8, 18.8, n); d = g.normal(size=(n, 3)); self.dd = d/np.linalg.norm(d, axis=1, keepdims=True)*g.uniform(.25, 1., (n, 1)); sp, si = icosphere(2); z = np.repeat(np.eye(4)[None, :3]*1e-5, n, 0); mk = lambda m: S.scatter(S.proto(dict(P=sp, I=si, N=sp, mat=m)), z); self.d0 = mk(S.mat('coffee_drop', base=(.10, .042, .015), rough=.06, spec=.35)); self.d1 = mk(S.mat('coffee_spark', base=(.2, .08, .02), rough=.2, emit=(8., 3.4, .6)))
        self.li = [S.sphere_light((CX, CY, Z0+.01*k), .003, (0, 0, 0), visible=False) for k in range(5)]
        # a plain glowing ring that only reflections and bounced light can see: camera rays see the real disc instead
        rr = np.array([.33, .42, .6, .8, 1.]); an = np.linspace(0, TAU, 65); P = np.array([[r*math.cos(a), r*math.sin(a), 0] for r in rr for a in an]); C = np.repeat(np.array([[1, .95, .85], [.95, .75, .45], [.75, .45, .18], [.45, .2, .06], [0, 0, 0]]), 65, 0); i = np.arange(5*65).reshape(5, 65); I = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)]); self.rm = S.mat('coffee_ring', base=(0, 0, 0), spec=0., emit=(0, 0, 0), vcol_emit=True); self.ring = S.place(S.proto(dict(P=P, I=I, C=C, mat=self.rm, mask=2))); S.show(self.ring, False)
    def _path(self, t, s, off=None):
        """where the thread of coffee is, s 0 (cup) .. 1 (outer part of the disc)"""
        c, _ = L.hole(t); x, y, n = FX.frame(t); _, _, ro = FX.radii(t); B = np.array([CX, CY, surface(np.zeros(1), t)[0]-.002]); g = .05+.95*float(sm(17.4, 18.35, t)); s = s*g; h = 1-(1-s)**1.9; R = .74*ro*s**1.7; f = 1.7*(t-17.)+.6+4.6*s; w = .0035*s*(1-s)*4; p = B+(c-B)*h[:, None]+(R*np.cos(f)+w*np.sin(23*s-9*t))[:, None]*x+(R*np.sin(f)+w*np.cos(19*s-8*t))[:, None]*y
        return p, s
    def _rope(self, t):
        u = np.linspace(0, 1, self.n); p, s = self._path(t, u); r = (.0042*(1-s)**2.2+.0014+.0010*s)*(1+.34*fbm(np.stack([s*11-4.2*t, 0*s, 0*s+2], 1), 2))*np.clip((1-u)/.10, .02, 1)**.6*float(sm(17.3, 17.8, t)+1e-3); return tube(p, r, 14)[0]
    def _drops(self, t, t1):
        def at(t): s = ((t/self.dper+self.dphase) % 1.); p, _ = self._path(t, s); return p+self.dd*(.004+.030*s)[:, None], s
        p, s = at(t); q, s1 = at(t1); w = s1 < s; q[w] = p[w]; k = self.dsz*np.sin(np.pi*np.clip(s, 0, 1))**.5*(t > self.dst)
        def M(p, k): m = np.zeros((self.dn, 3, 4)); m[:, 0, 0] = m[:, 1, 1] = m[:, 2, 2] = np.maximum(k, 1e-6); m[:, :, 3] = p; return m
        hot = s > .52; return M(p, k*~hot), M(q, k*~hot), M(p, k*hot), M(q, k*hot)
    def hole(self, t): return FX.hole(t)
    # ---- after: steam
    def _world(self, S):
        nx, nz = 13, 56; self.sg = (nx, nz); u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, nz)); self.su, self.sv = u.ravel(), v.ravel(); P, I, UV = grid(nx, nz); C = (np.sin(np.pi*self.su)**1.6*sm(0, .10, self.sv)*(1-self.sv)**1.25)[:, None]*np.ones((1, 3)); x, y = np.meshgrid(np.arange(256)/256, np.arange(512)/512); f = lambda a, b, s: fbm(np.stack([np.cos(y*TAU)*b, np.sin(y*TAU)*b, x*a], -1), 5, seed=s); n = f(3.2, 1.0, 3)+.5*f(6, 1.6, 7); w = np.clip(.42+.85*n, 0, 1)**1.8+.6*np.clip(1-np.abs(n)*4.5, 0, 1)**2*.5; t_ = S.tex(np.repeat((np.clip(w, 0, 1)*255).astype(np.uint8)[..., None], 3, 2), srgb=False); m = S.mat('coffee_steam', base=(1, 1, 1), glass=1, thin=1, ior=1.0, rough=0, emit=(1.15, .95, .72), emit_tex=t_, vcol_emit=True); self.st = []
        for k in range(3): h = S.place(S.proto(dict(P=P, P1=P.copy(), I=I, N='smooth', UV=UV, C=C, mat=m), 0)); self.st.append((h, S.last_parts[0])); S.show(h, False)
    def _steam(self, k, t):
        u, v = self.su-.5, self.sv; h = (.17, .13, .15)[k]; w = (.024, .020, .017)[k]*(.75+1.5*v); n = lambda s: fbm(np.stack([v*1.7-.42*t+k*7, 0*v+s, 0*v+.12*t], 1), 2); sw = v**1.2*.034; tw = 1.9*n(9.)*v+(k-1)*.6; x = CX+(k-1)*.011+sw*n(1.)+u*w*2*np.cos(tw); y = CY+(k-1)*.006+sw*.6*n(5.)+u*w*2*np.sin(tw); return np.stack([x, y, Z0+.002+h*v], 1).astype(np.float32)
    def _follow(self, P, t):
        """the steam belongs to the cup of a moment ago, the higher the longer ago"""
        u = np.linspace(0, 1, 9); O = np.array([self.cup_at(t-.55*x)[:3, 3] for x in u])-[CX, CY, 0]; return (P+np.stack([np.interp(self.sv, u, O[:, i]) for i in range(3)], 1)).astype(np.float32)
    # ---- every frame
    def update(self, t):
        S = self.S; dt = S.dt
        if not self.room:
            A, B = self.cup_at(t), self.cup_at(t+dt); S.move(self.hb, A, B); S.move(self.hl, A, B); b = np.zeros((len(self.bs), 4, 4)); b[:, :3] = self._bub(t); b[:, 3, 3] = 1; S.move(self.bub, (A@self.back@b)[:, :3], (B@self.back@b)[:, :3])
            on = t > 53.; f = float(sm(53., 54.8, t))
            if on: S.mat_update('coffee_steam', emit=(1.15*f, 1.05*f, .95*f))
            for k, (h, p) in enumerate(self.st):
                S.show(h, on)
                if on: S.deform(p, self._follow(self._steam(k, t), t), self._follow(self._steam(k, t+dt), t+dt), UV=np.stack([self.su*.5+.31*k, self.sv*.8-.17*t*(1+.15*k)+.37*k], 1), N=None)
            return
        S.tex_update(self.ct, self._cream(t)); P, P1, N, UV = self._surf(t); S.deform(self.sp, P, P1, N, UV=UV); S.move(self.bub, self._bub(t)); S.move(self.spoon, L.swirl(self.Ms, t, 77, .35), L.swirl(self.Ms, t+dt, 77, .35))
        on = 17.35 < t < 21.45; S.show(self.rope, on)
        if on:
            P = self._rope(t); S.deform(self.rp, P, self._rope(t+dt), smooth_normals(P, self.rI)); g = .05+.95*float(sm(17.4, 18.35, t)); s = self.tv*g; a = TAU*self.tu; n = fbm(np.stack([np.cos(a)*.8, np.sin(a)*.8, s*16-3.2*t], -1), 3); k = sm(-.10, .55, np.sin(2*a+TAU*(s*7-1.6*t))*.6+1.1*n); S.tex_update(self.rt, self.lut[(k*215).astype(np.uint8)]); e = sm(.30, .92, s)*float(sm(17.4, 18.4, t))*(.25+.75*k); S.tex_update(self.re, np.repeat((np.clip(e, 0, 1)*255).astype(np.uint8)[..., None], 3, 2))
        a, b, c, d = self._drops(t, t+dt) if on else [np.repeat(np.eye(4)[None, :3]*1e-6, self.dn, 0)]*4; S.move(self.d0, a, b); S.move(self.d1, c, d)
        # light: five small suns that ride on the disc
        c, rs = L.hole(t); _, rin, ro = FX.radii(t); x, y, n = FX.frame(t); up = .3*rs; K = (.009*float(sm(16.0, 16.9, t))+.62*float(sm(17.2, 19.4, t)))*(1-float(sm(20.85, 21.2, t))); r = max(float(np.clip(.05*ro, .0016, .014)), .26*ro*(1-float(sm(17.3, 18.0, t)))); col = np.array([1., .60+.08*FX.heat(t), .27+.06*FX.heat(t)])*K/(5*math.pi*r*r)
        for k, i in enumerate(self.li): f = TAU*k/5+.5*t; S.sphere_light(c+.66*ro*(math.cos(f)*x+math.sin(f)*y)+n*up, r, col, visible=False, idx=i)
        on = 17.3 < t < 21.4; S.show(self.ring, on, 2)
        if on: M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x*ro, y*ro, n*ro, c; S.move(self.ring, M); e = 2.6*float(sm(17.3, 19., t))*FX.fade(t); S.mat_update(self.rm, emit=(e, e*.62, e*.30))
