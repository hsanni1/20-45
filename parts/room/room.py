"""The rented room: walls, window, rain on the pane, and the rain letting go."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume')
import numpy as np, lume, math
from lume import *
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import drops as D
T = HERE+'/tex/'; YG = .5703; MORPH = (0., .2, .45, .7, .9); HZ, TA = 60., 16.8
class Part:
    SCENES = ('room',)
    def __init__(self, S, scene):
        self.S = S; m = lambda n, **k: S.mat('room_'+n, **k); tx = lambda n, **k: dict(base=T+n+'.png', rough=1., rough_tex=T+n+'_r.png', bump_tex=T+n+'_h.png', **k)
        w2 = lambda n, b: m(n, **tx(n, bump=b, spec=.45))
        M = dict(wallw=w2('wallw', .0022), wallside=w2('wallside', .0025), wallback=w2('wallback', .0025), ceil=w2('ceil', .003), floor=w2('floor', .0016), sill=m('sill', **tx('sill', bump=.0007, spec=.5)), strips=m('strips', **tx('strips', bump=.0011, spec=.5)), iron=m('iron', base=(.62, .60, .56), base_tex=T+'iron.png', rough=1., rough_tex=T+'iron_r.png', bump_tex=T+'iron_h.png', bump=.0022, proj='box', tile=.32))
        M['wallside2'] = M['wallside']; wood = dict(base=T+'oldwood.png', rough=.95, rough_tex=T+'oldwood_r.png', bump_tex=T+'oldwood_h.png', bump=.0006, proj='box', tile=.6)
        M.update(plaster=m('plaster', base=(.36, .31, .23), rough=.8, noise=.3, noise_scale=14, nbump=.08, nbump_scale=60), caulk=m('caulk', base=(.22, .20, .16), rough=.6, noise=.6, noise_scale=60, nbump=.15, nbump_scale=300), oldwood=m('oldwood', **wood), doorpaint=m('door', base=(.30, .27, .20), rough=.5, noise=.25, noise_scale=6, nbump=.05, nbump_scale=40, rough_var=.2),
            brass=m('brass', base=(.42, .30, .13), metal=1, rough=.42, noise=.5, noise_scale=50, rough_var=.25), rust=m('rust', base=(.20, .10, .05), metal=.4, rough=.7, noise=.5, noise_scale=300), knob=m('knob', base=(.16, .13, .10), rough=.45, noise=.3, noise_scale=60), coax=m('coax', base=(.40, .36, .27), rough=.5, noise=.3, noise_scale=25), white=m('white', base=(.48, .44, .34), rough=.42, noise=.2, noise_scale=30), black=m('black', base=(.018, .017, .016), rough=.45), grey=m('grey', base=(.10, .10, .10), rough=.5),
            fly=m('fly', base=(.012, .012, .014), rough=.35, nbump=.2, nbump_scale=900), flyblue=m('flyblue', base=(.03, .06, .12), metal=.7, rough=.3), flyeye=m('flyeye', base=(.09, .018, .010), rough=.3), wing=m('wing', base=(.35, .33, .28), rough=.3, trans=.6), flake=m('flake', base=(.45, .40, .29), rough=.6), dirt=m('dirt', base=(.09, .07, .05), rough=.9), dryleaf=m('dryleaf', base=(.20, .10, .035), rough=.7, noise=.5, noise_scale=120, trans=.2),
            curtain=m('curtain', base=T+'curtain.png', rough=.95, trans=.22, sheen=.2, nbump=.10, nbump_scale=900), sheet=m('sheet', base=(.46, .43, .37), rough=.9, nbump=.12, nbump_scale=16), blanket=m('blanket', base=T+'blanket.png', uv=(3, 3), rough=.95, sheen=.4, bump_tex=T+'blanket_h.png', bump=.002), coat=m('coat', base=(.035, .045, .040), rough=.95, sheen=.3, noise=.2, noise_scale=30), book=m('book', base=(1, 1, 1), vcol=True, rough=.7, noise=.2, noise_scale=40), calendar=m('calendar', base=T+'calendar.png', rough=.75), photo=m('photo', base=T+'photo.png', rough=.4, coat=1.),
            led=m('led', base=(.1, .01, .01), emit=(3., .12, .05)), leddead=m('leddead', base=(.05, .06, .05), rough=.3), doorlight=m('doorlight', base=(0, 0, 0), emit=(.55, .42, .20)), pane=m('pane', base=(.955, .975, .965), glass=1, thin=1, ior=1.5, rough=0))
        geo = load_asset(HERE+'/geo.npz')
        ps = [{**q, 'mat': M[q['mat']], **({'mask': CAM} if g == 'pane' else {})} for g, v in geo.items() for q in v if g != 'radiator']
        for q in geo['radiator']: k = 26; n = len(q['P']); o = np.zeros((k, 1, 3), np.float32); o[:, 0, 0] = -.78+np.arange(k)*.054; o[:, 0, 1] = .468; ps.append(dict(mat=M['iron'], P=(q['P'][None]+o).reshape(-1, 3), N=np.tile(q['N'], (k, 1)), I=(q['I'][None]+(np.arange(k)*n)[:, None, None].astype(np.uint32)).reshape(-1, 3)))
        S.place(S.proto(ps, 2))          # everything that never moves is one tree: overlapping boxes would cost far more
        # ---- water
        self.w = w = m('water', base=(1, 1, 1), glass=1, ior=1.333, rough=0); self.pr = []; self.rs = []
        def add(P, N, I, rs=1.): i = S.proto(dict(P=P, N=N, I=I, mat=w), 1); h = S.place(i, TRS((0, -40, 0), s=1e-4)); S.show(h, False); self.pr.append(h); self.rs.append(rs); return len(self.pr)-1
        def fam(n, seed, morphs, **k):
            r = np.random.default_rng(seed); out = []
            for q in range(n): o, I, rs = D.sessile(seed+q, irr=r.uniform(*k['irr']), elong=r.uniform(.98, 1.32), angle=r.uniform(52, 72), B=r.uniform(*k['B']), nr=k['nr'], nt=k['nt'], morphs=morphs); out.append([add(P, N, I, rs) for P, N in o])
            return np.array(out)
        self.big = fam(12, 100, MORPH, irr=(.08, .22), B=(.7, 1.3), nr=6, nt=26); self.mid = fam(10, 200, MORPH, irr=(.05, .16), B=(.3, .7), nr=4, nt=16); self.sml = fam(5, 300, (0,), irr=(.02, .08), B=(.1, .3), nr=3, nt=10)[:, 0]
        self.flm = np.array([add(o[0][0], o[0][1], I) for o, I, _ in (D.film(k) for k in range(5))]); self.tails = np.array([0., .7, 1.5, 2.6, 4., 5.8]); self.run = np.array([[add(o[0][0], o[0][1], I) for o, I, _ in (D.runner(k, tl) for tl in self.tails)] for k in range(3)])
        self.bd = [add(P, N, I) for P, N, I in (D.bead(1), D.bead(2), D.bead(3))]; self.on = np.zeros(len(self.pr), bool); self.stat = None
        # what the burning disc shows to the beads: they cannot see the real one (it lives only in the camera's rays), so it gets a stand-in that only glass can see
        try: sys.path.append(HERE+'/../coffee'); import hole_fx; self.fxh = hole_fx
        except Exception: self.fxh = None
        n = 48; a = np.linspace(0, 2*np.pi, n+1); rr = np.array([0, .25, .6, 1.]); c = np.array([[1., .80, .50], [.62, .40, .16], [.16, .075, .018], [.01, .004, .0]]); P = np.stack([np.outer(np.cos(a), 1+0*rr), np.outer(np.sin(a), 1+0*rr), 0*np.outer(a, rr)], -1); self.gl = (a, rr); st = .30+.70*np.clip(.5+.5*np.sin(3*a+.7)+.35*np.sin(11*a)+.3*np.sin(7*a+2), 0, 1.3); cv = np.clip((c[None]*st[:, None, None]).reshape(-1, 3), 0, 1)**(1/2.2); I = np.arange((n+1)*4).reshape(n+1, 4); A_, B_, C_, D_ = I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]; I = np.concatenate([np.stack([A_, B_, C_], -1).reshape(-1, 3), np.stack([A_, C_, D_], -1).reshape(-1, 3)])
        self.gm = m('disc_for_glass', base=(0, 0, 0), spec=0., emit=(1, 1, 1), vcol_emit=True, cam_emit=True); self.gi = S.place(S.proto(dict(P=self._ring(1., 2.), I=I, mat=self.gm, mask=SEC, C=cv), 0), TRS((0, -40, 0), s=1e-4)); self.gp = S.last_parts[0]; S.show(self.gi, False); self.g2 = S.place(S.proto(dict(P=self._ring(1., 1.6), I=I, mat=self.gm, mask=SEC, C=cv), 2), TRS((0, -40, 0), s=1e-4)); S.show(self.g2, False)
        z = np.load(HERE+'/rain.npz'); self.Z = Z = {k: z[k] for k in z.files}; A = Z['S']; self.A = A; self.X = Z['X']; X = self.X; self.pidS = self._pid(A[:, 2], A[:, 3], A[:, 6]); self.MS = self._sit(A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 6], A[:, 7])
        # bodies at 14 s: matrices of what hangs there
        src = Z['src']; self.ns = ns = int((src >= 0).sum()); q = src[:ns]; self.pX = np.empty(len(X), int); self.pX[:ns] = self.pidS[q]; self.MX = np.empty((len(X), 3, 4)); self.MX[:ns] = self.MS[q]; self.sX = np.empty(len(X)); self.sX[:ns] = A[q, 6]; mp = {int(k): j for j, k in enumerate(Z['runs'])}; self.rj = np.array([mp[int(-1-k)] for k in src[ns:]], int); self.sX[ns:] = Z['seed'][ns:]
        self.fx = np.full(len(X), -1); self.fx[Z['idx']] = np.arange(len(Z['idx'])); self.fam = np.where(X[:, 2] > .0022, self.big[(self.sX*997).astype(int) % len(self.big)][:, 0], self.mid[(self.sX*997).astype(int) % len(self.mid)][:, 0]); self.wob = np.random.default_rng(4).random((len(X), 3))
    def _ring(self, r0, r1): a, k = self.gl; q = r0+(r1-r0)*k; return np.stack([np.outer(np.cos(a), q), np.outer(np.sin(a), q), 0*np.outer(a, q)], -1).reshape(-1, 3).astype(np.float32)
    def _glow(self, t):
        F = self.fxh; S = self.S; g = 0.  # flat disc, and upright the bent image of its far side, as anyone in front of the hole sees it
        if F is not None and 17. < t < 21.4: g = 7.*float(L.sm(17., 19.2, t))*F.fade(t)
        S.show(self.gi, g > 0); S.show(self.g2, g > 0)
        if g > 0: x, y, n = F.frame(t); rs, rin, rout = F.radii(t); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, n, L.hole(t)[0]; S.deform(self.gp, self._ring(rin, rin+(rout-rin)*.62), None, None); S.move(self.gi, M); v = np.array([0, -.75, .06])/np.linalg.norm([0, -.75, .06]); M2 = np.eye(4); M2[:3, 0] = (1, 0, 0); M2[:3, 1] = np.cross(v, (1, 0, 0)); M2[:3, 2] = v; M2[:3, :3] *= 2.55*rs; M2[:3, 3] = L.hole(t)[0]; S.move(self.g2, M2); S.mat_update(self.gm, emit=(g, g, g))
    def _pid(self, R, kind, sd):
        k = (sd*997).astype(int); p = np.where(R > .0022, self.big[k % len(self.big), 0], np.where(R > .00115, self.mid[k % len(self.mid), 0], self.sml[k % len(self.sml)])); return np.where(kind == 2, self.flm[k % len(self.flm)], p)
    def _sit(self, x, z, R, kind, sd, Ln, ps=1.):
        n = len(x); a = np.radians((sd*7919 % 1-.5)*26*(kind != 2)); f = np.where(sd*313 % 1 < .5, -1., 1.); M = np.zeros((n, 3, 4)); sz = np.where(kind == 2, np.maximum(Ln, 1e-4)/8., R); M[:, 0, 0] = np.cos(a)*R*f; M[:, 0, 2] = -np.sin(a)*sz; M[:, 2, 0] = np.sin(a)*R*f; M[:, 2, 2] = np.cos(a)*sz; M[:, 1, 1] = R; M[:, 0, 3] = x; M[:, 1, 3] = YG; M[:, 2, 3] = z; return M
    def _runners(self, t, tail=1.):
        """matrices and shapes of the running drops"""
        tr = self.Z['tr']; f = min(max(t, 0.)*60, 840.); i = min(int(f), 839); u = f-i; a, b = tr[:, i], tr[:, i+1]; ok = (a[:, 2] > 0) & (b[:, 2] > 0); ok |= (b[:, 2] > 0) & (u > .5); q = np.where((a[:, 2:3] > 0), a*(1-u)+b*u, b); x, z, R, v, tl, sl = q.T; n = len(q); M = np.zeros((n, 3, 4)); th = np.clip(sl, -.35, .35); w = R*(1-.10*np.clip(v/.1, 0, 1)); M[:, 0, 0] = w; M[:, 1, 1] = R; M[:, 2, 2] = R; M[:, 0, 2] = -th*R; M[:, 0, 3] = x; M[:, 1, 3] = YG; M[:, 2, 3] = z; k = np.abs(tl[:, None]*tail-self.tails).argmin(1); return M, self.run[np.arange(n) % 3, k], ok
    def _fly(self, t, ids):
        """released bodies at time t -> matrices, shapes, alive"""
        Z = self.Z; f = min(max((t-TA)*HZ, 0), len(Z['pos'])-1.001); i = int(f); u = f-i; j = self.fx[ids]; p = Z['pos'][i, j]*(1-u)+Z['pos'][i+1, j]*u; v = (Z['pos'][i+1, j]-Z['pos'][i, j])*HZ; R1 = Z['rr'][i, j]*1.35; age = t-Z['rel'][ids]; al = R1 > 0; k = np.clip(age/.42, 0, 1); k = k*k*(3-2*k); hc, rs = L.hole(t); e = p-hc; d = np.linalg.norm(e, axis=1)
        r0 = .60*self.X[ids, 2]; R = r0+(R1-r0)*k; wb = self.wob[ids]; w = np.clip(.026/np.maximum(R, 1e-4)**1.05*.09, 7, 24)*(.8+.4*wb[:, 0]); ah = np.minimum(age-.2, t-Z['hit'][i, j]); a = (.05+.22*np.exp(-np.maximum(ah, 0)/.8))*np.sin(w*np.maximum(ah, 0)+6.28*wb[:, 1]*(ah > age-.21))
        sp = np.linalg.norm(v, axis=1); ax = v/np.maximum(sp, 1e-6)[:, None]; td = np.clip((3.4*rs/np.maximum(d, 1e-3))**2.5, 0, 3.2); s = np.maximum(1+a, .55)*(1+td); q = 1/np.sqrt(s); M = np.zeros((len(ids), 3, 4)); M[:, :, :3] = (R*q)[:, None, None]*np.eye(3)+(R*(s-q))[:, None, None]*ax[:, :, None]*ax[:, None, :]; M[:, :, 3] = p; pid = np.where(R > .0030, self.bd[2], np.where(R > .0011, self.bd[1], self.bd[0]))
        mo = k < .97; mi = np.clip((k*5.2).astype(int), 0, len(MORPH)-1); g = mo & (self.X[ids, 2] > .00115); o = self.MX[ids[g]]; o = o.copy(); o[:, :, 3] = p[g]; M[g] = o; pid[g] = self.fam[ids[g]]+mi[g]; return M, pid, al
    def state(self, t):
        """everything wet at time t: ids stable between t and t+dt"""
        A, Z = self.A, self.Z
        if t < L.T_FLIP-1e-6:
            q = np.flatnonzero((A[:, 4] <= t) & (A[:, 5] > t)); M = self.MS[q].copy(); a = t-A[q, 4]; n = np.flatnonzero(a < .12)
            if len(n): k = a[n]/.12; M[n, :, 0] *= (1.35-.35*k)[:, None]; M[n, :, 2] *= (1.35-.35*k)[:, None]; M[n, 1, 1] *= .45+.55*k
            Mr, pr, ok = self._runners(t); return M, self.pidS[q], Mr, pr, ok
        return None
    def update(self, t):
        S = self.S; dt = S.dt; self._glow(t)
        if t < 6.9 or t > 20.45: return self._draw(np.zeros((0, 3, 4)), None, np.zeros(0, int))
        if t < L.T_FLIP-1e-6:
            M, p, Mr, pr, ok = self.state(t); Mr1, _, ok1 = self._runners(L.frozen(t+dt)); g = ok & ok1; n = len(M); return self._draw(np.concatenate([M, Mr[g]]), np.concatenate([M, Mr1[g]]), np.r_[p, pr[g]])
        rel = self.Z['rel']; Mr, pr, _ = self._runners(14.); self.MX[self.ns:] = Mr[self.rj]; self.pX[self.ns:] = pr[self.rj]; sit = np.flatnonzero(rel > t); M, p = self.MX[sit], self.pX[sit]
        # the pull: before they let go they swell towards the hole
        a = np.clip(1-(rel[sit]-t)/.7, 0, 1)**2; M = M.copy(); M[:, 1, 1] *= 1+.35*a
        go = np.flatnonzero((rel <= t) & (self.fx >= 0)); M0, pf, al = self._fly(t, go); M1, _, al1 = self._fly(t+dt, go); g = al & al1; sm = np.flatnonzero((rel <= t) & (t < rel+.3) & (self.fx < 0)); Ms = self.MX[sm].copy(); Ms[:, :, :3] *= np.maximum(1-(t-rel[sm])/.3, .02)[:, None, None]
        # a bead of one shape has to keep it while the shutter is open
        z = float(1-L.sm(19.4, 20.1, t)); M0, M1 = M0.copy(), M1.copy(); M0[:, :, :3] *= max(z, 1e-3); M1[:, :, :3] *= max(z, 1e-3)      # lead: gone before the dive
        self._draw(np.concatenate([M, Ms, M0[g]]), np.concatenate([M, Ms, M1[g]]), np.r_[p, self.pX[sm], pf[g]])
    def _draw(self, M, M1, pid):
        S = self.S; o = np.argsort(pid, kind='stable'); c = np.bincount(pid, minlength=len(self.pr)); e = np.cumsum(c)
        for k, h in enumerate(self.pr):
            if c[k]:
                q = o[e[k]-c[k]:e[k]]; A, B = M[q], M1[q]; S.move(h, A, None if np.array_equal(A, B) else B)
                if not self.on[k]: S.show(h, True); self.on[k] = True
            elif self.on[k]: S.show(h, False); self.on[k] = False
