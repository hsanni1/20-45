"""The small clutter of a tired life: phone, laptop, noodles, pills, keys, coins, cable. Meshes and textures come from src/ (tex_*.py, build_geo.py)."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume')
import numpy as np, lume
from lume import *
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); X = HERE+'/tex/'
LEAN = 17.5; ZT = .0150                       # lid leans back this much; height of the deck
sm, sm5 = L.sm, L.sm5
HINGE = np.array([0, .1035, .0142])
def lid_mat(): # lid plane -> laptop: x stays, y goes up and back, z towards us
    a = math.radians(LEAN); M = np.eye(4); M[:3, 1] = (0, math.sin(a), math.cos(a)); M[:3, 2] = (0, -math.cos(a), math.sin(a)); M[:3, 3] = HINGE; return M
LID = lid_mat(); SCREEN = (.1512, .0945, .1055)
LAP0 = TRS(L.LAPTOP['pos'], (0, 0, L.LAPTOP['yaw'])); LC = np.array([0, .045, .075]); T_LAP = 17.35
_LT = np.array([17.35, 17.9, 18.4, 18.9, 19.4, 19.9, 20.4, 20.9]); _LP = np.array([[0, 0, 0], [.004, .015, .022], [.0, .075, .080], [-.03, .155, .165], [-.10, .225, .235], [-.215, .235, .235], [-.330, .165, .180], [-.380, .035, .110]])
from scipy.interpolate import PchipInterpolator
_LS = PchipInterpolator(_LT, _LP)
def laptop(t):
    """last and slowest: lifts, leans, goes round behind the hole with its screen to us, falls in"""
    if t <= T_LAP: return LAP0
    c0 = xform(LC[None], LAP0)[0]; k = min(t, 20.9); p = c0+_LS(k); a = k-T_LAP; s = 1-.35*float(sm(19.7, 20.6, k))-.65*float(sm(20.4, 20.9, k))
    R = axis_rot((0, 0, 1), 16*float(sm(0, 2.4, a))+30*max(a-2., 0)**1.6) @ axis_rot((0, 1, 0), 3*math.sin(2.1*a)*min(a, 1)+26*float(sm(.5, 3.2, a))) @ axis_rot((1, 0, 0), 5*math.sin(1.7*a)*min(a, 1)-16*float(sm(.2, 2.6, a))) @ LAP0
    M = np.eye(4); M[:3, :3] = R[:3, :3]*max(s, 1e-4); M[:3, 3] = p-M[:3, :3] @ LC; return M
def fall(p0, t, wake, life, seed, turn=1.1, lift=.05):
    """small thing leaves p0 and spirals into the hole. returns position, k 0..1"""
    r = np.random.default_rng(seed); hc, _ = L.hole(max(t, L.T_OPEN)); a = t-wake; k = min(max(a/life, 0), 1); d = p0-hc; R0 = math.hypot(d[0], d[1])+1e-6; an = math.atan2(d[1], d[0])+2*math.pi*turn*(k**1.7)*r.uniform(.9, 1.1); R = R0*(1-k**1.5)*(1+.18*math.sin(math.pi*k)*r.uniform(-1, 1)); z = p0[2]*(1-float(sm(0, .75, k)))+hc[2]*float(sm(0, .75, k))+lift*math.sin(math.pi*min(k*1.2, 1))*r.uniform(.2, 1.); return np.array([hc[0]+R*math.cos(an), hc[1]+R*math.sin(an), z]), k
class Part:
    SCENES = ('room',)
    def __init__(self, S, scene):
        self.S = S; m = lambda n, **k: S.mat('gad_'+n, **k); mt = {}; al = dict(metal=1., rough=1.)
        mt['deck'] = m('deck', base_tex=X+'deck_base.png', rough_tex=X+'deck_rough.png', metal_tex=X+'deck_metal.png', nbump=.035, nbump_scale=1800, metal=.92, rough=1.); mt['pad'] = m('pad', base_tex=X+'deck_base.png', rough_tex=X+'deck_rough.png', metal=.35, rough=1.); mt['alu'] = m('alu', base=(.52, .53, .55), metal=.95, rough=.38, rough_var=.10, noise=.06, noise_scale=40, nbump=.03, nbump_scale=1800); mt['keys'] = m('keys', base_tex=X+'deck_base.png', rough_tex=X+'deck_rough.png', rough=1., nbump=.05, nbump_scale=2500)
        mt['black'] = m('black', base=(.018, .018, .020), rough=.5, noise=.5, noise_scale=90); mt['gasket'] = m('gasket', base=(.012, .012, .013), rough=.7); mt['rubber'] = mt['gasket']; mt['bezel'] = m('bezel', base=(.010, .010, .012), rough=.16, rough_var=.10, noise_scale=30, noise=.6)
        mt['frame'] = m('frame', base=(.24, .25, .27), metal=.95, rough=.33, rough_var=.16, noise=.18, noise_scale=130, nbump=.02, nbump_scale=700); mt['dome'] = m('dome', base=(.62, .62, .60), rough=.6, trans=.2)
        self.SE = np.array([.86, 1.0, 1.17])*.50; self.PE = np.array([.95, 1.0, 1.08])*.85; sc = dict(base_tex=X+'scr_base.png', rough_tex=X+'scr_rough.png', rough=1.)
        self.light = S.quad_light((0, 0, -5), (.01, 0, 0), (0, .01, 0), (0, 0, 0), visible=False); self.plight = S.quad_light((0, 0, -5), (.01, 0, 0), (0, .01, 0), (0, 0, 0), two=True, visible=False)
        mt['screen'] = self.mscr = m('screen', emit=tuple(self.SE), emit_tex=X+'lap_screen.png', light=self.light, **sc); mt['term'] = self.mterm = m('term', emit=tuple(self.SE), emit_tex=X+'lap_term.png', base=(.006, .006, .006), rough=.18, uv=(1/3, 1/5), light=self.light); mt['cursor'] = m('cursor', emit=tuple(self.SE*.8), base=(.004,)*3, light=self.light)
        mt['phone_glass'] = self.mph = m('phone_glass', base_tex=X+'phone_base.png', rough_tex=X+'phone_rough.png', rough=1., normal_tex=X+'phone_norm.png', bump=1/6, emit=(0, 0, 0), emit_tex=X+'phone_emit.png', cam_emit=True)
        mt['tape'] = m('tape', base='#c9b98f', rough=.7, trans=.25, noise=.15, noise_scale=300); mt['note'] = m('note', base_tex=X+'note.png', rough=.75, trans=.28, nbump=.03, nbump_scale=500); mt['crumb'] = m('crumb', base='#b07a3c', rough=.85, noise=.7, noise_scale=500)
        mt['cup_print'] = m('cup_print', base_tex=X+'cup.png', rough_tex=X+'cup_rough.png', rough=1., coat=.25, coat_rough=.2, nbump=.02, nbump_scale=300); mt['cup_white'] = m('cup_white', base='#e6ddca', rough=.6, noise=.12, noise_scale=60, trans=.08); mt['broth'] = m('broth', base=(.20, .075, .015), rough=.09, spec=.6, noise=.5, noise_scale=60); mt['noodle'] = m('noodle', base='#dcb264', rough=.28, trans=.2, noise=.2, noise_scale=90, coat=.4)
        mt['lid_top'] = m('lid_top', base='#c5281c', rough=.45, noise=.15, noise_scale=50, nbump=.06, nbump_scale=160); mt['lid_foil'] = m('lid_foil', base=(.78, .76, .73), metal=1, rough=.28, nbump=.16, nbump_scale=130, rough_var=.12, noise_scale=80, noise=.12); mt['steel'] = m('steel', base=(.60, .58, .55), metal=1, rough=.17, rough_var=.18, noise_scale=70, noise=.1)
        mt['amber'] = m('amber', base=(.95, .42, .06), glass=1, thin=1, ior=1.5, rough=.02); mt['pill_label'] = m('pill_label', base_tex=X+'pills.png', rough=.4, coat=.3, coat_rough=.25); mt['cap'] = m('cap', base='#e8e6df', rough=.42, noise=.07, noise_scale=90, trans=.05); mt['pill'] = m('pill', base='#eeeae0', rough=.55)
        mt['foil'] = m('foil', base_tex=X+'foil_c.png', metal=1, rough=.30, bump_tex=X+'foil_h.png', bump=.00018, base=(.80, .80, .80), rough_var=.1, noise_scale=100); mt['pvc'] = m('pvc', base=(.93, .95, .95), glass=1, thin=1, rough=.04, nbump=.04, nbump_scale=500)
        mt['brass'] = m('brass', base=(.62, .44, .17), metal=1, rough=.27, rough_var=.22, noise=.35, noise_scale=230, nbump=.05, nbump_scale=900); mt['nickel'] = m('nickel', base=(.52, .50, .47), metal=1, rough=.24, rough_var=.2, noise=.22, noise_scale=230, nbump=.045, nbump_scale=900); mt['tagp'] = m('tagp', base='#1c4f8a', rough=.32, noise=.12, noise_scale=120, rough_var=.15); mt['tagl'] = m('tagl', base_tex=X+'tag.png', rough=.3, coat=.8, coat_rough=.08)
        for k, c in enumerate(((.50, .23, .11), (.55, .52, .47), (.62, .45, .20))): mt['coin%d' % k] = m('coin%d' % k, base=c, base_tex=X+'coin_c.png', bump_tex=X+'coin_h.png', bump=.00030, metal=1, rough=.30, rough_var=.22, noise=.25, noise_scale=300)
        mt['horn'] = m('horn', base='#2a1710', rough=.16, noise=1.1, noise_scale=70, coat=.5); mt['lens'] = m('lens', base=(.97, .985, .98), glass=1, thin=1, rough=.02, nbump=.004, nbump_scale=100); mt['penbody'] = m('penbody', base=(.86, .88, .90), rough=.12, noise=.08, noise_scale=100, trans=.35); mt['penblue'] = m('penblue', base='#1b3f9c', rough=.25, noise=.1, noise_scale=120)
        mt['receipt'] = m('receipt', base_tex=X+'receipt.png', rough=.5, trans=.22, nbump=.04, nbump_scale=260); mt['wrap_out'] = m('wrap_out', base_tex=X+'wrap.png', rough=.22, metal=.25, nbump=.10, nbump_scale=170, rough_var=.1); mt['wrap_in'] = m('wrap_in', base=(.80, .80, .80), metal=1, rough=.24, nbump=.14, nbump_scale=170); mt['white'] = m('white', base='#dfdcd3', rough=.38, noise=.18, noise_scale=45, rough_var=.12); mt['silicone'] = m('silicone', base='#cfccc4', rough=.45, trans=.3); mt['*'] = mt['black']
        A = S.load(HERE+'/geo.npz', mt, quality=2); self.A = A; self.keypos = np.load(HERE+'/keypos.npy'); NT = LID @ TRS((-.1595, .128, .0002), (0, 0, 3.5))
        self.lap = [(S.place(A[n], LAP0 @ F), F) for n, F in (('base', np.eye(4)), ('esc', np.eye(4)), ('crumbs', np.eye(4)), ('lid', LID), ('screen', LID), ('term', LID), ('tape', LID), ('note', NT))]; self.hk = S.place(A['keys'], LAP0); self.cur = S.place(A['cursor'], LAP0 @ LID); self.kk = [S.place(A['key%d' % i], TRS((0, 0, -9))) for i in range(len(self.keypos))]; [S.show(h, False) for h in self.kk]
        r = np.random.default_rng(31); rank = np.argsort(np.argsort(self.keypos[:, 0]+self.keypos[:, 1]*.3+r.normal(0, .05, len(self.keypos)))); self.kt = 18.05+rank*.020+r.uniform(0, .08, len(rank))
        P = lambda k, z=0.: (L.__dict__[k]['pos'][0], L.__dict__[k]['pos'][1], z); self.PH0 = TRS(P('PHONE', .0012), (.4, 0, L.PHONE['yaw'])); cup = TRS(P('NOODLES'), (0, 0, 128)); keys = np.array([.243, -.186, 0])
        B = []; add = lambda n, M, light, t0=None, seed=None: B.append((S.place(A[n], M), M, light, t0, seed if seed is not None else 40+len(B)))
        self.cup0 = cup; self.hc = S.place(A['cup'], cup); self.FK = TRS((-.012, .018, .060), (0, 0, 0)) @ axis_rot((.45, 1, 0), 21); self.hf = S.place(A['fork'], TRS(P('NOODLES')) @ self.FK)
        add('bottle', TRS(P('PILLS'), (0, 0, 24)), .45, 17.0); add('blister', TRS(P('BLISTER', .0012), (1.5, .8, L.BLISTER['yaw'])), .7, 16.75)
        kr = TRS(keys, (0, 0, 0)); 
        for n, off, yaw, tl in (('ring', (0, 0, .0006), 0, 0), ('key_a', (.0195, .002, .0004), 8, 1.5), ('key_b', (.0085, .0165, .0022), 74, -3.0), ('tag', (-.0300, -.0050, .0006), 12, -1.0)): add(n, kr @ TRS(off, (0, tl, yaw)), .35, 17.05, 77)
        for i, (n, x, y, z, a, tx) in enumerate((('coin2', .168, -.142, 0, 20, 0), ('coin0', .189, -.151, 0, 150, 0), ('coin1', .176, -.150, .0021, 80, 3.5), ('coin1', .131, -.187, 0, 200, 0), ('coin0', .214, -.118, 0, 310, 0), ('coin0', .150, -.112, 0, 60, 0), ('coin2', -.052, .128, 0, 100, 0), ('coin0', -.030, .143, 0, 0, 0))): add(n, TRS((x, y, z), (tx, tx*.5, a)), .8, 16.35+.09*i)
        add('receipt', TRS((.232, .012, 0), (0, 0, 33)), 1., 16.45); add('wrap', TRS((.298, .152, 0), (0, 0, -52)), 1., 16.6); add('glasses', TRS((-.405, .018, .0208), (90, 0, L.GLASSES['yaw']-8)), .5, 16.9); add('pen', TRS((-.095, .176, .0043), (0, 0, -13)), .6, 16.55); self.B = B
        for i, (x, y, a, b) in enumerate(((.112, -.152, 70, 78), (.127, -.128, 200, 84))): add('bud', TRS((x, y, .0066), (b, 0, a)), .8, 16.7, 91+i)
        bw = self._spl([(.112, -.150, .004), (.098, -.166, .0012), (.083, -.150, .0012), (.098, -.128, .0012), (.128, -.146, .0022), (.158, -.176, .0012), (.196, -.170, .0012), (.206, -.196, .0012), (.176, -.210, .0024), (.140, -.196, .0012), (.150, -.170, .0030), (.152, -.140, .0012), (.127, -.128, .004)], 260); q = tube(bw, .00085, 8); self.eb = S.place(S.proto(dict(P=q[0], I=q[1], N='smooth', mat=mt['white']), 2)); self.ebM = np.eye(4); B.append((self.eb, np.eye(4), 1., 16.75, 93))
        # the charging cable: from the phone, tangled, over the front edge of the desk
        self.C0 = self._spl([(.0217, -.2810, .0036), (.0290, -.3010, .0032), (.055, -.312, .0021), (.078, -.285, .0021), (.070, -.245, .0021), (.062, -.205, .0021), (.078, -.176, .0021), (.108, -.180, .0021), (.118, -.212, .0040), (.092, -.232, .0021), (.066, -.222, .0060), (.080, -.196, .0052), (.128, -.200, .0021), (.180, -.236, .0021), (.196, -.268, .0021), (.165, -.300, .0021), (.140, -.332, .0021), (.133, -.357, .0030), (.131, -.366, -.004), (.130, -.370, -.06), (.134, -.372, -.20), (.125, -.375, -.42)], 420); self.cs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.C0, axis=0), axis=1))]
        q = tube(self.C0, .0018, 10); self.cI = q[1]; self.cn = len(q[0]); S.proto(dict(P=q[0], P1=q[0], I=q[1], N='smooth', mat=mt['white']), 0); self.cpart = S.last_parts[0]; S.place(S.nproto-1); self.plug = S.place(A['plug'], self._plugM(self.C0)); self.cmoved = False
        # noodles pulled long: tubes that only exist while they fall
        self.ns = 14; self.nu = 80; P0 = np.zeros((self.ns*self.nu*7, 3)); t0 = tube(np.c_[np.zeros(self.nu), np.zeros(self.nu), np.linspace(0, 1, self.nu)], .001, 6, cap=False); self.nI = np.vstack([t0[1]+i*len(t0[0]) for i in range(self.ns)]); P0 = np.vstack([t0[0]]*self.ns)-[0, 0, 9]; S.proto(dict(P=P0, P1=P0, I=self.nI, N='smooth', mat=mt['noodle']), 0); self.npart = S.last_parts[0]; self.hn = S.place(S.nproto-1); S.show(self.hn, False)
        self.hp = S.place(A['phone'], self.PH0); pp = S.proto(dict(P=np.zeros((3, 3)), I=[[0, 1, 2]], mat=mt['pill'])); self.pl = [S.place(A['pill'], TRS((0, 0, -9))) for i in range(26)]; [S.show(h, False) for h in self.pl]
    @staticmethod
    def _spl(P, n):
        from scipy.interpolate import splprep, splev
        t, _ = splprep(np.array(P, float).T, s=0, k=3); Q = np.array(splev(np.linspace(0, 1, 4000), t)).T; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; s = np.linspace(0, d[-1], n); return np.stack([np.interp(s, d, Q[:, i]) for i in range(3)], 1)
    @staticmethod
    def _plugM(C): f = C[0]-C[6]; f /= np.linalg.norm(f)+1e-9; x = np.cross(f, (0, 0, 1)); x /= np.linalg.norm(x)+1e-9; M = np.eye(4); M[:3, 0] = x; M[:3, 1] = -f; M[:3, 2] = np.cross(x, -f); M = M @ TRS((0, -.019, -.0023)); M[:3, 3] = C[0]+f*.019-M[:3, 2]*.0023; return M
    # ------------------------------------------------ moving things
    def phone(self, t):
        if t < 15:
            e = float(sm(5.12, 5.16, t)*(1-sm(5.62, 5.68, t))+sm(5.88, 5.92, t)*(1-sm(6.42, 6.50, t))); cr = float(sm(5.1, 5.7, t)+sm(5.88, 6.5, t))/2; w = 2*math.pi*t; J = e*np.array([math.sin(w*41)+.5*math.sin(w*67), math.sin(w*47+1)+.4*math.sin(w*73), .5+.5*math.sin(w*53)]); return TRS((.0021*cr+.00020*J[0], -.0032*cr+.00020*J[1], .00012*J[2])) @ self.PH0 @ TRS(r=(0, 0, 1.3*cr+.10*e*math.sin(w*43)))
        M0 = TRS((.0021, -.0032, 0)) @ self.PH0 @ TRS(r=(0, 0, 1.3)); return L.swirl(M0, t, 5, .2, 17.6)
    def cable(self, t):
        a = t-16.95
        if a <= 0: return self.C0, np.full(len(self.C0), .0018)
        hc, _ = L.hole(t); D = .16*a**1.5+.62*max(a-.35, 0)**2; s = self.cs-D; C = np.stack([np.interp(s, self.cs, self.C0[:, i]) for i in range(3)], 1); up = s < 0
        n = 300; k = np.linspace(0, 1, n); p0 = self.C0[0]; d = p0-hc; R0 = math.hypot(d[0], d[1]); an = math.atan2(d[1], d[0])+2*math.pi*(1.25*k**1.35)+.5*a*k*(1-k); R = R0*(1-k**1.25); z = p0[2]+(hc[2]-p0[2])*sm(.05, .8, k)+.05*np.sin(3*math.pi*k+2.5*a)*k*(1-k)*2; Q = np.c_[hc[0]+R*np.cos(an), hc[1]+R*np.sin(an), z]; q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; C[up] = np.stack([np.interp(-s[up], q, Q[:, i]) for i in range(3)], 1); r = .0018*(1-.97*sm(q[-1]-.16, q[-1]-.01, -s)); lift = np.exp(-np.maximum(s, 0)/.10)*np.minimum(a, 1)*.012*(~up)*(self.C0[:, 2].clip(0) >= 0); C[:, 2] += np.where(C[:, 2] > 0, lift*sm(0, .02, s), 0); return C, np.maximum(r, 1e-5)
    def noodles(self, t):
        hc, _ = L.hole(t); M = self.cupM(t); out = []; u0 = np.linspace(0, 1, self.nu)
        for i in range(self.ns):
            r = np.random.default_rng(500+i); a0 = r.uniform(0, 6.28); st = 17.45+.9*r.random(); hd = float(sm(0, 1.25+.4*r.random(), t-st)); tl = float(sm(1.3, 2.6, t-st)); q = r.uniform(.4, .95)*.034; b = xform(np.array([[q*math.cos(a0), q*math.sin(a0), .069]]), M)[0]; m = xform(np.array([[.9*q*math.cos(a0), .9*q*math.sin(a0), .112]]), M)[0]; k = tl+(max(hd, tl)-tl)*u0; d = m-hc; R0 = math.hypot(d[0], d[1])+1e-6; h = np.clip((k-.10)/.90, 0, 1); an = math.atan2(d[1], d[0])+2*math.pi*(.62+.35*r.random())*h**1.3; R = R0*(1-h**1.35)*(1+.10*np.sin(7*h+a0+3*t)*h*(1-h)*2); z = m[2]+(hc[2]-m[2])*sm(0, .8, h)+(.05*r.random()+.012)*np.sin(math.pi*h)+.006*np.sin(16*h+a0-5*t)*np.sin(math.pi*h); C = np.c_[hc[0]+R*np.cos(an), hc[1]+R*np.sin(an), z]; g = np.clip(k/.10, 0, 1)[:, None]; C = np.where(k[:, None] < .10, b*(1-g)+m*g, C); C += np.arange(self.nu)[:, None]*1e-7; rr = .00115*(1-.6*h)*(1-.98*sm(.93, 1, h))*(1 if hd > .01 else 1e-3); out.append(tube(C, rr, 6, cap=False)[0])
        return np.vstack(out)
    def cupM(self, t): return L.swirl(self.cup0, t, 64, .4, 18.35)
    def update(self, t):
        S = self.S; d = S.dt; g = self.swirling = t > 16.2; off = t > 15.
        # laptop
        M, M1 = laptop(t), laptop(t+d); [S.move(h, M @ F, M1 @ F) for h, F in self.lap]; on = False; S.move(self.cur, M @ LID, M1 @ LID); S.show(self.cur, on); n = 10+min(int((t-L.T_DONE)/.32), 4) if t >= L.T_DONE else int(np.clip(10-math.ceil(L.T_DONE-t), 0, 9)); S.mat_update(self.mterm, uv_off=((n % 3)/3, 1-(n//3+1)/5))
        q = M @ LID; s = float(np.linalg.norm(q[:3, 0])); c = q[:3, :3] @ np.array([0, SCREEN[2], .0001])+q[:3, 3]; alive = 1. if s > .05 else 0.; S.quad_light(c, q[:3, 0]*SCREEN[0], q[:3, 1]*SCREEN[1], self.SE*np.array([.60, .59, .60])*alive, idx=self.light)
        pop = t+d > self.kt.min(); S.show(self.hk, not pop); S.move(self.hk, M, M1)
        for i, h in enumerate(self.kk):
            S.show(h, pop)
            if pop: S.move(h, self.key(i, t), self.key(i, t+d))
        # phone
        P, P1 = self.phone(t), self.phone(t+d); S.move(self.hp, P, P1); br = float(sm(5.10, 5.16, t))*(1-.78*float(sm(6.7, 7.1, t)))*(1-float(sm(8.6, 9.0, t))); S.mat_update(self.mph, emit=tuple(self.PE*br)); q = P; S.quad_light(q[:3, 3]+q[:3, 2]*.0165, q[:3, 0]*.031, q[:3, 1]*.069, np.array([.95, .98, 1.10])*.26*br, two=True, idx=self.plight)
        for h, M0, li, t0, sd in self.B: S.move(h, L.swirl(M0, t, sd, li, t0), L.swirl(M0, t+d, sd, li, t0))
        C, C1 = self.cupM(t), self.cupM(t+d); S.move(self.hc, C, C1); F = TRS(L.NOODLES['pos']) @ self.FK; S.move(self.hf, L.swirl(F, t, 71, .45, 18.05), L.swirl(F, t+d, 71, .45, 18.05))
        if g or self.cmoved:
            (c0, r0), (c1, r1) = self.cable(t), self.cable(t+d); a, b = tube(c0, r0, 10)[0], tube(c1, r1, 10)[0]; S.deform(self.cpart, a, b, 'smooth', self.cI); self.cmoved = g; vis = np.linalg.norm(c0[0]-L.hole(t)[0]) > .05; S.show(self.plug, vis); S.move(self.plug, self._plugM(c0), self._plugM(c1))
        no = 17.4 < t < 21.2; S.show(self.hn, no)
        no = False   # lead: the strands crossed the hole as straight strings
        S.show(self.hn, False)
        if no: S.deform(self.npart, self.noodles(t), self.noodles(t+d), 'smooth', self.nI)
        for i, h in enumerate(self.pl): # sleeping pills leave the bottle
            w = 17.5+i*.045; v = t > w; S.show(h, v)
            if v: S.move(h, self.pill(i, t, w), self.pill(i, t+d, w))
    def key(self, i, t):
        w = self.kt[i]; o = TRS(self.keypos[i])
        if t <= w: return laptop(t) @ o
        A = laptop(w) @ o; p, k = fall(A[:3, 3], t, w, 1.75, 900+i, .72, .03); r = np.random.default_rng(900+i); ax = r.normal(size=3); M = axis_rot(ax, 420*(t-w)*r.uniform(.4, 1.2)*float(sm(0, .5, t-w))) @ A; M[:3, :3] *= max(1-float(sm(.93, 1, k)), 1e-4); M[:3, 3] = p; return M
    def pill(self, i, t, w):
        b = self.B[0]; r = np.random.default_rng(700+i); A = L.swirl(b[1], w, b[4], b[2], b[3]) @ TRS((0, 0, .06)); p, k = fall(A[:3, 3], t, w, 2.1, 700+i, .8, .05); M = axis_rot(r.normal(size=3), 300*(t-w)*r.uniform(.5, 1.3)+90) @ TRS(s=max(1-float(sm(.93, 1, k)), 1e-4)); M[:3, 3] = p; return M
