"""THE ENDING: the tower with the open studio, its terrace, the robot that brings the coffee, the woman and the robot at the model table.
Meshes: build_studio.py, pictures: build_tex.py, geranium: build_green.py, way of the cup: cup.py (parts/coffee reads it too).
PARCEL PAD for the drones: round, radius .52, centre (3.4, 6.2), its TOP at z -.55. A light ring at radius .46 marks it. The nearest thing is the rail at y 4.94, top z .32."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math, json; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT+'/parts/people')
import numpy as np, lume, importlib.util
from lume import *
from film import layout as L, camera as K
from parts.robot import robot as RB
import people as PP
HERE = os.path.dirname(os.path.abspath(__file__)); X = HERE+'/tex/'; TW = ROOT+'/parts/towers/'; FL = -.74; I4 = np.eye(4)
_s = importlib.util.spec_from_file_location('studio_cup', HERE+'/cup.py'); CUP = importlib.util.module_from_spec(_s); _s.loader.exec_module(CUP); q = CUP._q
def yaw_of(d): return math.degrees(math.atan2(-d[0], d[1]))
def zrot(p, yaw, s): a = np.asarray(yaw, float); M = np.zeros((len(a), 3, 4)); c, n = np.cos(a)*s, np.sin(a)*s; M[:, 0, 0] = c; M[:, 1, 0] = n; M[:, 0, 1] = -n; M[:, 1, 1] = c; M[:, 2, 2] = s; M[:, :, 3] = p; return M
def materials(S):
    W = (1, 1, 1); m = lambda n, **k: S.mat('studio_'+n, **k); wood = dict(base_tex=X+'timber.png', bump_tex=X+'timber_h.png', bump=.0003, spec=.45, vcol=True); T = TW+'tex/'
    d = dict(oak=m('oak', base_tex=X+'oak.png', rough=1., rough_tex=X+'oak_r.png', bump_tex=X+'oak_h.png', bump=.0010, spec=.45), stone=m('stone', base_tex=X+'stone.png', rough=1., rough_tex=X+'stone_r.png', bump_tex=X+'stone_h.png', bump=.0022, spec=.4),
        wood=m('wood', rough=.46, rough_var=.12, coat=.15, coat_rough=.25, **wood), woodd=m('woodd', base=(.62, .56, .52), rough=.5, rough_var=.1, **wood), maple=m('maple', base=(1.18, 1.22, 1.30), rough=.55, **wood),
        white=m('white', base=(.70, .69, .665), rough=.36, coat=.35, coat_rough=.14, noise=.035, noise_scale=6., rough_var=.12, nbump=.006, nbump_scale=60.), plaster=m('plaster', base=(.66, .635, .59), rough=.9, noise=.05, noise_scale=2.2, nbump=.05, nbump_scale=45.), clay=m('clay', base=(.46, .20, .115), rough=.75, noise=.16, noise_scale=16., nbump=.05, nbump_scale=140.),
        paper=m('paper', base=W, vcol=True, rough=.72, noise=.06, noise_scale=30.), graph=m('graph', base=(.036, .039, .043), rough=.42, metal=.3, rough_var=.12, nbump=.012, nbump_scale=700.), dark=m('dark', base=(.014, .015, .016), rough=.6), metal=m('metal', base=(.66, .655, .64), metal=1., rough=.28, rough_var=.10, noise=.05, noise_scale=40., nbump=.02, nbump_scale=900.), brass=m('brass', base=(.72, .50, .22), metal=1., rough=.28),
        glass=m('glass', base=(.965, .985, .978), glass=1, thin=1, ior=1.42, rough=0.), frost=m('frost', base=(.8, .85, .84), rough=.35, emit=(2.2, 2.0, 1.7)), smoke=m('smoke', base=(.24, .275, .285), glass=1, thin=1, ior=1.46, rough=0.), led=m('led', base=(.8, .8, .8), emit=(11., 9.6, 7.8)), green=m('green', base=(.1, .3, .2), emit=(1., 9., 5.)), orange=m('orange', base=(.62, .12, .015), rough=.38, coat=.4), yellow=m('yellow', base=(.75, .42, .03), rough=.5), ink=m('ink', base=(.8, .8, .77), rough=.5),
        ui=m('ui', base=W, glass=1, thin=1, ior=1.0, rough=0., emit=(6.8, 6.8, 6.6), emit_tex=X+'ui.png'), board=m('board', base=W, glass=1, thin=1, ior=1.0, rough=0., emit=(5.5, 5.5, 5.5), emit_tex=X+'board.png'), prints=m('prints', base_tex=X+'prints.png', rough=.7), felt=m('felt', base=(.24, .235, .22), rough=.95, sheen=.4, noise=.14, noise_scale=70., nbump=.2, nbump_scale=700.),
        soil=m('soil', base=(.045, .030, .020), rough=.95, noise=.4, noise_scale=60., nbump=.4, nbump_scale=160.), bark=m('bark', base=(.17, .13, .10), rough=.85, noise=.3, noise_scale=60., nbump=.25, nbump_scale=160.), leaf=m('leaf', base=W, vcol=True, rough=.46, spec=.45, trans=.42, hue_var=.02, val_var=.12),
        mwhite=m('mwhite', base=(.74, .73, .70), rough=.55), mglass=m('mglass', base=(.80, .90, .92), glass=1, thin=1, ior=1.5, rough=.02), mglass2=m('mglass2', base=(.05, .07, .08), rough=.05, coat=1.), mpaint=m('mpaint', base=(.60, .10, .012), rough=.3, coat=1., coat_rough=.03),
        cer=m('t_cer', base=W, vcol=True, rough=.40, rough_var=.12, base_tex=T+'panel.png', proj='box', tile=12.6, noise=.03, noise_scale=.05), conc=m('t_conc', base=W, vcol=True, rough=.82, base_tex=T+'conc.png', proj='box', tile=9.), met=m('t_met', base=(.86, .86, .86), vcol=True, metal=.6, rough=.36, rough_var=.10, noise=.05, noise_scale=.3), gl=m('t_gl', base=W, vcol=True, glass=1, thin=1, ior=1.75, rough=0.),
        int=m('t_int', base=W, vcol=True, rough=.75), lamp=m('t_lamp', base=(.5, .5, .5), emit=(4.6, 4.6, 4.6), vcol_emit=True), sig=m('t_sig', base=(.4, .4, .4), emit=(7, 7, 7), vcol_emit=True), blink=m('t_blink', base=(.4, .05, .03), emit=(12, 1.6, .8)), paint=m('t_paint', base=W, vcol=True, rough=.6), leafy=m('t_leaf', base=W, vcol=True, rough=.55, trans=.35, val_var=.18, hue_var=.03))
    return d
# ================================================================ the robot at the desk
M0 = TRS(L.ROBO_DESK['pos'], (0, 0, yaw_of(L.ROBO_DESK['facing']))); M1 = TRS((1.19, 1.02, FL), (0, 0, 84.))
def _mats():
    g = RB.grip_cylinder(.0400); op = dict(fingers=(12, 16, 9), thumb=(34, -6, 6, 6)); left = dict(l_shoulder=-16, l_out=13, l_elbow=52, l_fore=30, l_fingers=(18, 24, 15), l_thumb=(20, 10, 14, 12)); sd = lambda d: {'r_'+k: v for k, v in d.items()}
    hold = RB.pose(z=-.012, lean=3, bend=10, turn=8, nod=16, look=-3, r_shoulder=40, r_out=10, r_twist=6, r_elbow=58, **left, **sd(g)); low = RB.pose(z=-.03, y=-.02, lean=8, bend=16, turn=20, side=2, nod=20, look=-8, r_shoulder=66, r_out=10, r_twist=8, r_elbow=22, **{**left, 'l_shoulder': -24.}, **sd(g))
    end = RB.pose(z=-.012, x=-.014, roll=1.2, side=-1.5, bend=1, turn=-9, nod=1, look=-30, shoulder=1, elbow=17, out=7, r_fore=14, l_fore=16, fingers=(17, 22, 14), thumb=(16, 6, 12, 10)); return hold, low, end, op
HOLD, LOW, END, OPEN = _mats()
GRIP_H = .063; T_LET = CUP.T_DOWN+.12       # the fingers open
def body(t):
    """where the robot stands, feet in the world"""
    k = q(55.15, 56.45, t); M = TRS(M0[:3, 3]*(1-k)+M1[:3, 3]*k, (0, 0, yaw_of(L.ROBO_DESK['facing'])*(1-k)+84.*k)); F = {}
    for s, sg, a, b in (('r', 1, 55.25, 55.80), ('l', -1, 55.70, 56.25)):
        f = q(a, b, t); A = M0@TRS((sg*.105, .06 if sg > 0 else -.08, 0), (0, 0, -sg*9)); E = M1@TRS((sg*.10, .02*sg, 0), (0, 0, -sg*10)); p = A[:3, 3]*(1-f)+E[:3, 3]*f; ya = math.atan2(A[1, 0], A[0, 0]); d = (math.atan2(E[1, 0], E[0, 0])-ya+math.pi) % (2*math.pi)-math.pi; u = min(max((t-a)/(b-a), 0), 1); W = TRS(p, (0, 0, math.degrees(ya+d*f))); R = np.linalg.inv(M)@W; F[s] = (R[0, 3], R[1, 3], -sg*math.degrees(math.atan2(R[1, 0], R[0, 0])), 16*math.sin(math.pi*u)**1.2, .045*math.sin(math.pi*u)**1.5)
    return M, F
def desk_pose(t):
    M, F = body(t); k = q(CUP.T_GO-.1, CUP.T_DOWN-.25, t); up = q(54.95, 56.35, t); g = q(T_LET, T_LET+.42, t); p = RB.blend(HOLD, LOW, k); breath = .35*math.sin(1.5*t)
    p = {**p, **{'r_'+f: tuple(np.array(np.broadcast_to(p['r_'+f], 3), float)*(1-g)+np.array(OPEN['fingers'])*g) for f in ('index', 'middle', 'ring', 'little')}, 'r_thumb': tuple(np.array(p['r_thumb'], float)*(1-g)+np.array(OPEN['thumb'])*g)}
    c = CUP.cup(t); T = TRS(c[:3, 3]+[0, 0, GRIP_H], (0, 0, 118.)); w = q(T_LET+.16, T_LET+1.05, t); T = T@TRS((.085*q(T_LET+.10, T_LET+.75, t), -.16*w, .10*w**1.5)); fk = q(55.15, 56.4, t); e = dict(END)
    if up < .999:
        p = RB.plant(p, F['r'], F['l']); a = RB.reach(M0, RB.plant(p), 'r', T, body=.12) if fk <= 0 else RB.reach(M0, RB.plant(RB.blend(HOLD, LOW, 1.)|{n: p[n] for n in p if n[2:] in ('index', 'middle', 'ring', 'little', 'thumb')}), 'r', T, body=.12); p = RB.blend(a, e, up)
    else: p = e
    h = q(55.75, 57.05, t); p['look'] = p['look']*(1-h)+h*(END['look']+1.5*math.sin(.8*t)); p['nod'] = p['nod']+(1-h)*up*6+.8*math.sin(1.1*t+1); p['bend'] += breath; return M, RB.plant(p, F['r'], F['l'])
# ================================================================ the robot at the model table
MP = TRS((-.80, 4.24, FL), (0, 0, yaw_of((-1., .08)))); _l = lambda d: {('l_' if k[:2] == 'r_' else 'r_' if k[:2] == 'l_' else '')+k[2 if k[1] == '_' else 0:]: v for k, v in d.items()}
def _pair():
    a = RB.plant(RB.pose(z=-.014, bend=6, nod=14, look=8, turn=2, r_shoulder=6, r_elbow=30, r_out=8, r_fore=16, l_shoulder=8, l_elbow=34, l_out=9, l_fore=20, fingers=(16, 20, 12), thumb=(16, 6, 12, 10)), (.105, .05, 9), (-.10, -.05, 11))
    b = {**a, 'bend': 11., 'turn': -10., 'nod': 20., 'look': 14., 'l_shoulder': 58., 'l_out': 8., 'l_twist': 4., 'l_elbow': 42., 'l_fore': 35., 'l_index': (2, 4, 3), 'l_middle': (62, 78, 45), 'l_ring': (70, 82, 48), 'l_little': (74, 82, 48), 'l_thumb': (62, 12, 30, 35)}
    b = RB.reach(MP, RB.plant(b, (.105, .05, 9), (-.10, -.05, 11)), 'l', TRS((-1.30, 4.27, .50), (0, 0, 84))@TRS((0, 0, 0), (-32, 0, 0))@TRS((0, 0, 0), (0, 25, 0)), body=.1, rot=.5); return a, b
PA, PB = _pair()
def pair_pose(t):
    p = RB.blend(PA, PB, q(50.6, 51.9, t)*(1-q(54.3, 55.3, t))); p = RB.blend(p, PB, q(55.6, 56.8, t)); nod = sum(8*math.exp(-((t-c)/.16)**2) for c in (54.9, 55.28, 57.75)); p = dict(p); p['nod'] += nod+.8*math.sin(.9*t); p['look'] = p['look']+2.*math.sin(.7*t+1)+18*q(54.2, 54.9, t)*(1-q(55.7, 56.5, t)); p['bend'] += .4*math.sin(1.4*t); p['l_elbow'] += 1.6*math.sin(1.9*t); p['l_out'] += 1.2*math.sin(1.3*t+.6)
    return RB.plant(p, (.105, .05, 9), (-.10, -.05, 11))
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; m = self.m = materials(S); A = load_asset(HERE+'/studio.npz'); E = json.load(open(HERE+'/extras.json')); pr = {n: S.proto([{**p, 'mat': m[p['mat']]} for p in ps], quality=2) for n, ps in A.items()}; S.place(pr['tower']); S.place(pr['studio'])
        # greenery
        B = {n: ps for n, ps in load_asset(TW+'towers.npz').items() if n in ('tree0', 'tree1', 'shrub0', 'shrub1')}; pt = {n: S.proto([{**p, 'mat': m[p['mat']]} for p in ps], quality=2) for n, ps in B.items()}; r = np.random.default_rng(5); G = self.G = np.array(E['grass'], float); self.gh = []
        for k in range(3): g = G[G[:, 5] == k]; self.gh.append((S.scatter(pr['grass%d' % k], self.sway(g, 50.)), g))
        t = np.array(E['trees'], float); [S.scatter(pt['tree%d' % k], zrot(t[k::2, :3], r.uniform(0, 6, len(t[k::2])), t[k::2, 3])) for k in (0, 1)]; t = np.array([x[:4] for x in E['shrubs']], float); [S.scatter(pt['shrub%d' % k], zrot(t[k::2, :3], t[k::2, 3], r.uniform(.75, 1.1, len(t[k::2])))) for k in (0, 1)]
        # models: five little towers in the model on the table, a tower and a flying car on the bench
        T = np.array(E['tableM']); 
        for n, x, y, s, a in (('m5', -.20, -.09, .235/256, 20), ('m7', .05, .15, .27/300, 0), ('m1', .23, .10, .175/141, 40), ('m0', -.08, .16, .20/174, 0), ('m2', .16, -.12, .15/118, 10)): S.place(pr[n], T@TRS((x, y, .0005), (0, 0, a), s))
        S.place(pr['m1'], TRS((-4.17, -2.45, .190), (0, 0, 25), 1/235.)); S.place(pr['m7'], TRS((-4.05, -1.12, .166), (0, 0, 10), 1/560.)); S.place(pr['car'], TRS((-4.10, -1.75, .335), (4, -5, -62), .115))
        # people
        P = PP.People(S)
        for x, y, z, a, n in E['people']: P.add(n, TRS((x, y, z), (0, 0, math.degrees(a))), lod=1)
        self.CM = TRS((*L.PAIR['human'],), (0, 0, -10)); self.col = P.add('colleague', self.CM)
        # robots
        self.R = RB.Robot(S, 'studio', 0); M, p = desk_pose(54.); self.rd = self.R.add(M, p); self.R1 = RB.Robot(S, 'studio', 1); self.rp = self.R1.add(MP, pair_pose(54.))
    def sway(self, g, t): M = zrot(g[:, :3], np.radians(g[:, 3]), g[:, 4]); a = .5+.5*math.sin(.7*t)*math.sin(.31*t+1); M[:, 0, 2] = (.05+.07*a*np.sin(1.9*t+g[:, 0]*1.7)); M[:, 1, 2] = .04*np.sin(1.4*t+g[:, 0]*2.3+1); return M
    def update(self, t):
        S = self.S; d = S.dt; on = t > 49.5
        for h, g in self.gh: S.move(h, self.sway(g, t), self.sway(g, t+d))
        S.mat_update(self.m['blink'], emit=tuple(np.array([14, 1.8, .9])*(.25+.75*float((t*.8) % 1 < .35)))); self.rd.show(on)
        if on: M, p = desk_pose(t); N, p1 = desk_pose(t+d); self.rd.set(M, p, N, p1)
        self.rp.set(MP, pair_pose(t), MP, pair_pose(t+d)); c = lambda t: self.CM@TRS((0, 0, 0), (.35*math.sin(1.3*t), .45*math.sin(.8*t+2), .6*math.sin(.6*t))); S.move(self.col, c(t), c(t+d))
