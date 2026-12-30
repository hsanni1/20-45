"""Robots and people build a tower together: the working floor on top of tower 4 (L.SITE). Meshes: build_site.py, textures: build_tex.py."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT+'/parts/people')
import numpy as np, lume
from lume import *
from film import layout as L, camera as K
from parts.robot import robot as RB
import people as PP
HERE = os.path.dirname(os.path.abspath(__file__)); X = HERE+'/tex/'; O = TRS(L.SITE['pos']); sm = L.sm5
def at(x, y, yaw, z=0.): return O@TRS((x, y, z), (0, 0, yaw))
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; W = (1, 1, 1); dirt = dict(base_tex=X+'dirt.png', proj='box', tile=1.7); d = lambda n, **k: S.mat('site_'+n, **k)
        m = dict(floor=d('floor', base=W, base_tex=X+'floor.png', rough=1., rough_tex=X+'floor_r.png', spec=.45, noise=.05, noise_scale=3., nbump=.04, nbump_scale=30.),
                 conc=d('conc', base=W, vcol=True, rough=.85, noise=.14, noise_scale=1.3, nbump=.06, nbump_scale=22., **dirt), print=d('print', base=W, vcol=True, rough=.9, spec=.35, noise=.10, noise_scale=2., nbump=.08, nbump_scale=60.),
                 paint=d('paint', base=W, vcol=True, rough=.46, rough_var=.14, noise=.05, noise_scale=3., nbump=.012, nbump_scale=30., **dirt), shell=d('shell', base=W, vcol=True, rough=.38, coat=.4, coat_rough=.15, rough_var=.10, noise=.03, noise_scale=3., **dirt),
                 galv=d('galv', base=(.62, .63, .64), vcol=False, metal=1., rough=.42, rough_var=.16, noise=.16, noise_scale=14.), alu=d('alu', base=W, vcol=True, metal=.6, rough=.38, rough_var=.1, noise=.05, noise_scale=5.),
                 timber=d('timber', base=W, vcol=True, base_tex=X+'wood.png', rough=.58, rough_var=.12, spec=.4, noise=.05, noise_scale=1.5), rubber=d('rubber', base=W, vcol=True, rough=.75, spec=.35, noise=.1, noise_scale=20.), gap=d('gap', base=(.02, .02, .022), rough=.75),
                 glass=d('glass', base=(.93, .97, .96), glass=1, thin=1, ior=1.9, rough=0.), glass2=d('glass2', base=(.95, .985, .975), glass=1, thin=1, ior=1.5, rough=0.), net=d('net', base=W, vcol=True, rough=.8, trans=.45),
                 lamp=d('lamp', base=(.5, .5, .5), emit=(9., 8.6, 7.8)), beacon=d('beacon', base=(.6, .2, .02), emit=(14, 5, .5)), screen=d('screen', base=(.02, .02, .02), rough=.2, emit=(3.2, 3.2, 3.2), emit_tex=X+'screen.png'), screen2=d('screen2', base=(.02, .03, .03), rough=.2, emit=(.7, 1.6, 1.5)),
                 signb=d('signb', base=W, vcol=True, rough=.5, rough_var=.12, noise=.06, noise_scale=2.), sign=d('sign', base=(.85, .85, .83), rough=.5, emit=(4.6, 4.5, 4.3)), sign_o=d('sign_o', base=(.9, .3, .05), rough=.5, emit=(7.5, 2.1, .25)))
        self.m = m; I = dict(np.load(HERE+'/info.npz')); self.I = I; pr = {n: S.proto([{**q, 'mat': m[q['mat']]} for q in ps], quality=2) for n, ps in load_asset(HERE+'/site.npz').items()}; self.pr = pr; S.place(pr['static'], O)
        # ---- people
        P = PP.People(S); crew = [('crew_tablet', at(16.2, -4.75, 205)), ('crew_talk', at(14.35, 2.5, -58)), ('crew_point', at(13.0, 6.1, -95))]
        for n, M in crew: P.add(n, M)
        # ---- the panel, held by the drone, guided by all hands
        self.PM = at(16.3, -1.2, -10, .22); S.place(pr['panel'], self.PM); P.add('crew_panel', self.PM@TRS((-.56, .1, -.22), (0, 0, -90)))
        R = self.R = RB.Robot(S, 'site', 1); I4 = np.eye(4); self.hand = []
        for s in (-1, 1):   # one robot at each upright edge, palms on the frame
            M = self.PM@TRS((-.02, s*2.02, -.22), (0, 0, 0 if s < 0 else 180)); p = RB.pose(z=-.03, lean=5, bend=6, nod=-6, look=10*s, shoulder=60, elbow=60, out=8, fingers=(14, 22, 14)); p = RB.plant(p, (.13, .10, 10), (-.13, -.16, 12)); a, b_ = (1.50, 1.12) if s < 0 else (1.14, 1.52)
            for sd, x, z, y in (('r', .07, a, 0), ('l', -.07, b_, 0)): p = RB.reach(I4, p, sd, TRS((x, .485, z), (0, 0, 12 if sd == 'r' else -12)), body=.3)
            self.hand.append((R.add(M, p, belt=s < 0), M, p))
        # ---- drone
        self.drone = S.place(pr['drone'], self.PM); self.fans = S.scatter(pr['fan'], np.stack([self.PM]*4))
        # ---- welder
        w0 = RB.POSES['weld']; T0 = RB.hand(I4, w0, 'r'); tip = (T0@RB.TORCH_TIP)[:3]; self.weld_at = np.array([I['W0'][0]-.02, I['W0'][1]-.20, .13]); G = T0.copy(); G[2, 3] -= tip[2]-self.weld_at[2]-.0; w = RB.reach(I4, w0, 'r', G, body=.6, rot=.6); w['nod'] += 6; tip = (RB.hand(I4, w, 'r')@RB.TORCH_TIP)[:3]
        self.WM = TRS((self.weld_at[0]-tip[0], self.weld_at[1]-tip[1], 0)); self.wp = w; self.welder = R.add(O@self.WM, w, belt=True, props=('torch',)); self.arc = S.place(self._ball(d('arc', base=(0, 0, 0), emit=(150, 190, 260))), O)
        ms = self.mspark = d('spark', base=(0, 0, 0), emit=(150, 62, 14)); a = np.arange(6)*math.pi/3; V = np.vstack([[0, 0, -.5], np.stack([np.cos(a), np.sin(a), 0*a+.25], 1), [0, 0, .5]]); T = [[0, (i+1) % 6+1, i+1] for i in range(6)]+[[7, i+1, (i+1) % 6+1] for i in range(6)]
        r = np.random.default_rng(3); n = self.ns = 150; self.life = r.uniform(.22, .75, n); self.ph = r.random(n)*5; th = r.uniform(0, 6.283, n); el = np.radians(r.uniform(-5, 75, n)); sp = r.uniform(1.6, 5.2, n); self.v0 = np.stack([np.cos(th)*np.cos(el)*sp*.75+1.0, np.sin(th)*np.cos(el)*sp*.75+.9, np.sin(el)*sp], 1); self.sparks = S.scatter(S.proto(dict(P=V, I=T, mat=ms, mask=1), quality=2), np.stack([O]*n))
        # ---- plan table: the robot points at the screen
        t = RB.pose(z=-.014, lean=4, bend=14, nod=20, look=-6, l_shoulder=20, l_elbow=40, l_out=10, r_shoulder=48, r_elbow=40, r_index=(4, 6, 4), r_middle=(62, 78, 45), r_ring=(70, 82, 48), r_little=(74, 82, 48), r_thumb=(62, 12, 30, 35)); self.tM = O@I['TB']@TRS((-.25, 1.42, 0), (0, 0, 190)); self.tp = RB.plant(t, (.11, .06, 9), (-.11, -.06, 10)); self.t2 = RB.blend(self.tp, {**self.tp, 'r_shoulder': 56., 'r_elbow': 26., 'nod': 10., 'look': 26., 'turn': 8.}, 1.); self.table = R.add(self.tM, self.tp)
        # ---- walker with a beam on its shoulder
        c = RB.pose(r_shoulder=70, r_elbow=110, r_out=18, r_fore=-30, l_shoulder=-4, l_elbow=22, l_out=8, tilt=-7, look=6, nod=2, r_fingers=(20, 26, 14)); self.cb = RB.reach(I4, c, 'r', TRS((.27, .40, 1.40), (0, 90, 90)), body=0., rot=.35); self.walker = R.add(O, self.cb, belt=True); self.beam = S.place(pr['timber'], O)
        # ---- the robot on the lift at the edge
        self.LM = O@I['LIFT']@TRS((-.10, .30, float(I['hp']))); nl = (np.linalg.inv(self.LM)@np.r_[I['NODE']+np.array(L.SITE['pos']), 1])[:3]; e = RB.plant(RB.pose(z=-.02, lean=3, bend=5, nod=8, look=-6, shoulder=62, elbow=62, out=10, **{'r_'+k: v for k, v in RB.grip_cylinder(.017).items()}), (.12, .06, 9), (-.12, -.08, 10))
        e = RB.reach(I4, e, 'l', TRS((nl[0]-.20, nl[1]-.03, nl[2]+.02), (0, 0, -20)), body=.2, rot=.6); G = TRS((nl[0]+.13, nl[1]-.36, nl[2]-.10), (-30, 0, 14)); self.ep = RB.reach(I4, e, 'r', G, body=.2, rot=.7); self.edge = R.add(self.LM, self.ep, belt=True, props=('torch',))
        # ---- crane arms on the core
        self.arms = [[S.place(pr[k], O) for k in ('a_foot', 'a_turret', 'a_l1', 'a_l2', g)] for g in ('a_grip', 'a_nozzle')]; self.steel = S.place(pr['steel'], O)
        # ---- others at work further back: still, light
        far = [('carry', 5.9, 8.6, 200), ('tablet', 6.6, -5.9, -80), ('stand', -2.5, 9.6, -30), ('point', -7.8, 6., -50)]; mb = RB.palette(S, 'site')
        for n, x, y, a in far: S.place(RB.bake_proto(S, 'site', 2, RB.POSES[n]), at(x, y, a))
        zt = float(I['rb'])+.48
        for n, x, y, a in (('point', -4.4, 8.6, -70), ('relaxed', -7.8, -5.5, -60), ('stand', -8.4, 2.6, -90)): S.place(RB.bake_proto(S, 'site', 2, RB.POSES[n]), at(x, y, a, zt))
        for n, x, y, a in (('crew_tablet', -5.6, 7.7, -60), ('crew_talk', -7.2, -6.6, -80)): P.add(n, at(x, y, a, zt), lod=1)
        self.on = None
    def _ball(self, mat): P, I = icosphere(2); return self.S.proto(dict(P=P*.035, I=I, mat=mat, mask=1), quality=2)
    # ------------------------------------------------------------------ poses in time
    def drone_at(self, t): return self.PM@TRS((.012*math.sin(1.9*t), .015*math.sin(1.3*t+1), 5.30+.02*math.sin(2.3*t)), (1.2*math.sin(1.7*t), 1.0*math.sin(2.1*t+2), 1.*math.sin(.8*t)))
    def walk_at(self, t): v = 1.05; a = np.array([13.3, -10.2, 0]); f = np.array([.10, .995, 0]); p = a+f*v*(t-30.7); yaw = math.degrees(math.atan2(f[1], f[0]))-90; return O@TRS(p, (0, 0, yaw)), RB.walk(v*t/RB.STRIDE/.92, .92, 0., self.cb)
    def weld_pose(self, t): return {**self.wp, 'look': self.wp['look']+3*math.sin(1.1*t), 'nod': self.wp['nod']+2*math.sin(1.7*t)}
    def edge_pose(self, t): k = float(sm(31.05, 31.6, t)); return {**self.ep, 'look': -6+62*k, 'nod': 8-6*k, 'turn': self.ep['turn']+5*k, 'tilt': 5*k}
    def table_pose(self, t): return RB.blend(self.tp, self.t2, .5-.5*math.cos(2.4*(t-30.3)))
    def arm(self, hs, base, tip, yaw_tool, t, dt, f):
        LA, LB = float(self.I['LA']), float(self.I['LB']); out = []
        for u in (t, t+dt):
            q = tip(u); d = q-base; ps = math.degrees(math.atan2(d[1], d[0])); r = math.hypot(d[0], d[1]); z = d[2]-1.0; D = min(math.hypot(r, z), LA+LB-.02); a = math.atan2(z, r)+math.acos((LA*LA+D*D-LB*LB)/(2*LA*D)); B = O@TRS(base); T = B@TRS((0, 0, 0), (0, 0, ps)); M1 = T@TRS((0, 0, 1.0), (0, -math.degrees(a), 0)); e = np.array([LA*math.cos(a), LA*math.sin(a)]); b = math.atan2(z-e[1], r-e[0]); M2 = T@TRS((e[0], 0, 1.0+e[1]), (0, -math.degrees(b), 0)); out.append((B, T, M1, M2, O@TRS(q, (0, 0, yaw_tool(u)))))
        for h, A, C in zip(hs, *out): self.S.move(h, A, C)
        return out[0][-1], out[1][-1]
    def update(self, t):
        S = self.S; d = S.dt; t1 = t+d; on = 28.0 < t < 34.2
        if not on: t = 34.2 if t > 34 else 28.; t1 = t     # out of sight: everything stands still
        self.welder.set(O@self.WM, self.weld_pose(t), None, self.weld_pose(t1)); self.table.set(self.tM, self.table_pose(t), None, self.table_pose(t1)); self.edge.set(self.LM, self.edge_pose(t), None, self.edge_pose(t1))
        A, p = self.walk_at(t); C, q = self.walk_at(t1); self.walker.set(A, p, C, q); B = TRS((.265, .25, 1.545)); S.move(self.beam, A@TRS((0, 0, .8*p['z']))@B, C@TRS((0, 0, .8*q['z']))@B)
        A, C = self.drone_at(t), self.drone_at(t1); S.move(self.drone, A, C); f = lambda M, a: np.stack([M@TRS((x*.95, y*1.12, .10), (0, 0, x*y*a+40*x)) for x in (-1, 1) for y in (-1, 1)]); S.move(self.fans, f(A, 2900*t % 360), f(C, 2900*t % 360+48))
        rb = float(self.I['rb']); a0, a1 = [np.array([11.4*math.cos(math.radians(z)), 11.4*math.sin(math.radians(z)), 0]) for z in (-45, -15)]; mid = (a0+a1)/2; ya = math.degrees(math.atan2(*(a1-a0)[[1, 0]]))-90
        tip = lambda u: mid*(1-.012*math.sin(.7*u))+[0, 0, rb+1.62-.16*(u-29.5)]; g = self.arm(self.arms[0], np.array([3.9, -3.3, 3.06]), tip, lambda u: ya+1.5*math.sin(.9*u), t, t1-t, 0); S.move(self.steel, g[0]@TRS((0, 0, -.80)), g[1]@TRS((0, 0, -.80)))
        def noz(u): s = .55*(u-29.); return np.array([4.2, -1.6-s, 3.02+.95]) if s < 1.9 else np.array([4.2-(s-1.9), -3.5, 3.97])
        def noz(u): s = (u-28.)*.42; return np.array([3.2-s, 4.2, 2.34+.95])
        self.arm(self.arms[1], np.array([.2, .6, 2.96]), noz, lambda u: 20., t, t1-t, 1)
        # sparks: every one flies its arc again and again, streaks as long as the way they fly in 1/50 s
        fl = .55+.45*math.sin(97*t)*math.sin(61*t+1); W0 = self.weld_at+[0, 0, .02]; S.move(self.arc, O@TRS(W0, s=.7+.6*fl)); S.mat_update('site_arc', emit=(150*fl+40, 190*fl+45, 260*fl+55)); n = self.ns; g = np.array([0, 0, -9.8])
        def pos(u): a = np.maximum(((u+self.ph) % self.life), 0)[:, None]; k = 1.6; p = W0+self.v0*(1-np.exp(-k*a))/k+g*a*a*.5*.9; v = self.v0*np.exp(-k*a)+g*a*.9; low = p[:, 2] < .012; p[low, 2] = .012+.10*np.abs(np.sin(9*a[low, 0])); v[low, 2] *= -.35; return p, v, a[:, 0]
        p, v, a = pos(t); sp = np.linalg.norm(v, axis=1); z = v/sp[:, None]; x = np.cross(z, [.31, .2, .93]); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(z, x); fade = np.clip(1.15-a/self.life, .15, 1); ra = (.0052*fade+.0015)[:, None]; M = np.zeros((n, 4, 4)); M[:, :3, 0] = x*ra; M[:, :3, 1] = y*ra; M[:, :3, 2] = z*(sp*.022+.012)[:, None]; M[:, :3, 3] = p+np.array(L.SITE['pos']); M[:, 3, 3] = 1; M1 = M.copy(); M1[:, :3, 3] += v*(t1-t); S.move(self.sparks, M, M1)
        S.mat_update('site_beacon', emit=tuple(np.array([26, 9, .8])*(.12+.88*((t*1.3) % 1 < .4))))
