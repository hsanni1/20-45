from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume')
import numpy as np
from lume import *
from film import layout as L, camera as K
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation, Slerp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import crane as CR
q_ = math.sqrt(.5); RF = np.array([[-q_, q_, 0], [-q_, -q_, 0], [0, 0, 1.]]); PI2 = 2*math.pi; TEX = HERE+'/tex/'
BILLS = ['energy', 'note_mum', 'rent', 'note_rent', 'dental', 'note_sleep', 'council', 'clinic', 'parking', 'final', 'kiteline', 'loan', 'water']      # top to bottom: the order in which they fly
WR = dict(rent='wr2', clinic='wr2', rc1='wr2', rc2='wr2', final='wr2')
def frame(x, up):
    x = x/np.linalg.norm(x); y = np.cross(up, x); y /= np.linalg.norm(y); return np.stack([x, y, np.cross(x, y)], 1)
def M4(R, p, s): M = np.eye(4); M[:3, :3] = R*s; M[:3, 3] = p; return M
class Mesh:
    """crane topology, normals: creased (facets apart) or smooth across the creases"""
    def __init__(s):
        s.c = c = CR.Crane(); s.T = c.T.astype(np.uint32); m, n = len(s.T), len(c.V); d = np.ones(3*m, np.float32); t = np.tile(np.arange(m), 3); s.A = csr_matrix((d, (s.T.T.ravel(), t)), (n, m)); s.B = csr_matrix((d, (c.key[s.T.T.ravel()], t)), (c.nk, m))
    def normals(s, P, k=1.):
        T = s.T; n = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); u = lambda N: N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); a = u(s.A @ n) if k > 0 else 0; return a if k >= 1 else u(a*k+u(s.B @ n)[s.c.key]*(1-k))
def mats(S, n, base=(.86, .86, .86)):
    b = S.mat('paper_'+n, base=base, base_tex=TEX+n+'.png', rough=.62, spec=.35, trans=.22, emit_tex=TEX+n+'.png', bump_tex=TEX+WR.get(n, 'wr1')+'.png', bump=.0011 if n in WR else .0008); return b, S.mat('paper_b_'+n, base=base, base_tex=TEX+n+'_b.png', trans_tex=TEX+n+'_t.png', rough=.7, spec=.3, trans=.24, emit_tex=TEX+n+'_b.png', bump_tex=TEX+WR.get(n, 'wr1')+'.png', bump=.0008)
class Bill:
    """one sheet that rests, lifts, flutters, folds and flies into the hole"""
    def __init__(s, S, me, pile, n, i):
        s.S, s.me, s.n, s.i = S, me, n, i; w, h, x, y, yaw = pile[n+'_m']; s.h0 = w/2; s.off = h/2-w/2; s.r = r = np.random.default_rng(100+i); Z = pile[n+'_z']; s.Z = Z; s.w, s.h = w, h; V = me.c.V; s.note = h < .1
        s.V = V; s.z = s.drape(V)/s.h0; s.M0 = TRS((x, y, 0), (0, 0, yaw)) @ TRS((0, s.off, 0)) @ np.block([[RF.T, np.zeros((3, 1))], [np.zeros((1, 3)), 1.]]) @ np.diag([s.h0]*3+[1.]); s.p0 = s.M0[:3, 3].copy(); s.R0 = s.M0[:3, :3]/s.h0
        a, b = mats(S, n); uv = np.c_[(V[:, 0]+1)/2, (V[:, 1]*s.h0+s.off+h/2)/h]; P0 = np.c_[V @ RF[:2, :2].T, s.z]; parts = [dict(P=P0, P1=P0, I=me.T, N=P0, UV=uv, mat=m) for m in (a, b)]; s.strip = None
        if h > w*1.2:
            P, T, u = grid(15, 13, (-1, 1), (0, (h-w)/s.h0)); s.su, s.ss = P[:, 0], P[:, 1]; T = T[:, ::-1]
            c = np.c_[s.su, -1+s.ss]*.9999; t3 = V[me.T]; e1, e2 = t3[:, 1]-t3[:, 0], t3[:, 2]-t3[:, 0]; de = e1[:, 0]*e2[:, 1]-e1[:, 1]*e2[:, 0]; d = c[:, None]-t3[None, :, 0]; b1 = (d[..., 0]*e2[:, 1]-d[..., 1]*e2[:, 0])/de; b2 = (e1[:, 0]*d[..., 1]-e1[:, 1]*d[..., 0])/de; W = np.stack([1-b1-b2, b1, b2], -1); idx = W.min(-1).argmax(1); s.bi, s.bw = me.T[idx], W[np.arange(len(c)), idx][..., None]
            s.strip = T; Q = np.c_[s.su, -1-s.ss]; U = np.c_[(s.su+1)/2, (Q[:, 1]*s.h0+s.off+h/2)/h]; Q3 = np.c_[Q, 0*s.su]; parts += [dict(P=Q3, P1=Q3, I=T, N=Q3, UV=U, mat=m) for m in (a, b)]
        s.mt = (a, b); s.id = S.place(S.proto(parts, quality=0), s.M0, s.M0); s.part = S.last_parts; s.rest = False
        # the flight plan
        s.tw = 16.22+.075*i+r.uniform(0, .06); s.tf = 17.20+.075*i; s.te = 19.65+1.10*(i/12)**.8; d = s.p0-L.hole(17.)[0]; s.a0 = math.atan2(d[1], d[0]); s.r0 = math.hypot(d[0], d[1]); s.a0 += 2*math.pi*(s.a0 < 0); s.om = [3.9, 1.3, 3.3, 2.0, 4.1, 2.6, 3.6, 1.7, 3.0, 4.0, 2.3, 3.5, 2.8][i]; s.rs = r.uniform(.24, .33); s.ax = np.array([r.normal(), r.normal(), .25*r.normal()]); s.ax /= np.linalg.norm(s.ax); s.sp = r.uniform(.9, 1.5)*r.choice([-1, 1]); s.ph = r.uniform(0, 6.28); s.fl = r.uniform(2.7, 3.6); s.wd = r.uniform(0, math.pi)
        s.hero = dict(rent=(178., .31, .03, 17.40), final=(148., .33, .10, 17.75), dental=(206., .30, .0, 18.05), council=(28., .36, .10, 17.60)).get(n)      # these fold in plain sight: angle, radius, height, start
        s.hero = None; s.tf = 99.      # second version: nothing folds, the bills just go
        if s.hero: s.tf = s.hero[3]; s.sp *= .32; s.te = 20.05+.24*['rent', 'council', 'final', 'dental'].index(n)
    def drape(s, V):
        ny, nx = s.Z.shape; a = np.clip((V[:, 0]+1)/2*(nx-1), 0, nx-1.001); b = np.clip((s.h/2-(V[:, 1]*s.h0+s.off))/s.h*(ny-1), 0, ny-1.001); i, j = b.astype(int), a.astype(int); f, g = b-i, a-j; Z = s.Z; return Z[i, j]*(1-f)*(1-g)+Z[i+1, j]*f*(1-g)+Z[i, j+1]*(1-f)*g+Z[i+1, j+1]*f*g
    def flat(s, V, z, t):
        a = t-s.tw
        if a <= 0: return z
        k = float(L.sm(s.tf-.35, s.tf+.05, t)); A = (.13 if not s.note else .16)*float(L.sm(0, .5, a)); d = V[:, 0]*math.cos(s.wd)+V[:, 1]*math.sin(s.wd); return z*(1-.75*float(L.sm(0, .8, a)))*(1-k)+A*(1-k)*(np.sin(2.3*d-7.5*a+s.ph)*(.7+.3*V[:, 0])-math.sin(-7.5*a+s.ph)*.7)
    def pos(s, t):
        a = max(t-s.tw, 0.); hc, _ = L.hole(max(t, L.T_OPEN)); T1 = 1.3; tc = s.te-1.25; ang = s.a0+s.om*(a*a/(2*T1) if a < T1 else a-T1/2); x = max(t-tc, 0)/(s.te-tc)
        if s.hero: h = s.hero; st = math.radians(h[0])+(2*math.pi if h[0] < 90 else 0); b = max(t-s.tf-1.1, 0); ang = s.a0+(st-s.a0)*float(L.sm(0, 1.35, a))+.16*max(t-s.tf, 0)+(.9*b*b if b < 1 else 1.8*b-.9)
        ang += 1.6*x*x; R = float(L.lerp(s.r0, s.rs if not s.hero else s.hero[1], L.sm(0, 1.3, a)))*max(1-x**1.9, 0)+.004; k = float(L.sm(.05, 1.5, a)); zz = hc[2]+(.62-.27*float(L.sm(s.tf+.6, s.tf+1.6, t)))*R*math.sin(ang)+.03*math.sin(s.ph)*(not s.hero)+(s.hero[2]+max(.225-hc[2], 0) if s.hero else 0)*(1-x); zz = .07+.03*math.log1p(math.exp((zz-.07)/.03)); z = s.p0[2]*(1-k)+k*zz+.09*float(L.sm(0, .6, a))*(1-k); c = np.array([hc[0]+R*math.cos(ang), hc[1]+R*math.sin(ang), z]); k = float(L.sm(0, .7, a)); return s.p0*(1-k)+c*k if k < 1 else c, R, x
    def state(s, t):
        """vertices, normals (fold frame, sheet half = 1), strip and matrix at time t"""
        a = t-s.tw; c = s.me.c; u = np.clip((t-s.tf)/1.45, 0, 1)*5; op = float(L.sm(s.tf+1.35, s.tf+1.8, t)); z = s.flat(s.V, s.z, t)
        if op > 0: w = s.fl*PI2*(t-s.tf)+s.ph; P = c.pose(16+40*math.sin(w), 16+40*math.sin(w), op, bow=8, tip=-26*math.cos(w))
        else: P = c.fold(u).copy(); P[:, 2] += z*(1-min(u*2, 1))
        N = s.me.normals(P, min(u/.4, 1)); Q = None
        if s.strip is not None:
            th = math.pi*float(L.sm5(s.tf-.5, s.tf-.02, t))
            if t >= s.tf-.02: Q = (P[s.bi]*s.bw).sum(1)-(N[s.bi]*s.bw).sum(1)*.0011
            else: V = np.c_[s.su, -1-s.ss*math.cos(th)]; V2 = np.c_[s.su, np.maximum(V[:, 1], -1-s.ss)]; Q = np.c_[V @ RF[:2, :2].T, s.flat(V2, s.drape(V2)/s.h0, t)-s.ss*math.sin(th)-.0011*th/math.pi]
        if a <= 0: return P, N, Q, s.M0
        p, R, x = s.pos(t); v = s.pos(t+.03)[0]-s.pos(t-.03)[0]; R1 = axis_rot(s.ax, math.degrees(s.sp*(.55*float(L.sm(.1, 1.2, a))+.8*max(a-.5, 0))))[:3, :3] @ s.R0; k = float(L.sm(.3, 4.2, u))
        if k > 0: hc = L.hole(t)[0]; inw = (hc-p)/max(np.linalg.norm(hc-p), 1e-3); R2 = frame(v+1e-6, np.array([0, 0, 1.])+.55*inw); R1 = Slerp([0, 1], Rotation.from_matrix(np.stack([R1, R2])))(k).as_matrix()
        sc = s.h0*(1.25 if s.note else 1)**k*(1-.72*float(L.sm(.55, 1., x)))*(1 if t < s.te else 1e-4); return P, N, Q, M4(R1, p, sc)
    def update(s, t, dt):
        if t+dt <= s.tw:
            if s.rest: return
            s.rest = True
        else: s.rest = False
        on = t < s.te; s.S.show(s.id, on)
        if not on: return
        g = .13*float(L.sm(17.0, 18.6, t)); [s.S.mat_update(m, emit=(g, g*.74, g*.46)) for m in s.mt]
        P, N, Q, M = s.state(t); P1, N1, Q1, M1 = s.state(t+dt); e = .00004/s.h0
        for pt, g in zip(s.part[:2], (e, -e)): s.S.deform(pt, P+N*g, P1+N1*g, N)
        if Q is not None:
            n = smooth_normals(Q, s.strip); n1 = smooth_normals(Q1, s.strip); dn = 1 if t < s.tf-.02 else 1
            for pt, g in zip(s.part[2:], (e, -e)): s.S.deform(pt, Q+n*g*dn, Q1+n1*g*dn, n)
        s.S.move(s.id, M, M1)
class Loose:
    """envelope and receipts: they do not fold, they just go"""
    def __init__(s, S, pile, n, i, t0):
        w, h, x, y, yaw = pile[n+'_m']; Z = pile[n+'_z']; ny, nx = Z.shape; P, T, uv = grid(nx, ny, (-w/2, w/2), (h/2, -h/2)); T = T[:, ::-1]; uv[:, 1] = 1-uv[:, 1]; P[:, 2] = Z.ravel(); N = smooth_normals(P, T); a, b = mats(S, n); s.S = S; g = .00045 if n == 'envelope' else .00008; s.M0 = TRS((x, y, 0), (0, 0, yaw)); s.id = S.place(S.proto([dict(P=P, I=T, N=N, UV=uv, mat=a), dict(P=P-N*g*.9, I=T, N=N, UV=uv, mat=b)]), s.M0, s.M0); s.i, s.t0 = i, t0
    def update(s, t, dt): s.S.move(s.id, L.swirl(s.M0, t, s.i, 1., s.t0), L.swirl(s.M0, t+dt, s.i, 1., s.t0)); s.S.show(s.id, t < L.T_BLACK-.3)
class Bird:
    """a finished crane in the daylight world. one skin of paper per layer, the print shines through from both sides"""
    def __init__(s, S, me, n, hs):
        s.S, s.me, s.hs = S, me, hs; h = 1. if n.startswith('note') else 297/210; V = me.c.V; uv = np.c_[(V[:, 0]+1)/2, 1-(1-V[:, 1])/2/h]; m = S.mat('paper_w_'+n, base=(.95, .94, .92), base_tex=TEX+n+'.png', rough=.6, spec=.35, trans=.55, bump_tex=TEX+'wr1.png', bump=.0008); P = me.c.base; s.id = S.place(S.proto([dict(P=P, P1=P, I=me.T, N=P, UV=uv, mat=m)], quality=0)); s.part = S.last_parts[0]
    def set(s, on, A=None, B=None):
        """A, B: (position, rotation, pose keywords) at shutter open and close"""
        s.S.show(s.id, on)
        if not on: return
        P, P1 = s.me.c.pose(**A[2]), s.me.c.pose(**B[2]); s.S.deform(s.part, P, P1, s.me.normals(P)); s.S.move(s.id, M4(A[1], A[0], s.hs), M4(B[1], B[0], s.hs))
#         paper      ahead  screen x, y   beats/s
FLOCK = [('dental', 1.75, .42, -.34, 2.2), ('note_mum', 1.55, -.50, .26, 3.6), ('final', 2.3, -.56, -.32, 2.9), ('water', 2.7, -.62, .30, 2.7), ('parking', 3.4, .30, .48, 3.1), ('rent', 3.9, -.30, -.30, 2.8), ('clinic', 4.8, .14, -.22, 3.0), ('note_rent', 3.0, -.16, .46, 3.8), ('council', 6.0, -.42, .08, 2.7), ('energy', 7.0, .42, .10, 2.9), ('loan', 8.6, -.12, .24, 3.0), ('kiteline', 10.5, .16, .30, 2.8), ('note_sleep', 5.2, .72, .42, 3.7)]
def beat(t, f, ph):
    """flap with glides in between: elevation and tip lag"""
    w = PI2*f*t+ph; g = .35+.65*float(L.sm(-.55, .25, math.sin(.9*t+ph*1.7))); return dict(f=14+36*g*math.sin(w), b=14+36*g*math.sin(w), bow=9, tip=-24*g*math.cos(w), nod=-5*g*math.cos(w))
class Flock:
    def __init__(s, S, me):
        s.S = S; s.b = [Bird(S, me, n, .30 if i == 0 else .21) for i, (n, *_) in enumerate(FLOCK)]; ts = np.arange(24.9, 39.6, .05); E, F = [], []
        for x in ts: y = K.cam(min(x, L.T_SUN-.02)); g = y['target']-y['eye']; E.append(y['eye']+(max(x-L.T_SUN+.02, 0)*22)*L.SUN_DIR); F.append(g/np.linalg.norm(g))
        g = np.exp(-.5*(np.arange(-14, 15)/5.)**2); g /= g.sum(); f = lambda X: np.stack([np.convolve(np.r_[2*X[0, k]-X[14:0:-1, k], X[:, k], 2*X[-1, k]-X[-2:-16:-1, k]], g, 'valid') for k in range(3)], 1); s.ts, s.E, s.F = ts, f(np.array(E)), f(np.array(F))
    def at(s, i, t):
        n, F, sx, sy, f = FLOCK[i]; j = lambda A: np.array([np.interp(t, s.ts, A[:, k]) for k in range(3)]); E = j(s.E)-L.DROP_DIR*min(max(24.9-t, 0), .70); d = j(s.F); d /= np.linalg.norm(d); r = np.cross(d, (0, 0, 1)); r /= np.linalg.norm(r); u = np.cross(r, d); ph = i*2.4; go = float(L.sm(35., 38.2, t)); F = F*(1+.16*math.sin(.7*t+ph))+go*(2+.5*F); up = .16*float(L.sm(33.5, 35.5, t)); k = .70*F*(1+.35*go)
        return E+d*F+r*k*(sx+.10*math.sin(.83*t+ph)+.05*math.sin(1.9*t+2*ph))+u*k*.56*(sy+up+.13*math.sin(1.07*t+1.6*ph))+u*.012*math.sin(PI2*FLOCK[i][4]*t+ph-1.3)
    def pose(s, i, t):
        h = .12; a, b, c = s.at(i, t-h), s.at(i, t), s.at(i, t+h); v = c-a; ac = (c-2*b+a)/h/h; e = s.at(i, 25.1+t*0)-s.at(i, 24.95) if t < 25 else v; v = L.DROP_DIR*np.linalg.norm(v)*.6+v*.4 if t < 24.9 else v; ac = ac*min(1, 9/max(np.linalg.norm(ac), 1e-6)); bt = beat(t, FLOCK[i][4], i*1.9); up = np.array([0, 0, 9.8])+ac
        if i == 0: v = v/np.linalg.norm(v); rt = np.cross(v, (0, 0, 1)); rt = rt/np.linalg.norm(rt); a = .92+.12*math.sin(.8*t); v = v*math.cos(a)-rt*math.sin(a)-np.array([0, 0, .10]); up = up/9.8+.10*rt; bt = {**bt, 'f': 36+.55*(bt['f']-14), 'b': 4+.55*(bt['b']-14), 'bow': 2, 'tip': bt['tip']*.6}      # shows us its right wing
        return b, frame(v, up), bt
    def update(s, t, dt):
        for i, b in enumerate(s.b): on = 23.0 < t < 38.4; b.set(on, *((s.pose(i, t), s.pose(i, t+dt)) if on else ()))
class Part:
    SCENES = ('room', 'world')
    def __init__(self, S, scene):
        self.S, self.scene = S, scene; me = self.me = Mesh()
        if scene == 'room': pile = np.load(HERE+'/pile.npz'); self.x = [Bill(S, me, pile, n, i) for i, n in enumerate(BILLS)]+[Loose(S, pile, 'rc1', 61, 16.30), Loose(S, pile, 'rc2', 62, 16.75), Loose(S, pile, 'envelope', 63, 17.15)]; return
        self.flock = Flock(S, me); self.cross = Bird(S, me, 'rent', .044); self.land = Bird(S, me, 'dental', .10); self.far = [Bird(S, me, n, .30) for n in ('note_mum', 'final', 'water')]; P = me.c.pose(70, 70, 1); self.foot = float(P[:, 2].min())
    def crossing(self, t):
        U = L.DROP_DIR; r = np.cross(U, (0, 0, 1)); r /= np.linalg.norm(r); k = (t-22.85)/.75; p = lambda k: L.DROP-U*(.15-.05*k)+r*.20*k+np.array([0, 0, .012+.018*math.sin(2.2*k)]); return p(k), frame(p(k+.02)-p(k-.02), (0, 0, 1.)), beat(t, 3.4, 1.2)
    def perch(self, t):
        c = L.CLOCK; top = c['size'][2]-self.foot*.10; end = np.array([c['pos'][0]+.012, c['pos'][1]+.004, top]); A = np.array([[1.15, .30, .56], [.62, .06, .40], [.02, -.06, .40], end+[.055, 0, .050], end]); 
        def p(t): x = float(np.clip((t-41.2)/(L.T_CRANE-41.2), 0, 1)); x = 1-(1-x)**1.55; b = [1, 4, 6, 4, 1]; return sum(b[i]*x**i*(1-x)**(4-i)*A[i] for i in range(5))
        near = float(L.sm(42.7, 43.6, t)); v = (p(min(t, 43.5)+.03)-p(min(t, 43.5)-.03)); v = v/np.linalg.norm(v); v = v*(1-near)+np.array([-.93, -.36, .0])*near; v[2] = v[2]*(1-near)+.22*math.sin(math.pi*near)*1.; R = frame(v, (0, 0, 1.)); w = beat(t, 3.1+1.2*near, .4); a = t-L.T_CRANE; k = float(L.sm(-.1, .75, a)); el = w['f']*(1-k)+k*(72+5*math.exp(-3*max(a, 0))*math.sin(16*a)); el += 20*near*(1-k); loo = 62*float(L.sm(44.5, 44.95, t)-L.sm(45.6, 46.0, t))-48*float(L.sm(45.9, 46.4, t)-L.sm(46.9, 47.4, t)); dip = -.004*math.exp(-6*max(a, 0))*math.sin(14*max(a, 0))
        return p(t)+[0, 0, dip*(a > 0)*0], R, dict(f=el, b=el, bow=9, tip=w['tip']*(1-k), look=loo, nod=(w['nod']*(1-k)+10*math.exp(-4*max(a, 0))*math.sin(9*max(a, 0))))
    def circle(self, i, t):
        c = [(4.6, 13., 2.6, 3.2), (-1.5, 21., 4.2, 4.5), (9., 27., 4.0, 5.)][i]; w = [.62, -.50, .45][i]; a = w*t+i*2.1; f = lambda a: np.array([c[0]+c[3]*math.cos(a), c[1]+c[3]*math.sin(a), c[2]+.5*math.sin(2*a+i)]); return f(a), frame((f(a+.02)-f(a-.02))*np.sign(w), np.array([-math.cos(a)*.4, -math.sin(a)*.4, 1.])), beat(t, 2.6+.3*i, i*2.)
    def update(self, t):
        dt = self.S.dt
        if self.scene == 'room': [x.update(t, dt) for x in self.x]; return
        self.flock.update(t, dt); two = lambda f, *a: (f(*a, t), f(*a, t+dt)); on = 21.6 <= t < 24.0; self.cross.set(on, *(two(self.crossing) if on else ())); on = t > 41.15; self.land.set(on, *(two(self.perch) if on else ())); on = t > L.T_SUN+1.
        for i, b in enumerate(self.far): b.set(on, *(two(self.circle, i) if on else ()))
