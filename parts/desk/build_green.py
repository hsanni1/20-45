"""Everything that grows: plant (dying / in bloom), falling leaf, jar with wild flowers, vine, petals, dew, grass. python3 build_green.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np, lume
from lume import *
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); C = lambda *a: np.array(a, np.float32)/255; un = lambda v: np.asarray(v, float)/max(np.linalg.norm(v), 1e-9)
sm = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))
class Bag:
    """meshes by material, with what moves them: w sway in metres, ph phase, fl flutter in metres"""
    def __init__(s): s.d = {}
    def add(s, mat, P, T, U=None, col=None, w=0., ph=0., fl=0.):
        n = len(P); f = lambda a, k=None: np.broadcast_to(np.asarray(a, np.float32), (n,) if k is None else (n, k)).copy(); s.d.setdefault(mat, []).append((np.asarray(P, np.float32), np.asarray(T, np.int64), np.zeros((n, 2), np.float32) if U is None else np.asarray(U, np.float32), f((1, 1, 1) if col is None else col, 3), f(w), f(ph), f(fl)))
    def out(s):
        o = {}
        for m, l in s.d.items():
            k = np.cumsum([0]+[len(q[0]) for q in l]); o[m] = [np.concatenate([q[i] for q in l]) if i != 1 else np.concatenate([q[1]+k[j] for j, q in enumerate(l)]).astype(np.uint32) for i in range(7)]
        return o
def frame(d, n):  # x along d, z near n
    x = un(d); z = np.asarray(n, float)-x*np.dot(n, x); z = un(z) if np.linalg.norm(z) > 1e-6 else un(np.cross(x, [0, 1, .1])); M = np.eye(4); M[:3, 0] = x; M[:3, 1] = np.cross(z, x); M[:3, 2] = z; return M
def bez(p, n=14):
    from scipy.interpolate import splprep, splev
    p = np.asarray(p, float); tck, _ = splprep(p.T, s=0, k=min(3, len(p)-1)); return np.array(splev(np.linspace(0, 1, n), tck)).T
def leaf(R, r, kind=0, cup=.12, ruf=.05, roll=0., rollx=0., crump=0., nt=56, nr=7):
    """geranium leaf, stalk joins at the origin, points along +x"""
    th = np.linspace(-np.pi, np.pi, nt+1); rho = np.linspace(0, 1, nr+1)**.85; a = np.abs(th); g = R*(1-.60*sm(2.15, np.pi, a))*(1+.055*np.cos(th/.78*2*np.pi)*(a < 2.75))*(1+.030*np.abs(np.sin(th*11.5))-.015); T, Q = np.meshgrid(th, rho, indexing='ij'); rr = g[:, None]*Q; x, y = rr*np.cos(T), rr*np.sin(T)
    UV = np.stack([(x/R+1.1)/2.2, (y/R+1.1)/2.2], -1); ph = r.uniform(0, 6.28); z = R*(cup*Q**2+ruf*Q**2*np.sin(3*T+ph)+.030*Q*np.cos(T/.78*2*np.pi)+.02*Q**2*np.sin(8*T+ph*2))
    if crump: z = z+R*crump*Q*fbm(np.stack([x/R*2.1, y/R*2.1, x*0+r.uniform(0, 90)], -1), 3); x = x*(1+crump*.35*fbm(np.stack([x/R*3, y/R*3, x*0+r.uniform(0, 90)], -1), 2))
    for k, ax in ((roll, 1), (rollx, 0)):
        if k: v = (y if ax else x)/R; a = v*k; s = np.sin(a)/k*R; h = -(1-np.cos(a))/k*R; nz = z*np.cos(a)+h; s = s+z*np.sin(a); z = nz; (y, x) = (s, x) if ax else (y, s)
    P = np.stack([x, y, z], -1).reshape(-1, 3); i = np.arange(P.shape[0]).reshape(nt+1, nr+1); A, B, D, E = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]; I = np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)])
    tile = UV*.5*.985+.004+np.array([.5*(kind % 2), .5*(1-kind//2)]); return P, I, tile.reshape(-1, 2), Q.reshape(-1)
CLK = L.CLOCK
def blocked(P, world):
    """would it stand inside the clock, the wall, the desk?"""
    c, s = math.cos(math.radians(-CLK['yaw'])), math.sin(math.radians(-CLK['yaw'])); x = P[:, 0]-CLK['pos'][0]; y = P[:, 1]-CLK['pos'][1]; u = x*c-y*s; v = x*s+y*c; return bool(np.any((np.abs(u) < .112) & (np.abs(v) < .046) & (P[:, 2] < .122)) or np.any((P[:, 2] < .0008) & (P[:, 0] > -.80) & (P[:, 1] < .40)) or (not world and np.any(P[:, 1] > .485)))
def ring_path(p, r): return np.asarray(p)
PT = np.array(L.PLANT['pos'], float); H0 = .108
STEMS = [((.012, -.012), (.075, -.055, .235)), ((-.016, .006), (-.055, .015, .285)), ((.004, .020), (.020, .070, .245)), ((.022, .010), (.055, .020, .190)), ((-.012, -.020), (-.070, -.060, .150))]     # the same five stems, before and after
def stalk(B, p0, p1, sag, r_, col, ph, w0, w1, fl=0.): m = (p0+p1)/2+np.array([0, 0, sag]); c = bez([p0, m, p1], 9); P, T, U = tube(c, np.linspace(r_*1.25, r_, 9), 6, cap=False); k = np.repeat(np.linspace(0, 1, 9), 7); B.add('stem', P, T, U, col, w0+(w1-w0)*k, ph, fl*k)
def put_leaf(B, r, tip, d, n, R, kind, world, ph, w, tint=None, **k):
    P, I, UV, Q = leaf(R, r, kind, **k); P = xform(P, frame(d, n)); P = P+tip
    if blocked(P, world): return False
    B.add('leaf' if kind < 2 else 'dry', P, I, UV, np.ones(3) if tint is None else tint, w, ph, Q*R*.10); return True
def stem(B, c, r0, r1, col0, col1, w, ph, knob=.18, n=8):
    m = len(c); t = np.linspace(0, 1, m); rr = (r0+(r1-r0)*t)*(1+knob*np.maximum(0, np.sin(t*m*1.1))**6); P, T, U = tube(c, rr, n); k = np.r_[np.repeat(t, n+1), 0, 1]; col = col0+(col1-col0)*k[:, None]**1.4; col = col*(1+.22*fbm(P*160, 3))[:, None]; B.add('stem', P, T, U, np.clip(col, 0, 1), w*k**1.5, ph)
def flower_head(B, r, c, R, up, dead=False, buds=5):
    n = 11 if dead else 24; ph = r.uniform(0, 6)
    for i in range(n+(0 if dead else buds)):
        z = 1-(i+.5)/n*1.15 if i < n else -.35-.3*r.random(); a = i*2.39996+ph; s = math.sqrt(max(0, 1-min(1, z*z))); d = un(np.array([s*math.cos(a), s*math.sin(a), z*.85])+r.normal(0, .10, 3)); M = frame(up, [0.1, 1, 0]); d = M[:3, 1]*d[0]+M[:3, 2]*d[1]+M[:3, 0]*d[2]; ln = R*r.uniform(.62, .80)
        if dead: tip = c+d*ln*.6-np.array([0, 0, .006]); stalk(B, c, tip, .001, .0005, C(92, 62, 38), ph, 0, 0); P, T = icosphere(1); B.add('stem', xform(P, TRS(tip, r.uniform(0, 180, 3), (.0016, .0018, .0034))), T, None, C(98, 64, 40)); continue
        tip = c+d*ln; stalk(B, c, tip, .0015, .0005, C(150, 96, 62), ph, .004, .004)
        if i >= n: P, T = icosphere(2); P = P*[.0021, .0021, .0045]; B.add('petal', xform(P, TRS(tip-[0, 0, .003], (r.uniform(-30, 30), r.uniform(-30, 30), 0))), T, None, mixc(C(120, 150, 70), C(226, 84, 62), .5+.5*(P[:, 2] < 0)[:, None]), .004, ph); continue
        base = r.uniform(0, 1); c0 = mixc(C(238, 82, 58), C(246, 120, 92), base); F = frame(d, up)
        for k in range(5):
            b = k*2*np.pi/5+r.normal(0, .10); W_, Ln = .0066*r.uniform(.9, 1.1), .0128*r.uniform(.92, 1.08); u, v = np.meshgrid(np.linspace(0, 1, 7), np.linspace(-1, 1, 6), indexing='ij'); w = W_*np.sin(np.pi*np.clip(u, .03, 1)**.72*.86+.02)**.8; X = u*Ln; Y = v*w; lift = .0040*np.sin(u*2.2)+.0012*u*u*np.sin(v*5+k+base*9)-.0010*v*v*u; q = np.stack([lift+.0004*k, X*math.cos(b)-Y*math.sin(b), X*math.sin(b)+Y*math.cos(b)], -1).reshape(-1, 3); j = np.arange(42).reshape(7, 6); A_, B_, D_, E_ = j[:-1, :-1], j[1:, :-1], j[1:, 1:], j[:-1, 1:]; I = np.concatenate([np.stack([A_, B_, D_], -1).reshape(-1, 3), np.stack([A_, D_, E_], -1).reshape(-1, 3)]); uu = u.reshape(-1, 1); cc = mixc(C(250, 214, 196), c0*r.uniform(.94, 1.04), sm(.02, .42, uu)); cc = cc*(1-.10*sm(.6, 1., np.abs(np.sin(v.reshape(-1, 1)*7)))*(1-uu)); B.add('petal', xform(q, F)+tip, I, None, np.clip(cc, 0, 1), .004, ph, .0004)
        P, T = icosphere(1); B.add('petal', P*.0011+tip+d*.0022, T, None, C(252, 226, 150), .004, ph)
def mixc(a, b, k): return a+(b-a)*k
def plant(world):
    r = np.random.default_rng(77); B = Bag(); base = PT+[0, 0, H0-.012]
    for i, (o, tp) in enumerate(STEMS):
        q = np.array([o[0], o[1], 0.]); tpv = np.array(tp)
        if not world: tpv = tpv*[1.5, 1.35, 1.0]+[.015, -.01, .0]
        a = base+q; tip = base+q+tpv; m1 = a+tpv*[.12, .12, .42]; m2 = a+tpv*[.55, .55, .80]; c = bez([a-[0, 0, .01], m1, m2, tip], 40); bark = C(104, 80, 54); grn = C(92, 118, 50) if world else C(118, 112, 58); stem(B, c, .0050, .0030, bark, grn, .012 if world else .004, i*1.3)
        if world:
            for k in range(26):
                t = r.uniform(.16, 1.) if k > 6 else 1.-.03*k; p = c[int(t*39)]; a_ = k*2.4+i; e = r.uniform(-.1, .75); d = np.array([math.cos(a_)*math.cos(e), math.sin(a_)*math.cos(e), math.sin(e)]); ln = r.uniform(.035, .088)*(1.15-.35*t); tl = p+d*ln; R = r.uniform(.020, .037)*(1.05-.25*(k < 4)); nn = np.array([d[0]*.55+.15, d[1]*.55-.10, .85]); dd = d*[1, 1, 0]+[0, 0, -.18]; ph = r.uniform(0, 6.3)
                if put_leaf(B, r, tl, dd, nn, R, 0, True, ph, .012*t+.004, r.uniform(.84, 1.10)*np.array([r.uniform(.92, 1.14), 1., r.uniform(.85, 1.05)]), cup=r.uniform(.05, .22), ruf=r.uniform(.03, .08)): stalk(B, p, tl, .006, .0011, C(118, 150, 66), ph, .012*t, .012*t+.004)
        else:
            for k in range(6 if i != 3 else 4):                                          # a few tired leaves at the top, more dead than alive
                t = 1-.035*k; p = c[int(t*39)]; a_ = k*2.4+i*1.7; e = r.uniform(-.15, .5); d = np.array([math.cos(a_)*math.cos(e), math.sin(a_)*math.cos(e), math.sin(e)]); ln = r.uniform(.028, .055); tl = p+d*ln-[0, 0, ln*.45]; kd = int(r.choice([1, 1, 1, 2, 3])); R = r.uniform(.015, .025); dd = d*[.55, .55, 0]+[0, 0, -r.uniform(.5, 1.1)]; ph = r.uniform(0, 6.3)
                if put_leaf(B, r, tl, dd, d+[0, 0, .25], R, kd, False, ph, .004, r.uniform(.8, 1.05), cup=r.uniform(-.1, .15), ruf=.09, roll=r.uniform(.6, 1.7), rollx=r.uniform(.2, .9), crump=.12 if kd < 3 else .32): stalk(B, p, tl, .010, .0009, C(138, 124, 66) if kd < 3 else C(112, 78, 46), ph, .003, .004)
            for k in range(3): t = r.uniform(.35, .75); p = c[int(t*39)]; a_ = r.uniform(0, 6.3); tl = p+np.array([math.cos(a_)*.016, math.sin(a_)*.016, -.030]); put_leaf(B, r, tl, [math.cos(a_)*.2, math.sin(a_)*.2, -1], [math.cos(a_), math.sin(a_), .1], r.uniform(.014, .020), 3, False, 0., .003, r.uniform(.8, 1.1), roll=2.2, rollx=1.1, crump=.4); stalk(B, p, tl, .008, .0007, C(108, 76, 46), 0, .003, .003)
    if world:
        heads = [(.085, -.075, .335), (-.075, -.03, .375), (.02, .06, .40), (.115, .035, .29), (-.02, -.10, .30), (-.13, .01, .28), (-.10, -.115, .235), (.055, -.13, .225), (-.045, .095, .325), (.15, -.045, .215), (-.155, -.075, .17)]
        for i, h in enumerate(heads): e = PT+np.array(h); s0 = base+np.array([h[0]*.35, h[1]*.35, .07+.1*r.random()]); c = bez([s0, s0+(e-s0)*[.35, .35, .6], e-[h[0]*.05, h[1]*.05, .012], e], 16); P, T, U = tube(c, .0014, 7); k = np.r_[np.repeat(np.linspace(0, 1, 16), 8), 0, 1]; ph = i*.9; B.add('stem', P, T, U, C(126, 154, 72), .004+.012*k, ph); g = Bag(); flower_head(g, r, e, r.uniform(.031, .038), un(c[-1]-c[-3])+[0, 0, .3]); [B.add(m, *q[:4], q[4]+.012, ph, q[6]) for m, l in g.d.items() for q in l if not blocked(q[0], True)]
        trails = [((-.02, -.05), [(-.050, -.075, .015), (-.075, -.125, -.060), (-.095, -.19, -.098)]), ((-.05, -.02), [(-.085, -.02, .02), (-.150, -.045, -.05), (-.178, -.06, -.16), (-.185, -.07, -.28)]), ((-.02, .05), [(-.02, .09, .02), (-.015, .165, -.075), (-.012, .215, -.115), (-.005, .235, -.22)]), ((.03, -.05), [(.045, -.085, .012), (.075, -.14, -.075), (.10, -.19, -.101)])]
        for i, (o, pts) in enumerate(trails):
            c = bez([base+[*o, .0]]+[base+np.array(p)+[0, 0, .012] for p in pts], 40); stem(B, c, .0028, .0016, C(104, 112, 58), C(120, 150, 68), .006, i*1.1)
            for k in range(17): t = .18+.82*k/16; p = c[int(t*39)]; a_ = k*2.4+i; d = un(np.array([math.cos(a_), math.sin(a_), .55+.3*r.random()])); ln = r.uniform(.018, .04); tl = p+d*ln; ph = r.uniform(0, 6); R = r.uniform(.014, .026)*(1.1-.35*t); put_leaf(B, r, tl, d*[1, 1, 0]+[0, 0, -.25], d*[.6, .6, 0]+[0, 0, .8], R, 0, True, ph, .006, r.uniform(.9, 1.15)*np.array([r.uniform(.95, 1.2), 1.03, .95]), cup=r.uniform(.05, .2), ruf=.05) and stalk(B, p, tl, .003, .0009, C(126, 156, 70), ph, .005, .006)
    else:
        # one stem has given up and hangs over the rim, towards us
        for o, pts, nl in (((-.02, -.04), [(-.030, -.066, .020), (-.040, -.094, -.012), (-.047, -.106, -.060)], 7), ((.035, -.035), [(.048, -.058, .018), (.062, -.083, -.018), (.064, -.090, -.052)], 5)):
            c = bez([base+[*o, .0]]+[base+np.array(p) for p in pts], 24); stem(B, c, .0034, .0019, C(110, 86, 56), C(134, 120, 66), .003, 2.)
            for k in range(nl): t = .45+.55*k/(nl-1); p = c[int(t*23)]; a_ = -1.6+r.uniform(-1.3, 1.3); d = np.array([math.cos(a_), math.sin(a_), 0]); tl = p+d*.014-[0, 0, r.uniform(.004, .016)]; kd = [2, 1, 3, 1, 2, 3, 1][k]; put_leaf(B, r, tl, d*.35+[0, 0, -1], d+[0, 0, .2], r.uniform(.014, .021), kd, False, 1., .003, r.uniform(.85, 1.08), roll=r.uniform(.7, 1.6), rollx=.7, ruf=.08, crump=.15 if kd < 3 else .35); stalk(B, p, tl, .004, .0008, C(140, 122, 66), 1., .003, .003)
        e = base+[.03, .03, .30]; P, T, U = tube(bez([base+[.012, .012, .12], base+[.022, .02, .22], e, e+[.012, -.004, -.012]], 16), .0011, 6); B.add('stem', P, T, U, C(120, 86, 52), .004); flower_head(B, r, e+[.012, -.004, -.012], .020, np.array([.6, -.2, -.8]), dead=True)
        for x, y, R, kd, a_, s in ((-.500, .052, .021, 3, 2.1, 1), (-.575, .075, .018, 2, .4, 1), (-.700, .070, .020, 3, 4., 1), (-.545, .300, .017, 3, 1., 1)):                      # what has already come down
            P, I, UV, Q = leaf(R, r, kd, roll=1.5, rollx=.9, crump=.35, ruf=.09); P = xform(P, TRS((0, 0, 0), (r.uniform(-14, 14), 168+r.uniform(-12, 12), math.degrees(a_)))); P[:, 2] -= P[:, 2].min()-.0006; F = Bag(); B.add('still_dry', P+[x, y, 0], I, UV, np.ones(3)); c = bez([[0, 0, P[np.argmin(Q), 2]], [-.015*math.cos(a_), -.015*math.sin(a_), .008], [-.032*math.cos(a_+.4), -.032*math.sin(a_+.4), .0012]], 9)+[x, y, 0]; p, t, u = tube(c, .0008, 6); B.add('still_stem', p, t, u, C(124, 84, 48))
        for k in range(3): a_ = r.uniform(0, 6); q = PT+[.034*math.cos(a_), .034*math.sin(a_), H0+.001]; P, I, UV, Q = leaf(.016, r, 3, roll=1.4, crump=.4); P = xform(P, TRS((0, 0, 0), (0, 170, math.degrees(a_)))); P[:, 2] -= P[:, 2].min(); B.add('still_dry', P+q, I, UV, np.ones(3))
    # pot and soil
    prof = [(0, .012), (.030, .012), (.034, 0), (.041, .0004), (.0432, .003), (.0445, .012), (.0500, .050), (.0552, .0855), (.0560, .0880), (.0612, .0892), (.0630, .0915), (.0648, .1130), (.0645, .1165), (.0625, .1190), (.0598, .1195), (.0580, .1180), (.0570, .1120), (.0545, .1000), (0, .0990)]
    from scipy.interpolate import PchipInterpolator as Ip
    pf = np.array(prof); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pf, axis=0), axis=1))]; g = Ip(d, pf)(np.unique(np.r_[d, np.linspace(0, d[-1], 120)])); P, T, U = lathe(g, 180); a = np.arctan2(P[:, 1], P[:, 0]); rr = np.hypot(P[:, 0], P[:, 1]); q = P.astype(float); ca, sa = np.cos(a), np.sin(a); z = P[:, 2]; nz = fbm(np.stack([ca*2.2, sa*2.2, z*34], 1), 5); n2_ = fbm(np.stack([ca*7, sa*7, z*110+9], 1), 4); chip = np.exp(-((a+2.35)/.16)**2-((z-.1185)/.0065)**2)+.7*np.exp(-((a+.7)/.07)**2-((z-.119)/.004)**2); q[:, 2] -= .0050*chip*(rr > .055); q[:, :2] *= (1-.05*chip*(rr > .05)+.004*nz)[:, None]
    terra = mixc(C(166, 92, 58), C(190, 116, 78), np.clip(.5+nz, 0, 1)[:, None]); lime = np.clip(sm(.05, .6, nz+.55*np.exp(-((z-.075)/.025)**2)+.35*np.exp(-((z-.012)/.02)**2)+.4*n2_)*.85, 0, .85); 
    if world: lime *= .35
    k = mixc(terra, C(214, 200, 182), lime[:, None]); k = k*(1-.35*np.exp(-z/.010))[:, None]; k = mixc(k, C(206, 128, 88), np.clip(chip*1.3, 0, 1)[:, None])
    if world: k = mixc(k, C(92, 116, 48), (.8*sm(.12, .5, n2_*.6+nz*.5+.55*np.exp(-z/.022)-.12))[:, None])
    B.add('pot', q+PT, T, U, np.clip(k, 0, 1))
    P, T, U = lathe([(0, .0025), (.052, .0025), (.060, .004), (.0665, .0140), (.0682, .0150), (.0692, .0140), (.0640, .0010), (.0600, 0), (0, 0)], 120); a = np.arctan2(P[:, 1], P[:, 0]); nz = fbm(np.stack([np.cos(a)*3, np.sin(a)*3, P[:, 2]*90], 1), 4); P[:, 2] += 0; B.add('pot', P+PT+[0, 0, .0], T, U, np.clip(mixc(C(160, 92, 60), C(208, 192, 172), np.clip(.35+nz, 0, .8)[:, None]*(.4 if world else 1)), 0, 1)); 
    P, T, U = grid(120, 120, (-.058, .058), (-.058, .058)); rr = np.hypot(P[:, 0], P[:, 1]); keep = (rr[T] < .0575).all(1); T = T[keep]; P[:, 2] = H0-.004+.0030*fbm(np.c_[P[:, :2]*70, P[:, 0]*0+2], 5)+.0016*fbm(np.c_[P[:, :2]*260, P[:, 0]*0], 3)-.0030*sm(.050, .058, rr); w = fbm(np.c_[P[:, :2]*120, P[:, 0]*0+5], 4)[:, None]
    if not world: cr = np.abs(fbm(np.c_[P[:, :2]*38, P[:, 0]*0+8], 2)); P[:, 2] -= .0035*np.exp(-(cr/.035)**2)
    B.add('soil', P+PT, T, U, np.clip(mixc(C(52, 38, 28), C(78, 58, 42), .5+w) if world else mixc(C(112, 90, 68), C(146, 122, 94), .5+w), 0, 1)); return B
def sheet(nu, nv): j = np.arange(nu*nv).reshape(nu, nv); a, b, c, d = j[:-1, :-1], j[1:, :-1], j[1:, 1:], j[:-1, 1:]; return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
def poppy(B, r, c, up, R, ph, w):
    F = frame(up, [.1, 1, .2]); F[:3, 3] = c; op = r.uniform(.75, 1.15)
    for k in range(4):
        b = k*np.pi/2+r.normal(0, .12); nu, nv = 13, 19; u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(-1, 1, nv), indexing='ij'); an = v*1.02; rad = u*R*(1-.10*v**2+.05*np.sin(v*9+k*2)); z = R*(op*.62*u**1.4-.12*u**4)*(1.0+.12*(k % 2)); cr = .075*R*u*fbm(np.stack([v*4.5, u*1.4, v*0+k+ph*7], -1), 3)+.022*R*u*np.sin(v*31+3*fbm(np.stack([v*3, u*2, v*0+k], -1), 2)); x = np.cos(b+an)*rad; y = np.sin(b+an)*rad; P = np.stack([z+cr, x+cr*.5, y+cr*.5], -1).reshape(-1, 3); uu = u.reshape(-1, 1); col = mixc(C(214, 40, 20), C(240, 74, 34), uu*.8+.15*r.random()); col = mixc(col, C(30, 14, 20), 1-sm(.10, .30, uu)); B.add('petal', xform(P, F), sheet(nu, nv), None, np.clip(col, 0, 1), w, ph, (uu[:, 0]*R*.07))
    P, T = icosphere(2); B.add('stem', xform(P*[.0060, .0050, .0050]+[.0062, 0, 0], F), T, None, C(120, 134, 82), w, ph)
    for k in range(46): a = r.uniform(0, 6.28); l = r.uniform(.007, .0115); d = np.array([.0095*r.uniform(.6, 1.1), math.cos(a)*l, math.sin(a)*l]); p, t, u_ = tube([[.002, 0, 0], d*.6, d], .00018, 4, cap=False); B.add('stem', xform(p, F), t, u_, C(36, 26, 34), w, ph); q, t = icosphere(0); B.add('stem', xform(q*[.0005, .0006, .0011]+d, F), t, None, C(44, 34, 40), w, ph)
def daisy(B, r, c, up, R, ph, w):
    F = frame(up, [.1, 1, .2]); F[:3, 3] = c; n = r.integers(20, 27); dr = r.uniform(-.05, .28)
    for k in range(n): b = k*2*np.pi/n+r.normal(0, .05); ln = R*r.uniform(.9, 1.05); u, v = np.meshgrid(np.linspace(0, 1, 7), np.linspace(-1, 1, 4), indexing='ij'); wd = .0021*R/.018*np.minimum(1, np.sin(np.clip(u*1.02+.08, 0, 1)*np.pi)**.45); x = .0035+u*(ln-.0035); y = v*wd; z = dr*ln*u-.30*ln*u**2*r.uniform(0, .8)-.0004*v*v+.0006*(k % 2); P = np.stack([z, x*np.cos(b)-y*np.sin(b), x*np.sin(b)+y*np.cos(b)], -1).reshape(-1, 3); B.add('petal', xform(P, F), sheet(7, 4), None, C(250, 247, 238), w, ph, u.reshape(-1)*R*.04)
    P, T = icosphere(3); P = P*(1+.09*np.abs(fbm(P*9, 2)))[:, None]*[.0030, .0050, .0050]; B.add('petal', xform(P+[.0006, 0, 0], F), T, None, mixc(C(236, 168, 28), C(250, 206, 60), np.clip(P[:, :1]/.003, 0, 1)), w, ph)
def corn(B, r, c, up, R, ph, w):
    F = frame(up, [.1, 1, .2]); F[:3, 3] = c; P, T = icosphere(2); B.add('stem', xform(P*[.0070, .0042, .0042]-[.0045, 0, 0], F), T, None, C(98, 118, 74), w, ph)
    for k in range(20):
        out = k < 11; b = k*2*np.pi/11+r.normal(0, .1) if out else r.uniform(0, 6.28); ln = R*r.uniform(.85, 1.05)*(1 if out else .5); e = r.uniform(.25, .6) if out else r.uniform(.8, 1.4); d = np.array([math.sin(e), math.cos(e)*math.cos(b), math.cos(e)*math.sin(b)]); G = frame(d, [1, 0, 0]); 
        for m in range(5 if out else 3): a = (m-(2 if out else 1))*.42; u, v = np.meshgrid(np.linspace(0, 1, 6), np.linspace(-1, 1, 3), indexing='ij'); s = u*ln; wd = np.where(u < .5, .0008+.0008*u, .0021*np.sin((1-u)*np.pi/2*1.9+.1).clip(0, 1)); sp = np.maximum(u-.35, 0)/.65; x = s*np.cos(a*sp); y = s*np.sin(a*sp)*.9+v*wd; z = .0028*sp*sp*(m % 2-.3)+.0012*np.cos(a); q = xform(np.stack([x, y, z], -1).reshape(-1, 3), G); B.add('petal', xform(q, F), sheet(6, 3), None, mixc(C(60, 70, 190), C(76, 112, 232), u.reshape(-1, 1)) if out else C(110, 60, 160), w, ph, u.reshape(-1)*.0008)
def grasshead(B, r, c, up, ln, ph, w):
    n = 26; F = frame(up, [.2, 1, 0]); F[:3, 3] = c-un(up)*ln
    for k in range(n): t = k/n; b = k*2.4; d = np.array([.0060, .0022*math.cos(b), .0022*math.sin(b)]); o = np.array([t*ln, 0, 0]); P, T = icosphere(1); G = frame(d, [0, 0, 1]); B.add('petal', xform(xform(P*[.0036, .0011, .0011], G)+o+d*.5, F), T, None, mixc(C(198, 172, 108), C(224, 200, 140), r.random()), w, ph); p, t_, u = tube([o+d, o+d*[2., 3.2, 3.2]], .00012, 3, cap=False); B.add('petal', xform(p, F), t_, u, C(226, 206, 150), w, ph)
def paper_clear(P):
    """the drawing leans here: keep behind it"""
    ymin = .209+.445*P[:, 2]+.005; k = sm(.215, .185, P[:, 2]) if False else np.clip((.225-P[:, 2])/.03, 0, 1); P = P.copy(); P[:, 1] = np.where((P[:, 0] > .12) & (P[:, 0] < .44) & (P[:, 1] < ymin), P[:, 1]+(ymin-P[:, 1])*k, P[:, 1]); return P
def jar(B):
    r = np.random.default_rng(31); J = np.array(L.JAR['pos'], float); q = J+[0, 0, .012]
    flowers = [('p', .075, .025, .305, .030), ('p', .118, .010, .262, .029), ('p', .030, .040, .338, .031), ('p', .020, .015, .232, .026), ('p', .150, .045, .222, .027), ('d', .052, .000, .268, .0175), ('d', .098, .035, .326, .0165), ('d', -.018, .020, .216, .0165), ('d', .135, .000, .305, .0160), ('d', .006, .050, .285, .0155), ('d', -.045, .040, .212, .0150), ('d', .172, .030, .262, .0155), ('c', .040, .010, .300, .0170), ('c', .090, .000, .238, .0165), ('c', .148, .020, .340, .0165), ('c', -.030, .015, .232, .0150), ('c', .060, .045, .358, .0160), ('c', .182, .040, .300, .0150), ('g', .110, .050, .392, .045), ('g', .055, .030, .378, .040), ('g', .160, .040, .372, .045), ('g', .205, .035, .318, .040), ('g', -.055, .035, .236, .032), ('g', .020, .060, .345, .038)]
    for i, (k, dx, dy, h, R) in enumerate(flowers):
        e = J+[dx, dy, h]; a = r.uniform(0, 6.3); foot = q+[.020*math.cos(a), .020*math.sin(a), 0]; neck = J+[np.clip(dx*.22, -.024, .024), .006+.016*r.random(), .102]; up = un(np.array([dx*.9+.1, -.55+r.normal(0, .25), .9])) if k != 'g' else un([dx*1.4+.15, .1, 1.1]); up = un([.35*dx/.1, -.75, .55]) if k in 'd' else up; mid = neck+(e-neck)*.55+[-(dx)*.18, 0, .012]; c = bez([foot, neck, mid, e-up*.004], 26); c = paper_clear(c); ph = r.uniform(0, 6.3); w = .007*np.clip((c[:, 2]-.10)/.2, 0, 1.4); rr = dict(p=.0011, d=.0010, c=.0011, g=.0007)[k]; P, T, U = tube(c, rr, 7); B.add('stem', P, T, U, C(108, 142, 66) if k != 'g' else C(168, 164, 92), np.r_[np.repeat(w, 8), w[0], w[-1]], ph); g = Bag(); dict(p=poppy, d=daisy, c=corn, g=grasshead)[k](g, r, e, up, R, ph, float(w[-1]))
        for m, l in g.d.items():
            for z in l: B.add(m, paper_clear(z[0]), *z[1:])
        if k in 'pc' or i % 2:                                                       # narrow leaves on the stems
            for _ in range(3): t = r.uniform(.42, .8); p = c[int(t*25)]; a = r.uniform(0, 6.3); d = un([math.cos(a), abs(math.sin(a))*.6+.1, r.uniform(.4, 1.1)]); ln = r.uniform(.03, .06); u, v = np.meshgrid(np.linspace(0, 1, 8), [-1, 0, 1], indexing='ij'); G = frame(d, [0, 0, 1]); Q = np.stack([u*ln, v*.0026*np.sin(u*np.pi*.94+.1), -.35*ln*u*u+.0007*np.abs(v)], -1).reshape(-1, 3); B.add('stem', paper_clear(xform(Q, G)+p), sheet(8, 3), None, C(112, 148, 66)*r.uniform(.85, 1.1), float(np.interp(t, np.linspace(0, 1, 26), w)), ph, u.reshape(-1)*.002)
    prof_o = [(0, .0008), (.0300, .0008), (.0345, .0022), (.0358, .0055), (.036, .012), (.036, .074), (.0350, .0815), (.0318, .0870), (.0312, .0885), (.0322, .0892), (.0322, .0902), (.0312, .0910), (.0322, .0920), (.0322, .0932), (.0312, .0942), (.0312, .0980), (.0304, .0996), (.0292, .0996), (.0284, .0980), (.0284, .0890), (.0318, .0800), (.0332, .0735), (.0332, .0712), (.0325, .0703), (0, .0700)]
    P, T, U = lathe(prof_o, 96); B.add('glass', P+J, T, U)
def ground_bits(B, world):
    r = np.random.default_rng(8)
    if not world: return
    for i in range(46):                                                        # petals that came down
        near = i % 3; x, y = (PT[:2]+r.normal(0, .10, 2)) if near == 0 else (np.array(L.JAR['pos'][:2])+r.normal(0, .12, 2)*[1.2, .8]) if near == 1 else (r.uniform(-.78, .78), r.uniform(.02, .39))
        if not (-.79 < x < .79 and -.1 < y < .395) or np.hypot(x-PT[0], y-PT[1]) < .075 or np.hypot(x-.21, y-.3) < .04 or np.hypot(x-.74, y-.27) < .085 or np.hypot(x-.10, y+.02) < .075 or (abs(x+.36) < .125 and .10 < y < .25): continue
        if near == 1 and i % 2: R = r.uniform(.013, .020); a0, col = 1.0, C(224, 52, 26)
        elif near == 2 and i % 2: R = .012; a0, col = .14, C(250, 247, 238)
        else: R = r.uniform(.009, .012); a0, col = .55, C(244, 112, 84)
        u, v = np.meshgrid(np.linspace(0, 1, 7), np.linspace(-1, 1, 8), indexing='ij'); an = v*a0+r.uniform(0, 6.3); cu = r.uniform(.15, .5); Q = np.stack([u*R*np.cos(an), u*R*np.sin(an), R*cu*u*u*(.4+.6*v*v)+.05*R*np.sin(v*6+u*3)*u], -1).reshape(-1, 3); Q[:, 2] += .0005-Q[:, 2].min(); B.add('petal', Q+[x, y, 0], sheet(7, 8), None, col*r.uniform(.9, 1.04))
    P0 = []; T0 = []; k = 0                                                    # dew
    a = np.linspace(0, 2*np.pi, 11)[:-1]; el = np.array([0, .45, .95]); dome = np.array([[math.cos(e)*math.cos(b), math.cos(e)*math.sin(b), math.sin(e)] for e in el for b in a]+[[0, 0, 1.]]); tri = [[j*10+i, j*10+(i+1) % 10, (j+1)*10+(i+1) % 10] for j in range(2) for i in range(10)]+[[j*10+i, (j+1)*10+(i+1) % 10, (j+1)*10+i] for j in range(2) for i in range(10)]+[[20+i, 20+(i+1) % 10, 30] for i in range(10)]; tri = np.array(tri); Ns = []; n = 0
    while n < 1900:
        x, y = r.uniform(-.79, .79), r.uniform(-.02, .395); f = fbm(np.array([[x*5, y*8, 131*3.17]], np.float32), 4)[0]
        if r.random() > .25+1.6*max(0, f): continue
        s = float(np.exp(r.normal(math.log(.00095), .55))); s = min(s, .0034); D = dome*[s, s, s*.52]; m = np.array([1+.25*r.uniform(-1, 1), 1, 1]); P0.append(D*m+[x, y, -.00012]); nn = dome/[1, 1, .52]; Ns.append(nn/np.linalg.norm(nn, axis=1, keepdims=True)); T0.append(tri+k); k += 31; n += 1
    np.savez(HERE+'/dew.npz', P=np.concatenate(P0).astype(np.float32), I=np.concatenate(T0).astype(np.uint32), N=np.concatenate(Ns).astype(np.float32))
    # meadow leaning against the back of the desk
    for i in range(330):
        g = [-.72, -.50, -.16, .42, .62, .86, -.95][i % 7]; x = r.normal(g, .085); y = r.uniform(.43, .72); top = r.uniform(-.09, .085)-(.05 if -.05 < x < .3 else 0); z0 = -.40; bend = r.normal(0, .06); u, v = np.meshgrid(np.linspace(0, 1, 10), [-1, 0, 1], indexing='ij'); wd = r.uniform(.0014, .0030)*(1-u**2.2)+.0002; Q = np.stack([x+bend*u*u+v*wd, y+r.normal(0, .02)*u*u+0*v, z0+(top-z0)*(u-.12*u**4)+.0004*np.abs(v)], -1).reshape(-1, 3); ph = x*4+r.uniform(0, 1); B.add('stem', Q, sheet(10, 3), None, mixc(C(92, 132, 46), C(160, 176, 76), u.reshape(-1, 1)*r.random()), (u.reshape(-1)**2*.016), ph)
    for i in range(20): g = [-.72, -.42, .48, .68][i % 4]; x = r.normal(g, .10); y = r.uniform(.45, .62); e = np.array([x, y, r.uniform(-.02, .10)]); c = bez([[x-r.normal(0, .03), y, -.40], [x, y, -.2], e], 10); P, T, U = tube(c, .0009, 5); w = np.r_[np.repeat(np.linspace(0, 1, 10)**2*.016, 6), 0, .016]; ph = x*4; B.add('stem', P, T, U, C(126, 156, 70), w, ph); [grasshead, daisy, corn, grasshead][(i//4) % 4](B, r, e, un([r.normal(0, .2), -.5 if (i//4) % 4 in (1, 2) else 0, 1.]), .036 if (i//4) % 2 == 0 or (i//4) % 4 == 3 else .016, ph, .016)
def heart(R):
    u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 7), indexing='ij'); w = R*.62*np.sin(np.pi*np.clip(u, 0, 1)**.62)**.85*(1-.1*u); x = R*(u*1.15-.22*np.abs(v)**1.5*(1-u)**2); return np.stack([x, v*w, .10*R*np.abs(v)-.28*R*u*u], -1).reshape(-1, 3), sheet(9, 7), u.reshape(-1)
def vine(B):
    q = np.load(HERE+'/lamp_info.npz'); r = np.random.default_rng(12); J0, EL, J1, SH = q['J0'], q['EL'], q['J1'], q['SH']; d = un(EL-J0); a = un(np.cross(d, [0, 1, 0])); b = np.cross(d, a); t = np.linspace(0, 1, 90); R = .0185+.003*np.sin(t*23); g = t*5.3*2*np.pi; h = J0+(EL-J0)*(.03+.93*t)[:, None]+a*(np.cos(g)*R)[:, None]+b*(np.sin(g)*R)[:, None]; d2 = un(J1-EL); a2 = un(np.cross(d2, [0, 1, 0])); b2 = np.cross(d2, a2); t2 = np.linspace(0, 1, 60); g2 = g[-1]+t2*3.1*2*np.pi; h2 = EL+(J1-EL)*(.07+.80*t2)[:, None]+a2*(np.cos(g2)*.0165)[:, None]+b2*(np.sin(g2)*.0165)[:, None]; e = h2[-1]; start = np.array([[.66, .47, -.30], [.67, .425, -.05], [.685, .392, .006], [.705, .345, .010], [.722, .305, .040]]); tail = np.array([e+[-.020, -.018, .022], e+[-.050, -.030, .030], e+[-.075, -.052, .012], e+[-.080, -.062, -.020]]); c = bez(np.vstack([start, h[3::7], h2[4::6], tail]), 420)
    P, T, U = tube(c, np.linspace(.0021, .0007, 420), 7); B.add('stem', P, T, U, C(116, 144, 62), .0012, 1.)
    for k in range(50):
        i = 30+int(k*7.7); p = c[min(i, 419)]; f = un(c[min(i+1, 419)]-c[i-1]); ax = J0+d*np.dot(p-J0, d) if i < 280 else EL+d2*np.dot(p-EL, d2); o = un(p-ax+r.normal(0, .006, 3)); dr = un(o+[0, -.25, .15]+f*.4); ln = r.uniform(.010, .022); tl = p+dr*ln; R = r.uniform(.013, .023)*(1.05-.45*i/420); P, T, u = heart(R); ph = r.uniform(0, 6); stalk(B, p, tl, .002, .0006, C(128, 156, 72), ph, .0012, .002); B.add('leaf_v', xform(P, frame(dr*[1, 1, .3]+[0, 0, -.5], o*.6+[0, -.1, .7]))+tl, T, None, mixc(C(96, 146, 44), C(142, 176, 66), r.random()), .002, ph, u*R*.10)
        if k in (5, 11, 17, 24, 31, 37, 44):
            c0 = p+un(o+[-.2, -.5, .35])*.030; up = un(o+[-.3, -.9, .35]); stalk(B, p, c0-up*.02, .003, .0007, C(128, 156, 72), ph, .0012, .002); F = frame(up, [0, 0, 1]); F[:3, 3] = c0-up*.02; nu, nv = 14, 41; u_, v_ = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 2*np.pi, nv), indexing='ij'); rad = .0022+.0008*u_+.0205*u_**3.4*(1+.045*np.cos(5*v_)); x = .034*u_**.75-.0045*u_**9; Q = np.stack([x, rad*np.cos(v_), rad*np.sin(v_)], -1).reshape(-1, 3); uu = u_.reshape(-1, 1); star = (.5+.5*np.cos(5*v_)).reshape(-1, 1)**5; col = mixc(C(252, 246, 226), mixc(C(84, 126, 226), C(150, 160, 238), star*.8), sm(.58, .88, uu)); B.add('petal', xform(Q, F), sheet(nu, nv), None, col, .002, ph, uu[:, 0]**3*.001)
for sc in ('room', 'world'):
    W = sc == 'world'; B = plant(W)
    if W: jar(B); vine(B)
    ground_bits(B, W); o = B.out(); np.savez(HERE+'/green_%s.npz' % sc, **{'%s|%d' % (m, i): a for m, l in o.items() for i, a in enumerate(l)}); print(sc, {m: len(l[1]) for m, l in o.items()}, sum(len(l[1]) for l in o.values()))
r = np.random.default_rng(4); B = Bag(); P, I, UV, Q = leaf(.024, r, 2, roll=1.25, rollx=.75, crump=.26, ruf=.10, cup=.1, nt=84, nr=12); B.add('dry', P, I, UV, C(255, 226, 190)); c = bez([[0, 0, 0], [-.013, .002, -.004], [-.030, -.003, .003]], 12); p, t, u = tube(c, np.linspace(.0011, .0008, 12), 8); B.add('stem', p, t, u, C(158, 112, 62)); o = B.out(); np.savez(HERE+'/fall.npz', **{'%s|%d' % (m, i): a for m, l in o.items() for i, a in enumerate(l)})
