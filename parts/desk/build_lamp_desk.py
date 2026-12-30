"""Desk body and lamp meshes. q python3 build_lamp_desk.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np, lume
from lume import *
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__)); r = np.random.default_rng(5)
TX0, TX1, TY0, TY1 = -.82, .82, -.42, .42; CAP = .728; SEAMS = [-.360, -.212, -.058, .098, .243, .400]
uvd = lambda P: np.stack([(P[:, 0]-TX0)/(TX1-TX0), (P[:, 1]-TY0)/(TY1-TY0)], 1)
def grid_mesh(P):   # (n,m,3) -> P,I
    n, m = P.shape[:2]; i = np.arange(n*m).reshape(n, m); a, b, c, d = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]; return P.reshape(-1, 3), np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
def plank(s0, s1, t0, t1, rl, rr, along='x', seed=0, th=.035, ns=260, zoff=0.):
    """one board: s along the grain, t across. rl, rr radius of the rounded edges"""
    k = np.linspace(0, np.pi/2, 8); prof = [(t0, -th)]+[(t0+rl*(1-math.cos(a)), -rl*(1-math.sin(a))) for a in k]; prof += [(t, 0) for t in np.linspace(t0+rl, t1-rr, 18)[1:-1]]+[(t1-rr*(1-math.cos(a)), -rr*(1-math.sin(a))) for a in k[::-1]]+[(t1, -th)]; prof = np.array(prof); s = np.linspace(s0, s1, ns); P = np.zeros((ns, len(prof), 3)); mid = (t0+t1)/2; hw = (t1-t0)/2
    cup = -.00035*(1-((prof[:, 0]-mid)/hw)**2); wob = .00022*fbm(np.stack([s*3, s*0+seed, s*0], 1), 3); tt = prof[None, :, 0]+(.0006*fbm(np.stack([s*6, s*0+seed+9, s*0], 1), 3))[:, None]*np.where(np.abs(prof[:, 0]-mid) > hw*.93, 1, 0)[None]
    big = np.where(prof[:, 0] < t0+rl*1.01, rl, rr); hi = (prof[:, 1] > -.03); nz = fbm(np.stack([np.repeat(s*34, len(prof)), np.tile(prof[:, 1]*60+prof[:, 0]*20, ns), np.full(ns*len(prof), seed+3.)], 1), 3).reshape(ns, -1)*np.minimum(big*.05, .0005)*hi
    edge = np.minimum(np.abs(s-s0), np.abs(s-s1)); drop = -np.maximum(0, .0014-edge)**2/.0028
    z = prof[None, :, 1]+cup[None]*hi+wob[:, None]+nz+drop[:, None]*hi-.00025+zoff; S_ = np.repeat(s[:, None], len(prof), 1); P = np.stack([S_, tt, z], -1) if along == 'x' else np.stack([tt, S_, z], -1); V, T = grid_mesh(P)
    if along != 'x': T = T[:, ::-1]
    U = uvd(V); side = np.tile(-prof[:, 1], ns)            # sides unfold into the margin of the texture
    if along == 'x': U[:, 1] += np.where(V[:, 1] < mid-hw*.98, -1, 0)*side*(1 if t0 < -.35 else .1)/(TY1-TY0)
    return V, T[:, ::-1], U
def box(c, h, be=.0015):
    """box with small bevels"""
    Q = []; n = 5; g = np.array([-1, -.999, 1*.999, 1]); 
    P, T = icosphere(0); L_ = []
    a = np.linspace(-1, 1, 4)*1.; k = np.array([-1, -(1-1e-3), 1-1e-3, 1]); h = np.asarray(h, float); out = []
    for ax in range(3):
        for sg in (-1, 1):
            u, v = (ax+1) % 3, (ax+2) % 3; cu = np.array([-h[u], -h[u]+be, h[u]-be, h[u]]); cv = np.array([-h[v], -h[v]+be, h[v]-be, h[v]]); A = np.zeros((4, 4, 3)); A[..., u] = cu[:, None]; A[..., v] = cv[None]; e = np.zeros((4, 4)); e[[0, -1]] += 1; e[:, [0, -1]] += 1; A[..., ax] = sg*(h[ax]-be*.3*(e > 0)); p, t = grid_mesh(A+np.asarray(c, float)); t = t if sg > 0 else t[:, ::-1]; out.append((p, t, p[:, [u, v]]))
    return join(out)
def fix(m):   # outward normals not needed: the tracer is two sided
    return m
def part(ms, mat, N='smooth'): p, t, u = join(ms)[:3]; return dict(P=p, I=t, UV=u, N=N, mat=mat)
desk = [plank(-CAP+.0004, CAP-.0004, SEAMS[i]+(.0005 if i else 0), SEAMS[i+1]-(.0005 if i < 4 else 0), .0078 if i == 0 else [.0011, .0008, .0013, .0009][i-1], .005 if i == 4 else [.0008, .0012, .0009, .0011][i], seed=i, zoff=[0, -.0002, 0, -.00025, 0][i]) for i in range(5)]
desk += [plank(-.360, .400, sg*.764-.036+(.0005 if sg > 0 else 0), sg*.764+.036-(.0005 if sg < 0 else 0), .006 if sg < 0 else .001, .006 if sg > 0 else .001, along='y', seed=20+sg, ns=140) for sg in (-1, 1)]
under = [box((0, .02, -.030), (.790, .372, .0045)), box((0, -.325, -.085), (.72, .010, .050), .002), box((0, .375, -.085), (.72, .010, .050), .002), box((-.735, .02, -.085), (.010, .33, .050), .002), box((.735, .02, -.085), (.010, .33, .050), .002)]+[box((x, y, -.3875), (.024, .024, .352), .004) for x in (-.735, .735) for y in (-.305, .345)]
under += [box((-.34, -.3385, -.083), (.25, .008, .038), .0025), box((.34, -.3385, -.083), (.25, .008, .038), .0025)]; knobs = []
for x in (-.34, .34): P, T, U = lathe([(0, .026), (.010, .025), (.0145, .021), (.0145, .017), (.007, .010), (.006, 0)], 28); knobs.append((xform(P, TRS((x, -.3465, -.083), (90, 0, 0))), T, U))
dirt = [box((0, .02, -.0235), (.79, .372, .002))]
# ------------------------------------------------------------------ the lamp
A = np.array(L.LAMP['head']); B = np.array([.74, .27, 0.]); tilt = math.radians(28); ax = np.array([-math.sin(tilt)*.977, -math.sin(tilt)*.214, -math.cos(tilt)])      # the way it shines
op = A-ax*-.004; bulb = op-ax*.040
def frame(z, x=(0, 1, 0)): z = z/np.linalg.norm(z); x = np.cross(x, z); x /= np.linalg.norm(x); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2] = x, np.cross(z, x), z; return M
SH = frame(-ax); SH[:3, 3] = op                                                           # shade space: opening at 0, neck up +z
out = [(.0815, .0012), (.0828, -.0006), (.0838, .0010), (.0828, .0030), (.0806, .0042), (.0790, .0100), (.0770, .0180), (.0735, .0300), (.0685, .0430), (.0615, .0565), (.0520, .0690), (.0420, .0790), (.0340, .0850), (.0300, .0880), (.0290, .0905), (.0290, .0940), (.0285, .1300), (.0268, .1330), (.0230, .1345), (0, .1350)]
inn = [(.0815, .0012), (.0800, .0045), (.0775, .0120), (.0755, .0180), (.0720, .0298), (.0670, .0425), (.0602, .0555), (.0508, .0678), (.0410, .0776), (.0325, .0835), (.0270, .0860), (0, .0865)]
def dens(p, k=3):
    p = np.array(p, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; from scipy.interpolate import PchipInterpolator as I_; t = np.sort(np.r_[d, np.linspace(0, d[-1], len(p)*k)]); t = np.unique(np.round(t, 7)); return I_(d, p)(t)
def lat(p, M, n=72): P, T, U = lathe(p, n); return xform(P, M), T, U
P, T, U = lathe(dens(out), 128); a = np.arctan2(P[:, 1], P[:, 0]); dent = -.0022*np.exp(-((a-2.0)/.22)**2-((P[:, 2]-.022)/.016)**2)-.0009*np.exp(-((a+1.2)/.3)**2-((P[:, 2]-.045)/.02)**2); rr = np.hypot(P[:, 0], P[:, 1]); P[:, :2] *= (1+dent/np.maximum(rr, 1e-3))[:, None]; shade = [(xform(P, SH), T, U)]
P, T, U = lathe(dens(inn, 2), 96); inside = [(xform(P, SH), T, U)]
dark, steel, brass, rubber, base = [], [], [], [], []
for i in range(10):
    a = i*2*np.pi/10; b = box((0, 0, 0), (.0008, .0022, .0125), .0004); dark.append((xform(b[0], SH @ TRS((.0286*math.cos(a), .0286*math.sin(a), .112), (0, 0, math.degrees(a)))), b[1], b[2]))
steel += [lat([(0, 0), (.0135, 0), (.0135, .012), (.0125, .015), (0, .015)], SH @ TRS((0, 0, .0700))), lat([(.0145, 0), (.0145, .022), (.0137, .024), (0, .024)], SH @ TRS((0, 0, .0600)))]      # socket
rubber.append(lat(dens([(0, 0), (.006, 0), (.007, .002), (.007, .008), (.0055, .010), (.0045, .016), (.0045, .018), (0, .019)], 2), SH @ TRS((0, 0, .1345)), 28))   # switch
bp = [(0, .0), (.0785, .0), (.0800, .0012), (.0802, .0055), (.0790, .0085), (.0760, .0108), (.0690, .0128), (.0560, .0165), (.0400, .0205), (.0265, .0235), (.0210, .0255), (.0190, .0290), (.0185, .0360), (.0170, .0385), (.0120, .0395), (0, .0397)]; base.append(lat(dens(bp), TRS(B), 112)); rubber.append(lat([(0, -.0002), (.079, -.0002), (.0795, .0012)], TRS(B), 64))
EL = np.array([.842, .345, .392]); J0 = B+[0, 0, .058]; NK = (SH @ np.array([0, 0, .112, 1.]))[:3]; hd = NK-EL; side = np.cross(EL-J0, [0, 0, 1.]); side /= np.linalg.norm(side); J1 = NK-hd/np.linalg.norm(hd)*.046
def rod(a, b, r, n=12, bend=0.): t = np.linspace(0, 1, 9)[:, None]; return tube(a+(b-a)*t, r, n)
def disc(c, n, r, h, m, wing=True):
    M = frame(np.asarray(n, float), (0, 0, 1.)); M[:3, 3] = c; m.append(lat([(0, -h), (r*.86, -h), (r, -h*.8), (r, h*.8), (r*.86, h), (0, h)], M, 36)); steel.append(lat([(0, -h*1.6), (r*.45, -h*1.6), (r*.5, -h*1.3), (r*.5, h*1.3), (r*.45, h*1.6), (0, h*1.6)], M, 6))
for sg in (-1, 1):
    o = side*.0092*sg; steel += [rod(J0+o, EL+o, .0036), rod(EL+o, J1+o, .0033)]
steel.append(rod(B+[0, 0, .038], J0, .0075, 20)); disc(J0, side, .0165, .0125, base); disc(EL, side, .0165, .0125, base); disc(J1, side, .0125, .0118, base); steel.append(rod(J1, NK-(NK-J1)/np.linalg.norm(NK-J1)*.026, .0050))
for f, (p, q) in ((.52, (J0, EL)), (.5, (EL, J1))): c = p+(q-p)*f; M = frame(q-p, side); M[:3, 3] = c; b = box((0, 0, 0), (.0118, .0042, .0050), .0010); X = M.copy(); X[:3, 0] = side; X[:3, 1] = np.cross(M[:3, 2], side); steel.append((xform(b[0], X), b[1], b[2]))
def spring(a, b, R, w, turns): t = np.linspace(0, 1, int(turns*16)); M = frame(b-a); c = a+(b-a)*t[:, None]; g = t*turns*2*np.pi; k = np.minimum(1, np.minimum(t, 1-t)*14); return tube(c+(M[:3, 0]*np.cos(g)[:, None]+M[:3, 1]*np.sin(g)[:, None])*(R*k)[:, None], w, 6)
d = (EL-J0)/np.linalg.norm(EL-J0); up = np.cross(side, d); steel += [spring(J0+d*.02+up*.014*s_, J0+d*.150+up*.006*s_, .0048, .00075, 34) for s_ in (-1, 1)]
from scipy.interpolate import splprep, splev
def cord(pts, n=160, r_=.0027): q = np.array(pts, float); tck, _ = splprep(q.T, s=0, k=3); return tube(np.array(splev(np.linspace(0, 1, n), tck)).T, r_, 10, uvlen=.02)
top = (SH @ np.array([.018, 0, .131, 1.]))[:3]; u2 = np.array([0, 0, 1.]); h2 = hd/np.linalg.norm(hd); back = np.array([.35, .9, 0])
cable = [cord([top, top+[.030, .010, .030], NK-h2*.075+u2*.020, NK-h2*.15+u2*.004, EL-(-h2)*.05+u2*.014, EL+back*.020+u2*.012, EL+back*.024-u2*.05, EL-d*.13+back*.010, J0+d*.13+back*.012, J0+back*.036+u2*.03, B+back*.060+u2*.012, B+back*.085+u2*.0032, B+[-.010, .110, .0032], B+[-.030, .128, .0034], B+[-.034, .140, -.006], B+[-.036, .146, -.10], B+[-.05, .15, -.45], B+[-.09, .16, -.70]], 260)]
lamp = [part(shade, 'enamel'), dict(**part(inside, 'inner')), part(dark, 'black'), part(steel, 'steel'), part(rubber, 'rubber'), part(base, 'enamel_base'), part(cable, 'cable')]
save_asset(HERE+'/lamp.npz', dict(lamp=lamp)); save_asset(HERE+'/desk.npz', dict(top=[part([m], 'top') for m in desk], body=[part(under, 'body'), part(knobs, 'knob'), part(dirt, 'dirt')])); np.savez(HERE+'/lamp_info.npz', bulb=bulb, ax=ax, EL=EL, J0=J0, NK=NK, J1=J1, SH=SH)
print('bulb', bulb, 'tris', sum(len(q['I']) for q in lamp), sum(len(m[1]) for m in desk))
