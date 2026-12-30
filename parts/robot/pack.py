"""raw meshes + turned parts, screws, print, light -> robot0.npz robot1.npz robot2.npz (one entry per part, split by material). python3 pack.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, ROOT+'/lume', ROOT]
import numpy as np, shapes as X, skel as K, lume; from sdf import *; from lume import lathe, smooth_normals, TRS, tube, fbm; from film import kit
E3 = np.eye(3); CHS = lambda p: X.CH(p)-X.ch_step(p)
def lat(prof, n=40, crease=True):
    """turned part with crisp edges: normals per segment, small bevels must be in the profile"""
    P, I, UV = lathe(prof, n); N = smooth_normals(P, I); a = n+1; m = len(prof); q = N.reshape(a, m, 3); q[0] = q[-1] = (q[0]+q[-1])/np.linalg.norm(q[0]+q[-1], axis=1, keepdims=True).clip(1e-9); return P, I, q.reshape(-1, 3), UV
def orient(n, up=(0, 0, 1)):
    n = np.asarray(n, float)/np.linalg.norm(n); u = np.asarray(up, float); x = np.cross(u, n); x = np.cross((0, 1, 0), n) if np.linalg.norm(x) < 1e-3 else x; x /= np.linalg.norm(x); M = np.eye(4); M[:3, 0] = x; M[:3, 1] = np.cross(n, x); M[:3, 2] = n; return M
def at(M, p): M = M.copy(); M[:3, 3] = p; return M
def hitf(f, o, d, far=.4):
    """march to the surface of f from o along d. returns points, normals"""
    o = np.atleast_2d(o).astype(np.float32); d = np.broadcast_to(np.asarray(d, np.float32), o.shape); t = np.zeros(len(o), np.float32)
    for _ in range(80): t += np.clip(f(o+d*t[:, None]), -.004, .02)*.8
    p = o+d*t[:, None]; e = 2e-4; G = np.stack([f(p+E3[i].astype(np.float32)*e)-f(p-E3[i].astype(np.float32)*e) for i in range(3)], -1); return p, G/np.linalg.norm(G, axis=1, keepdims=True)
class Out:
    def __init__(s): s.d = {}
    def add(s, part, mat, P, I, N=None, UV=None, C=None, M=None):
        P = np.asarray(P, float); N = smooth_normals(P, I) if N is None else np.asarray(N, float)
        if M is not None: P = P @ M[:3, :3].T+M[:3, 3]; N = N @ np.linalg.inv(M[:3, :3]); N /= np.linalg.norm(N, axis=1, keepdims=True).clip(1e-12)
        s.d.setdefault(part, {}).setdefault(mat, []).append((P.astype(np.float32), np.asarray(I, np.uint32), N.astype(np.float32), np.zeros((len(P), 2), np.float32) if UV is None else np.asarray(UV, np.float32), np.ones((len(P), 3), np.float32) if C is None else np.asarray(C, np.float32)))
    def save(s, path):
        o = {}
        for n, ms in s.d.items():
            o[n] = []
            for m, L in ms.items(): k = np.r_[0, np.cumsum([len(x[0]) for x in L])]; o[n].append(dict(mat=m, P=np.concatenate([x[0] for x in L]), I=np.concatenate([x[1]+np.uint32(k[i]) for i, x in enumerate(L)]), N=np.concatenate([x[2] for x in L]), UV=np.concatenate([x[3] for x in L]), C=(np.clip(np.concatenate([x[4] for x in L]), 0, 1)*255+.5).astype(np.uint8)))
        lume.save_asset(path, o); print(os.path.basename(path), {n: sum(len(q['I']) for q in v) for n, v in o.items()}); return o
def raw(out, n, lod, frame=None, dst=None, low=False):
    D = np.load(HERE+'/raw/%s.npz' % (('low_' if low else '')+n))
    for k in sorted({q.rsplit('|', 1)[0] for q in D.files}):
        _, i, m, l = k.split('|')
        if int(l) != lod: continue
        P, N, I, ao = D[k+'|P'], D[k+'|N'], D[k+'|I'], D[k+'|A']; c = np.ones((len(P), 3))
        if m in ('shell', 'accent', 'shell_d'):
            c = (np.array([.66, .63, .58])+(1-np.array([.66, .63, .58]))*np.clip(ao*1.1, 0, 1)[:, None]**.8)
            if n in ('foot', 'toe', 'shin'): z = P[:, 2]+(K.ANKLE if n != 'shin' else K.SHIN+K.ANKLE); w = np.clip(1-z/.15, 0, 1)**.8*(.85+.8*fbm(P*38, 4)); c = c*(1-np.clip(w, 0, .85)[:, None]*(1-np.array([.62, .55, .45])))
        out.add(dst or n, m, P, I, N, None, c, frame)
ring = lambda r, h, b, n=5: [(r+b*math.cos(a), h/2*math.sin(a)*1.0) for a in np.linspace(-math.pi/2, math.pi/2, n*2+1)]
SCREW = [(.0, -.0004), (.0019, -.0004), (.00195, .0010), (.0028, .0011), (.0035, .0007), (.0037, 0), (.0037, -.002)][::-1]
def screw(o, part, f, p, d, s=1.):
    q, n = hitf(f, p, d); M = at(orient(n[0]), q[0]+n[0]*.0002) @ np.diag([s, s, s, 1]); P, I, N, U = lat(SCREW, 26); o.add(part, 'metal', P, I, N, U, None, M); P, I, N, U = lat([(.0019, .0002), (0, .0002)], 6); o.add(part, 'dark', P, I, N, U, None, M); P, I, N, U = lat([(.0037, .00005), (.0047, .00002)], 26); o.add(part, 'gap', P, I, N, U, None, M)
def capx(o, part, x, r, c=(0, 0), sides=(1, -1), n=48, f=1.):
    """brushed cover on a joint, axis x"""
    pr = [(r, -.001), (r, .0010*f), (r*.965, .0016*f), (r*.74, .0017*f), (r*.70, .0009*f), (r*.42, .0009*f), (r*.38, .0015*f), (r*.20, .0015*f), (r*.17, .0004*f), (0, .0004*f)]; P, I, N, U = lat(pr, n)
    for s in sides: o.add(part, 'metal', P, I, N, U, None, at(orient((s, 0, 0)), (s*x, c[0], c[1])))
def ball(o, part, r, sx=1., n=40, lat_=10):
    a = np.linspace(-math.pi/2, math.pi/2, lat_*2+1); P, I, N, U = lat([(r*math.cos(t), r*math.sin(t)) for t in a], n); U = U*[round(r*2*math.pi/.020), r*math.pi/.020]; o.add(part, 'weave', P, I, N, U, None, at(orient((1, 0, 0)), (0, 0, 0)) @ np.diag([1, 1, sx, 1]))
def text(o, part, name, f, c, d, off=.00016, flip=1):
    D = np.load(HERE+'/raw/text.npz'); P, I = D[name+'|P'], D[name+'|I']; d = np.asarray(d, float); x = np.cross(d, (0, 0, 1)); x /= np.linalg.norm(x); u = np.cross(x, d); q = np.asarray(c)+P[:, :1]*x+P[:, 1:2]*u; p, n = hitf(f, q, d); o.add(part, 'print', p+n*off, I, n)
def extras(o, lod):
    hi = lod == 0; n = 72 if hi else 24
    # sleeves: ribs of the waist and neck
    for part, r, h, b, k in (('waistring', .0700, .0245, .0075, 1.), ('neckring', .0415, .0170, .0050, 1.)):
        P, I, N, U = lat(ring(r, h, b, 6 if hi else 2), n); U = U*[round(r*2*math.pi/.020), 1.4]; M = np.diag([1.16, .94, 1, 1.]) if part[0] == 'w' else np.diag([1, 1.04, 1, 1.])
        if hi: o.add(part, 'weave', P, I, N, U, None, M)
        else:
            for i in range(5 if part[0] == 'w' else 4): o.add('waist' if part[0] == 'w' else 'neck', 'weave', P, I, N, U, None, T3(0, 0, (-.050+.026*i) if part[0] == 'w' else -.006+.016*i) @ M)
    ball(o, 'elbow', .0365, .72, 40 if hi else 14, 10 if hi else 4); ball(o, 'wrist', .0185, 1., 32 if hi else 10, 8 if hi else 3); ball(o, 'ankle', .0315, .92, 40 if hi else 12, 9 if hi else 3); ball(o, 'kneeball', .0500, .72, 48 if hi else 14, 11 if hi else 4)
    m = 48 if hi else 16; capx(o, 'uarm', .0424, .0190, (0, -K.UPPER), n=m); capx(o, 'thigh', .0564, .0270, (0, -K.THIGH), n=m); capx(o, 'foot', .0330, .0110, n=m); capx(o, 'head', .0714, .0175, (-.012, .100), n=m)
    # face: the light line on the glass; status light
    g = 60 if hi else 14; u, v = np.meshgrid(np.linspace(-1, 1, g), np.linspace(-1, 1, 5)); a = u*.72; z = .1165+v*.0065+.0*u; oo = np.stack([np.sin(a)*.3, np.cos(a)*.3-.0, z], -1).reshape(-1, 3); dd = -np.stack([np.sin(a), np.cos(a), 0*a], -1).reshape(-1, 3); p, nn = hitf(lambda p: X.HD(p)+.0014, oo, dd); i = np.arange(g*5).reshape(5, g); I = np.r_[np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]][:, ::-1]; o.add('head', 'line', p+nn*.00022, I, nn, np.stack([u.ravel()*.5+.5, v.ravel()*.5+.5], 1))
    q, nq = hitf(CHS, (-.056, .3, .322), (0, -1, 0)); M = at(orient(nq[0]), q[0]); P, I, N, U = lat([(.0072, -.004), (.0070, -.0003), (.0062, .0001), (.0050, -.0002), (.0047, -.0016)], 36 if hi else 12); o.add('chest', 'metal', P, I, N, U, None, M); P, I, N, U = lat([(.0048, -.0016), (.0036, -.0006), (.0018, -.0001), (0, 0)], 30 if hi else 10); o.add('chest', 'led', P, I, N, U, None, M)
    if hi:
        for x in (-.0525, .0525):
            for z in (.207, .363): screw(o, 'chest', CHS, (x, -.3, z), (0, 1, 0))
        for s in (-1, 1): screw(o, 'chest', CHS, (s*.075, .3, .092), (0, -1, 0), .9); screw(o, 'pelvis', X.PV, (s*.055, .3, .045), (0, -1, 0)); screw(o, 'pelvis', X.PV, (s*.070, -.3, .055), (0, 1, 0)); screw(o, 'head', X.HD, (s*.030, -.3, .052), (0, 1, 0), .75)
        for y, z in ((.030, -.300), (-.030, -.300)): screw(o, 'thigh', X.TH, (.3, y, z), (-1, 0, 0))
        screw(o, 'shin', X.SN, (.3, -.020, -.322), (-1, 0, 0), .8); screw(o, 'uarm', X.UA, (.3, .022, -.215), (-1, 0, 0), .8); screw(o, 'uarm', X.UA, (0, -.3, -.120), (0, 1, 0), .8); screw(o, 'forea', X.FA, (.3, 0, -.105), (-1, 0, 0), .8)
        for z in (-.156, -.189): screw(o, 'foreb', X.FA, (.3, 0, z), (-1, 0, 0), .6)
        for s in (-1, 1): screw(o, 'palm', X.PM, (.2, s*.0265, -.050), (-1, 0, 0), .55); screw(o, 'palm', X.PM, (.2, s*.0105, -.022), (-1, 0, 0), .55)
        text(o, 'chest', 'serial', CHS, (0, -.3, .2130), (0, 1, 0)); text(o, 'chest', 'rate', CHS, (0, -.3, .2055), (0, 1, 0)); text(o, 'chest', 'warn', CHS, (0, -.3, .3645), (0, 1, 0)); text(o, 'chest', 'unit', CHS, (0, -.3, .285), (0, 1, 0)); text(o, 'chest', 'name', CHS, (.058, .3, .322), (0, -1, 0)); text(o, 'head', 'head', lambda p: X.HD(p)+.0050, (0, -.3, .100), (0, 1, 0))
        # finger pins
        pin = [(.0034, -.0012), (.0034, .0002), (.0031, .0005), (.0016, .0005), (.0013, .0001), (0, .0001)]
        for f in K.FN+('thumb',):
            b, L, r = K.FING[f] if f in K.FN else K.THUMB
            for i in range(2): r1 = r*(1-.06*(i+1)); P, I, N, U = lat(pin, 20); k = r1/.0098; [o.add(f+str(i), 'metal', P, I, N, U, None, at(orient((0, s, 0)), (0, s*(r1*.86+.00125), -L[i])) @ np.diag([k, k, 1, 1])) for s in (-1, 1)]
            if f in K.FN: P, I, N, U = lat(pin, 20); [o.add('palm', 'metal', P, I, N, U, None, at(orient((0, s, 0)), (b[0], b[1]+s*.0101, b[2]))) for s in (-1, 1)]
def T3(*a): return K.T(*a)
def belt(o, hi):
    """tool belt: webbing round the hips, buckle, pouches, a driver and a tape"""
    t = np.linspace(0, 2*math.pi, 97 if hi else 33); z0 = .030; R = []
    for a in t: d = np.array([math.sin(a), math.cos(a), 0]); q, n = hitf(X.PV, np.array([d*.3+[0, -.004, z0]]), -d); R.append(q[0]+d*.0035)
    R = np.array(R); D = R-[0, -.004, z0]; D /= np.linalg.norm(D, axis=1, keepdims=True); pr = [(-.001, -.021), (.0018, -.0215), (.0026, -.019), (.0026, .019), (.0018, .0215), (-.001, .021)]; m = len(pr); P = np.stack([R+D*a+[0, 0, b] for a, b in pr], 1).reshape(-1, 3); i = np.arange(len(t)*m).reshape(-1, m); I = np.r_[np.c_[i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()]]; N = smooth_normals(P, I); N = N*np.sign((N*np.repeat(D, m, 0)).sum(1).mean()); U = np.stack([np.repeat(np.linspace(0, 40, len(t)), m), np.tile(np.linspace(0, 2.4, m), len(t))], 1); o.add('belt', 'strap', P, I, N, U)
    def bx_(mat, c, h, a=0, b=.004): P, I, N = kit.bbox_n(h, b, 3 if hi else 1); o.add('belt', mat, P, I, N, None, None, TRS(c, (0, 0, a)))
    g = lambda a, off: (lambda k: R[k]+D[k]*off)(int(round((a % 360)/360*(len(t)-1))))
    bx_('metal', g(0, .005), (.026, .0035, .019), 0, .002); bx_('dark', g(0, .0085), (.017, .0015, .011), 0, .001)
    for a, w, h, dp in ((62, .034, .052, .019), (112, .030, .044, .021), (-70, .040, .058, .022), (180, .048, .040, .016)):
        c = g(a, dp+.002); bx_('pouch', c-[0, 0, .030], (w, dp, h), -a, .007); bx_('pouch', c+[0, 0, h-.030-.012]+np.array([math.sin(math.radians(a)), math.cos(math.radians(a)), 0])*.0022, (w+.0015, dp+.0012, .016), -a, .004); bx_('metal', c+[0, 0, h-.030-.022]+np.array([math.sin(math.radians(a)), math.cos(math.radians(a)), 0])*(dp+.0032), (.005, .0012, .005), -a, .001)
    c = g(-108, .020); P, I, N, U = lat([(.0, -.07), (.0065, -.07), (.008, -.06), (.007, .0), (.009, .006), (.0125, .014), (.0135, .05), (.012, .085), (.008, .090), (0, .091)], 24); o.add('belt', 'orange', P, I, N, U, None, TRS(c+[0, 0, -.002], (4, 3, 0)))
def props(o):
    # torch in the palm frame: z = handle axis (thumb end up), nozzle leaves at the thumb end and bends forward (y)
    P, I, N, U = lat([(0, -.075), (.012, -.075), (.0155, -.070), (.0165, -.05), (.0150, -.01), (.0165, .035), (.0175, .055), (.0150, .062), (0, .064)], 32); o.add('torch', 'dark', P, I, N, U); P, I, N, U = lat([(.0172, .052), (.0185, .054), (.0185, .060), (.0172, .062)], 32); o.add('torch', 'orange', P, I, N, U)
    a = np.linspace(0, 1.15, 12); pa = np.r_[[[0, 0, .055]], np.c_[0*a, .055*(1-np.cos(a)), .075+.055*np.sin(a)]]; e = pa[-1]; d = np.array([0, math.sin(1.15), math.cos(1.15)]); P, I, U = tube(np.r_[pa, [e+d*.03]], .0075, 20); o.add('torch', 'metal', P, I, None, U); P, I, N, U = lat([(.0075, 0), (.0115, .002), (.0120, .006), (.0112, .036), (.0085, .050), (.0068, .050), (.0066, .03)], 28); o.add('torch', 'copper', P, I, N, U, None, at(orient(d), e+d*.02)); P, I, U = tube([e+d*.05, e+d*.082], .0012, 8); o.add('torch', 'metal', P, I, None, U)
    c = np.array([[0, 0, -.07], [0, -.01, -.11], [.01, -.05, -.16], [.03, -.12, -.20], [.05, -.20, -.21]]); from scipy.interpolate import CubicSpline; P, I, U = tube(CubicSpline(range(5), c)(np.linspace(0, 4, 40)), .0062, 14); o.add('torch', 'rubber', P, I, None, U)
    P, I, N = kit.bbox_n((.0045, .118, .085), .0035, 3); o.add('tablet', 'shell', P, I, N); P, I, N = kit.bbox_n((.0006, .112, .079), .0004, 1); M = TRS((-.0045, 0, 0)); o.add('tablet', 'glass', P, I, N, None, None, M)      # in its own frame: x = thickness, screen faces -x, y wide, z high
def main():
    out = {}
    for lod in (0, 1):
        o = Out(); [raw(o, n, lod) for n in ('chest', 'head', 'pelvis', 'cap', 'uarm', 'forea', 'foreb', 'palm', 'thigh', 'hip', 'shin', 'knee', 'foot', 'toe')]
        if lod == 0: [raw(o, f+str(i), 0) for f in K.FN+('thumb',) for i in range(3)]
        else:
            for i in range(3):
                raw(o, 'index%d' % i, 1); raw(o, 'thumb%d' % i, 1); off = lambda f: np.array(K.FING[f][0])-[0, 0, sum(K.FING[f][1][:i])]
                for f in K.FN[1:]: raw(o, f+str(i), 1, K.T(off(f)-off('middle')), 'trio%d' % i)
        extras(o, lod); belt(o, lod == 0)
        if lod == 0: props(o)
        out[lod] = o.save(HERE+'/robot%d.npz' % lod)
    o = Out(); [raw(o, n, 2, None, None, True) for n in X.LOW]
    q = np.array([[-.075, 0, .1115], [.075, 0, .1115], [.075, 0, .1205], [-.075, 0, .1205]]); g = 9; u = np.linspace(-.7, .7, g); oo = np.r_[np.c_[np.sin(u)*.3, np.cos(u)*.3, 0*u+.1135], np.c_[np.sin(u)*.3, np.cos(u)*.3, 0*u+.1195]]; p, n = hitf(X.HD, oo, -np.c_[np.sin(np.r_[u, u]), np.cos(np.r_[u, u]), 0*np.r_[u, u]]); i = np.arange(g-1); o.add('head', 'line', p+n*.002, np.r_[np.c_[i, i+g, i+g+1], np.c_[i, i+g+1, i+1]], n, np.c_[np.r_[(u+.7)/1.4, (u+.7)/1.4], np.full(2*g, .5)]); out[2] = o.save(HERE+'/robot2.npz')
    f = K.fk(K.POSES['stand'])
    for l in (0, 1): c = lambda n: sum(len(q['I']) for q in out[l][n]); print('lod', l, 'unique', sum(c(n) for n in out[l]))
main()
