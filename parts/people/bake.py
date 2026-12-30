"""build time: poses, dressing, baking to assets/<name>.npz. used by build.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, time, math; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, figure as f, wear as w, trims as t
from figure import A, unit, BI, rx, ry, rz, eul
from wear import shirt, vest, trousers, frock, hairdo, paint, eyes, HAIR, TONE
from trims import Cloth, band, limbband, panel, edge_band, Collar, shoe, helmet, rbox
from lume import fbm, tube, xform, lathe
OUT = os.path.dirname(os.path.abspath(__file__))+'/assets/'; INFO = {}
FPS = 24
def make(name, B, gs, pose, trim=None, tone='brown', hair='short', haircol='black', beard=None, shoes='sneaker', shoecol={}, props=(), hat=False, loop=0, wind=None, levels=1, cell=.0095, headcell=.0052, shoecell=.0075, detail=.6, solid=None, sub=14, seed=0, seat=0., warm=(1.1, 1.0), speed=0., browk=.8, info=None, earrings=False, iris=(.10, .06, .04), eyesub=2, near=False, cap=None, gaze=(0, 0), floor=None, clip=None, step=1, extra=None, handpath=None):
    T0 = time.time(); posef = pose if callable(pose) else (lambda s, p=pose: p); W = wind or (lambda P, s: np.zeros_like(P)); hc = HAIR[haircol]
    if clip: Y = f.simulate(B, gs, posef, clip[0], clip[1], FPS, sub, warm, W, solid=solid, floor=floor); Y = [y[::step] for y in Y]; ts = clip[0]+np.arange(len(Y[0]))*step/FPS
    elif loop:
        X = f.simulate(B, gs, posef, 0., loop*1.35/FPS, FPS, sub, warm, W, solid=solid, floor=floor); n = loop; m = int(.35*n); Y = []
        for x in X: y = x[m:m+n].copy(); q = min(m, n//3); k = np.linspace(0, 1, q+2)[1:-1][:, None, None]; y[n-q:] = y[n-q:]*(1-k)+x[m-q:m]*k; Y.append(np.roll(y, m, 0)[::step])
        ts = np.arange(0, n, step)/FPS
    else: Y = f.simulate(B, gs, posef, 0., 0., 30, sub, warm, W, still=True, solid=solid, floor=floor); ts = [0.]
    ps = [posef(s) for s in ts]; Ms = [B.mats(p) for p in ps]; cl = [Cloth(g, x, levels) for g, x in zip(gs, Y)]
    for i, c in enumerate(cl):      # hide what is well under an outer layer
        hid = np.zeros(len(c.R), bool)
        for o in gs[i+1:]:
            cu = o.cuts; o.cuts = [a for a in cu if a[0] != 'front']; h = o.cut(c.R, c.dom) < -.007*B.k; o.cuts = [a for a in cu if a[0] == 'front']
            if o.cuts: h &= o.cut(c.R, c.dom) < -(.13 if loop else .10)*B.k
            o.cuts = cu; hid |= h & np.isin(c.dom, [BI[b] for b in o.only]+([BI[a+n] for a in ('thigh', 'shank') for n in 'RL'] if o.Qg[-1, 0] == 2 else [BI['thighR'], BI['thighL']]))
        c.Tv = c.T[~hid[c.T].all(1)]; c.hid = hid
    for i, c in enumerate(cl):      # an inner layer never stands further off the skin than the layer over it
        lim = np.full(len(c.R), 9.)
        for o in gs[i+1:]:
            cu = o.cuts; o.cuts = [a for a in cu if a[0] != 'front']; e = np.clip(-o.cut(c.R, c.dom)/(.02*B.k), 0, 1); o.cuts = cu; e = np.where(np.isin(c.dom, [BI[b] for b in o.only]+([BI[a+n] for a in ('thigh', 'shank') for n in 'RL'] if o.Qg[-1, 0] == 2 else [BI['thighR'], BI['thighL']])), e, 0); lim = np.where(e > 0, np.minimum(lim, o.thick-.007+.05*(1-e)), lim)
        j = np.flatnonzero(lim < 1)
        if len(j) == 0: continue
        for k, M in enumerate(Ms):
            Q = B.shapes(M); q = c.X[k][j]; d = f.sdf(q, Q)-lim[j]; c.X[k][j] = q-np.maximum(d, 0)[:, None]*f.grad(q, Q)
        c.N = np.stack([f.normals(q, c.T) for q in c.X])
    sew = trim(B, cl) if trim else []; sew = [q for s in sew for q in (s if isinstance(s, list) else [s])]
    for s in sew: s.Ms = Ms
    sh = []; H = 0.
    for n in ('RL' if shoes else ''): q, H = shoe(B, n, shoes, shoecell, **shoecol); sh += q
    (bp, bf, bw, bd), (hp, hf) = f.flesh(B, cell, gs, .03*B.k, headcell); top = dict(sneaker=.075, boot=.17, leather=.075, flat=.030, heel=.03).get(shoes, 0)*B.k; foot = np.isin(bd, [BI['footR'], BI['footL'], BI['shankR'], BI['shankL']]) & (bp[:, 2] < top)
    if shoes == 'flat': foot &= ~((bp[:, 2] > .045*B.k) & (bp[:, 1] < .10*B.k))
    bf = bf[~foot[bf].all(1)]; kw = dict(beard=None if beard is None else HAIR[beard], browcol=np.array(hc)*browk); bp, bf, bw, bd = f.compact(bp, bf, bw, bd); C0 = paint(bp, B, bd, tone, **kw); C0 = nails(B, bp, bd, C0); bt = f.tris(bp, bf)
    rigid = headparts(B, tone, hair, haircol, beard, cap, hat, earrings, near, headcell, detail, seed, eyesub, iris, gaze, browk, (hp, hf))
    rigid += sh+list(props); frames = []
    for i, (p, M) in enumerate(zip(ps, Ms)):
        out = []; q = f.project(f.skin(bp, bw, M), B.shapes(M), 0., .012*B.k, 2); out.append(dict(mat='skin', P=q, T=bt, C=C0))
        for g, c in zip(gs, cl):
            out.append(dict(mat=g.mat, P=c.X[i], T=c.Tv, UV=c.UV))
            for L in c.loops:
                if c.hid[L].any() or g.hem <= 0: continue
                k = 6; q = hem(c.X[i][L], c.N[i][L], g.hem, k); r = np.arange(len(L)*k).reshape(-1, k); a, b = r, np.roll(r, -1, 0); a1, b1 = np.roll(a, -1, 1), np.roll(b, -1, 1); out.append(dict(mat=g.mat, P=q, T=np.concatenate([np.stack([a, b, b1], -1).reshape(-1, 3), np.stack([a, b1, a1], -1).reshape(-1, 3)]), UV=np.repeat(c.UV[L], k, 0)))
        for s in sew: out += s.parts(i)
        if extra: out += extra(B, M, cl)
        for r in rigid:
            P = np.asarray(r['P'], float)
            if r.get('toe'): P = toes(B, P, r['bone'][-1], float(np.max(p['b'+r['bone'][-1]])))
            if (loop or clip) and r.get('bone') == 'head': out.append(dict(r, P=P, rig=1)); continue
            if 'world' in r: P = xform(P, r['world']); P = xform(P, M[BI[r['held']]]@np.linalg.inv(Ms[0][BI[r['held']]])) if 'held' in r else P
            else: P = xform(P, M[BI[r['bone']]])
            out.append(dict(r, P=P))
        frames.append(out)
    save(name, frames, 0 if seat else H, loop, speed, seat, dict(info or {}, t0=clip[0] if clip else 0., step=step), None if not (loop or clip) else np.array([M[BI['head']] for M in Ms]), [None if hp_ is None else np.array([hp_(s) for s in ts]) for hp_ in [handpath]][0]); 
    print('%-14s %3d frames %6d triangles %5.0f s' % (name, len(frames), sum(len(q['T']) for q in frames[0]), time.time()-T0), flush=True)
def headparts(B, tone, hair, haircol='black', beard=None, cap=None, hat=False, earrings=False, near=False, headcell=.0052, detail=.6, seed=0, eyesub=2, iris=(.10, .06, .04), gaze=(0, 0), browk=.8, hm=None):
    hc = HAIR[haircol] if isinstance(haircol, str) else haircol
    if hm is None: _, hm = f.flesh(B, .02, (), .03, headcell)
    hp, hf = hm; out = [dict(mat='skin', P=hp, T=f.tris(hp, hf), C=paint(hp, B, np.full(len(hp), BI['head']), tone, beard=None if beard is None else HAIR[beard], browcol=np.array(hc)*browk, near=near), bone='head')]; e = eyes(B, iris, eyesub, gaze=gaze); out.append(dict(mat='eye', P=e[0], T=e[1], C=e[2], bone='head'))
    if B.mouth.o > .001: e = w.teeth(B); out.append(dict(mat='teeth', P=e[0], T=e[1], C=e[2], bone='head'))
    if near: e = w.brows(B, np.array(hc)*browk, seed); out.append(dict(mat='hair', P=e[0], T=e[1], C=e[2], bone='head'))
    if hair: h = hairdo(B, hair, hc, detail if not near else 1., seed, near); out.append(dict(mat='coils' if hair in ('studio', 'afro', 'bunches', 'crop', 'puff') or (near and hair == 'short') else 'hair', P=h[0], T=h[1], C=h[2], bone='head'))
    if hat: out += helmet(B, hat)
    if cap: e = w.knitcap(B); out.append(dict(mat=cap if cap != 'cap' else 'knit_cap', P=e[0], T=e[1], UV=e[2], bone='head'))
    if earrings:
        for m in (1, -1): p, q, _ = lathe(np.array([(.0001, .004), (.0035, .002), (.0045, -.004), (.0045, -.022), (.0035, -.028), (.0001, -.0295)]), 12)[:3]; out.append(dict(mat='gold', P=p+B.HC+B.hs*A(m*.0835, -.006, -.044), T=q, bone='head'))
    return out
def hem(p, N, r, k): t_ = np.roll(p, -1, 0)-np.roll(p, 1, 0); t_ /= np.linalg.norm(t_, axis=1, keepdims=True)+1e-9; v = np.cross(t_, N); v /= np.linalg.norm(v, axis=1, keepdims=True)+1e-9; a = np.arange(k)*2*np.pi/k; return (p[:, None]+r*(.55*N[:, None]*np.cos(a)[None, :, None]+3.2*v[:, None]*np.sin(a)[None, :, None])).reshape(-1, 3)
def toes(B, P, n, ang):
    if abs(ang) < .5: return P
    W = B.J['foot'+n]; fl = .150*B.H/.258; y0 = W[1]+.108*fl; k = np.clip((P[:, 1]-y0)/(.035*fl)+.5, 0, 1); a = np.radians(ang)*k; y, z = P[:, 1]-y0, P[:, 2]-.012; Q = P.copy(); Q[:, 1] = y0+np.where(k > 0, y*np.cos(a)-z*np.sin(a), y); Q[:, 2] = .012+np.where(k > 0, y*np.sin(a)+z*np.cos(a), z); return Q
def nails(B, P, dom, C):
    C = C.copy()
    for s, m in (('R', 1), ('L', -1)):
        d, th, pn, W = B.hand[s]; q = B.LH/.182
        for b, a0, a1, r in B.fing[s]:
            e = a1-unit(a1-a0)*q*.0045-pn*r*.9; l = P-e; ax = unit(a1-a0); sd = np.cross(ax, pn); k = np.exp(-((l@ax)/(q*.0062))**4-((l@sd)/(q*.0050))**4-((l@pn)/(q*.005))**4); C += (np.clip(C*1.25+A(.10, .04, .035), 0, 1)-C)*k[:, None]*.35
    return np.clip(C, 0, 1)
def pack(L):
    k = np.r_[0, np.cumsum([len(q['P']) for q in L])]; o = dict(P=np.concatenate([q['P'] for q in L]).astype(np.float32), T=np.concatenate([np.asarray(q['T'])+a for q, a in zip(L, k)]).astype(np.uint32))
    if any('UV' in q for q in L): o['UV'] = np.concatenate([q['UV'] if 'UV' in q else np.zeros((len(q['P']), 2)) for q in L]).astype(np.float32)
    if any('C' in q for q in L): o['C'] = (np.concatenate([q['C'] if 'C' in q else np.ones((len(q['P']), 3)) for q in L])*255+.5).clip(0, 255).astype(np.uint8)
    return o
def save(name, frames, H, loop, speed, seat, info, MH=None, hands=None):
    rig = [q for q in frames[0] if q.get('rig')]; frames = [[q for q in fr if not q.get('rig')] for fr in frames]
    mats = list(dict.fromkeys(q['mat'] for q in frames[0])); D = dict(mats=np.array(mats), loop=loop, speed=speed); k0 = {}
    for j, m in enumerate(mats):
        L = [i for i, q in enumerate(frames[0]) if q['mat'] == m]; k = np.r_[0, np.cumsum([len(frames[0][i]['P']) for i in L])]; F0 = [frames[0][i] for i in L]; T = np.concatenate([np.asarray(q['T'])+a for q, a in zip(F0, k)]); X = np.stack([np.concatenate([fr[i]['P'] for i in L]) for fr in frames])+A(0, 0, H); used, T2 = np.unique(T, return_inverse=True); T = T2.reshape(-1, 3); X = X[:, used]; D['%dT' % j] = T.astype(np.uint32); D['%dX' % j] = X.astype(np.float32) if len(X) == 1 else np.round((X-A(0, 0, .9))*2.4e4).astype(np.int16)
        if any('UV' in q for q in F0): D['%dUV' % j] = np.concatenate([q['UV'] if 'UV' in q else np.zeros((len(q['P']), 2)) for q in F0])[used].astype(np.float32)
        if any('C' in q for q in F0): D['%dC' % j] = (np.concatenate([q['C'] if 'C' in q else np.ones((len(q['P']), 3)) for q in F0])[used]*255+.5).clip(0, 255).astype(np.uint8)
    if rig:
        hm = list(dict.fromkeys(q['mat'] for q in rig)); D['hmats'] = np.array(hm); MH = MH.copy(); MH[:, 2, 3] += H; D['MH'] = MH
        for j, m in enumerate(hm): D.update({'H%d%s' % (j, a): b for a, b in pack([q for q in rig if q['mat'] == m]).items()})
    if hands is not None: D['hands'] = hands+A(0, 0, H)
    for a, b in info.items(): D['info_'+a] = np.asarray(b, float)
    np.savez(OUT+'raw/'+name+'.npz', **D)
# ------------------------------------------------------------------ hands and poses. everything in the figure's own space: x its right, y forward, z up
def palm(n, d, up): """hand direction d, palm facing direction up -> the thumb vector"""; m = 1 if n == 'R' else -1; d = unit(d); pn = unit(np.asarray(up, float)-d*(d@np.asarray(up, float))); return np.cross(d, pn)*m
def hand(q, n, W, d=None, face=None, curl=.3, spread=.1, elbow=None, index=0.):
    q['h'+n] = A(*W); q['c'+n] = A(curl, spread); q['x'+n] = A(index)
    if d is not None: q['d'+n] = unit(d); q['q'+n] = palm(n, d, face if face is not None else (0, 0, -1))
    if elbow is not None: q['e'+n] = A(*elbow)
    return q
def hip(q, B, n): m = 1 if n == 'R' else -1; k = B.k; z = B.J['pelvis'][2]+.075*k; return hand(q, n, (m*(.205*k*B.wt**.5), -.005*k, z+.045*k), (-m*.35, .75, -.62), (-m*1, -.35, -.1), .30, .2, (m*1, -.75, -.1))
def side(q, B, n, y=.03, out=.055): m = 1 if n == 'R' else -1; k = B.k; S = B.J['uarm'+n]; return hand(q, n, S+A(m*out*k, y*k, -(B.L1+B.L2)*.972), (m*.02, .12, -1), (-m*1, -.25, 0), .32, .06, (m*.5, -1, -.1))
def weightleg(q, B, n='R', dx=.03): """stand on leg n, the other one a little bent and turned out"""; m = 1 if n == 'R' else -1; k = B.k; o = 'L' if n == 'R' else 'R'; q['root'] = q['root']+A(m*dx*k, 0, -.012*k); q['rp'] = A(q['rp'][0], -m*3.5, q['rp'][2]); q['sp'] = q['sp']+A(0, m*5., 0); q['f'+o] = B.J['foot'+o]+A(-m*.035*k, .09*k, 0); q['t'+o] = A(m*16., 0, 0); q['f'+n] = B.J['foot'+n]*A(.9, 1, 1); q['t'+n] = A(-m*6., 0, 0); return q
def sit(B, z=.45, lean=0, reach=.46, spread=.10, sp=(4, 0, 0), hd=(0, 0, 0), foot=0., deep=0.):
    """hips over the origin, on a seat of height z. foot: height of the floor"""
    k = B.k; q = B.stand(root=A(0, -deep, z+.092*B.g), rp=A(-lean, 0, 0), sp=A(*sp), hd=A(*hd))
    for n, m in (('R', 1), ('L', -1)): q['f'+n] = A(m*(.08+spread*.5)*k, reach*k, foot+B.J['footR'][2]); q['k'+n] = A(m*spread, 1, .8); q['t'+n] = A(-m*9, 0, 0)
    return q
def seatpad(z=.45, back=None): R = [t.ell((0, 0, z-.10), (.42, .27, .10), .02)]; return np.array(R+([] if back is None else [back]))
from scipy.interpolate import PchipInterpolator
def walk(B, n=26, speed=1.18, arm=21., lean=3., bias=4., look=0., side_=(1., 1.), hold=None):
    """a full stride in n frames. returns pose(t)"""
    TT = n/FPS; st = speed*TT; k = B.k; fl = .150*B.H/.258; az = B.J['footR'][2]; ph = np.linspace(0, 1, 97)[:-1]; ang = PchipInterpolator([-.15, -.05, 0, .07, .20, .38, .50, .62, .72, .86, .95, 1., 1.07], [0, -14, -20, -2, 0, 3, 20, 56, 46, 2, -14, -20, -2])
    def ankle(p):
        p = p % 1.; th = float(ang(p)); b0 = .035*k+st*.31+.118*fl-.02*k
        if p < .62: y = b0-st*p; lift = 0.
        else: u = (p-.62)/.38; y = b0-st*.62+st*.62*(u-math.sin(2*math.pi*u)/(2*math.pi)*.85); lift = .030*k*math.sin(math.pi*u)**1.5
        a = A(0, -.118*fl, az)
        if th > 0: a = rx(-th)@(a-A(0, 0, .012))+A(0, 0, .012)
        else: h_ = A(0, -.158*fl, 0); a = rx(-th)@(a-h_)+h_
        return A(0, y, lift)+a, th
    LL = (B.T1+B.T2)*.988; hz = B.J['pelvis'][2]-B.J['thighR'][2]; zz = []
    for p in ph:
        z = []
        for o in (0, .5): a, th = ankle(p+o); z.append(a[2]+math.sqrt(max(LL**2-a[1]**2, .01)) if ((p+o) % 1) < .64 else 9)
        zz.append(min(z))
    zz = np.array(zz); from scipy.ndimage import gaussian_filter1d as gf, minimum_filter1d as mf; zz = gf(mf(zz, 5, mode='wrap'), 3, mode='wrap')
    def pose(s):
        p = (s/TT) % 1; q = B.stand(); c = 2*math.pi*p; sw = .018*k*math.cos(c-2*math.pi*.30); q['root'] = A(sw, 0, float(np.interp(p, np.r_[ph, 1], np.r_[zz, zz[0]]))+hz); q['rp'] = A(lean*.4, -2.4*math.cos(c-2*math.pi*.25), 5.5*math.cos(c)); q['sp'] = A(lean, 2.6*math.cos(c-2*math.pi*.25), -12.5*math.cos(c)); q['hd'] = A(-lean*.5, 0, 7*math.cos(c)+look)
        for n_, m, o in (('R', 1, 0.), ('L', -1, .5)):
            a, th = ankle(p+o); q['f'+n_] = a+A(m*.050*k, 0, 0); q['t'+n_] = A(-m*6., th, 0); u = (p+o) % 1; q['b'+n_] = A(min(max(th, 0)*.85, 45)*(1 if u < .62 else max(0, 1-(u-.62)/.12))); q['k'+n_] = A(m*.06, 1, 0); r = side_[0 if m > 0 else 1]; a = math.radians(-arm*r*math.cos(c+2*math.pi*o)+bias); rc = (B.L1+B.L2)*(.968-.05*max(math.sin(a), 0)); M = B.solve(dict(q)); S = M['uarm'+n_][:3, 3]; hand(q, n_, S+rc*A(m*.10, math.sin(a), -math.cos(a)), (m*-.02, math.sin(a+.35), -math.cos(a+.35)), (-m*1, -.3, 0), .36, .04, (m*.35, -1, -.15))
        if hold: hold(q, p)
        return q
    return pose, st/TT
# ------------------------------------------------------------------ clothes made of the pieces
def closed(L): return lambda B, cl: L(B, *cl)
def hivis(B, v, both=True, sleeves=False, col='reflex'):
    J, k = B.J, B.k; o = A(0, 0, 0); zs = [J['lumbar'][2]+.02*k, J['chest'][2]+.035*k]; out = []
    for z in zs: out += [band(v, (0, 0, z), (0, 0, 1), (0, 1, 0), 0, 360, .050*k, col, n=110)]
    for m in (1, -1): out += [band(v, (m*.092*k, 0, J['chest'][2]+.10*k), (m, 0, 0), (0, 0, 1), -118, 118, .045*k, col, n=70)]
    if sleeves: out += [limbband(v, B, l+n, q, .05*k, col) for n in 'RL' for l, q in (('farm', .22), ('uarm', .62))]
    return out
def front(c, B, mat, wid=.03, zip_='zipper', z0=None, z1=None):
    """closed front: placket with a zip"""
    J, k = B.J, B.k; z0 = z0 if z0 is not None else J['pelvis'][2]-.03*k; z1 = z1 if z1 is not None else J['neck'][2]-.03*k; return [panel(c, -wid/2, wid/2, z0, z1, mat, nz=34, nx=3, off=.007, long_=True, stiff=5)]+([panel(c, -.004, .004, z0, z1-.01, zip_, nz=34, nx=2, off=.0095, long_=True, stiff=5)] if zip_ else [])
def pockets(c, B, mat, z=None, x=(.045, .135), h=.11, side_=1, flap=True):
    k = B.k; z = B.J['pelvis'][2]-.02*k if z is None else z; o = []
    for m in (1, -1): a, b = sorted((m*x[0]*k, m*x[1]*k)); o.append(panel(c, a, b, z, z+h*k, mat, side_, off=.0028)); flap and o.append(panel(c, a-.004, b+.004, z+h*k*.72, z+h*k*1.03, mat, side_, off=.0055))
    return o
def openfront(B, gap=.012, neck=.05, zb=None, hem=.03):
    """cut for an open jacket: slit half width gap, widening to a V above zb and a little towards the hem"""
    J, k = B.J, B.k; zb = J['chest'][2] if zb is None else zb; return ('front', gap*k, neck*k, zb, J['neck'][2]-.02*k, hem*k, J['pelvis'][2]-.10*k)
def lapels(c, B, mat, zb=None, wide=.062):
    J, k = B.J, B.k; zb = J['chest'][2]-.01*k if zb is None else zb; zt = J['neck'][2]-.028*k
    def wd(P): u = np.clip((P[:, 2]-zb)/(zt-zb), 0, 1); return k*(.012+wide*np.sin(np.clip(u*1.12, 0, 1)**.8*math.pi/2)*np.where(u > .93, np.clip(1-(u-.93)*5, .6, 1), 1))
    return edge_band(c, lambda P: (np.abs(P[:, 0]) < .10*k) & (P[:, 1] > .02*k) & (P[:, 2] > zb) & (P[:, 2] < zt), wd, mat, .0045, lambda p: np.stack([np.sign(p[:, 0]), 0*p[:, 0], .10+0*p[:, 0]], 1))
def workpants(B, c, knee=True, bandz=True, mat=None, col='reflex'):
    mat = mat or c.g.mat; o = []
    for n, m in (('R', 1), ('L', -1)):
        if bandz: o.append(limbband(c, B, 'shank'+n, .42, .05*B.k, col))
        J = B.J; z = J['thigh'+n][2]-.235*B.k; x = J['thigh'+n][0]+m*.012*B.k; O = lambda a, b: None
        g = np.stack(np.meshgrid(np.linspace(-.065, .065, 10)*B.k, np.linspace(-.08, .08, 10)*B.k, indexing='ij'), -1); P = np.stack([np.zeros(g.shape[:2])+x, g[..., 0], z+g[..., 1]], -1).reshape(-1, 3); o.append(t.Sewn(c, t.ray(c.g, P, np.tile(A(m, 0, 0), (100, 1))).reshape(10, 10, 3), mat, .006))
    return o
def tablet(B, n, c, d, up, size=(.105, .150, .0045), held=None):
    """slab at world point c, long side along d, screen towards up"""
    p, q = rbox((size[0], size[1], size[2])); M = f.frame(c, up, d); s = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*(A(size[0], size[1])-.008); return [dict(mat='graphite', P=p, T=q, world=M, **({'held': held} if held else {})), dict(mat='screen', P=np.c_[s, np.full(4, size[2]+.0006)], T=np.array([[0, 1, 2], [0, 2, 3]]), UV=np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]), world=M, **({'held': held} if held else {}))]

def grip(q, B, n, G, d, face, curl=.95, elbow=None):
    """close the hand round something thin that passes through point G"""
    k = B.LH/.182; d = unit(d); pn = unit(np.asarray(face, float)-d*(d@np.asarray(face, float))); return hand(q, n, A(*G)-d*.082*k-pn*.030*k, d, face, curl, 0., elbow)
def palmat(q, B, n, C, d, face, **kw): k = B.LH/.182; d = unit(d); return hand(q, n, A(*C)-d*.078*k, d, face, **kw)
def tiptoe(q, B, n, th):
    fl = .150*B.H/.258; az = B.J['foot'+n][2]; a = A(0, -.118*fl, az-.012); q['f'+n] = A(*q['f'+n])+(rx(-th)@a-a); q['t'+n] = A(q['t'+n][0], th, 0); q['b'+n] = A(th*.9); return q
def drape(B, pose, x, y, z0, cell, mat, steps=1500, thick=.008, skip=()):
    """a light sheet let fall onto a lying body. table top z = 0"""
    M = B.mats(pose); pr = B.pr; B.pr = [q for q in pr if q[7] == 0 and f.BONES[q[0]][:-1] not in ('uarm', 'farm', 'farmT', 'hand', 'f1', 'f2', 'f3', 'f4', 'g1', 'g2', 'g3', 'g4', 'th', 'thd') and f.BONES[q[0]] not in ('head', 'neck')]; Q = B.shapes(M); B.pr = pr
    nx, ny = int((x[1]-x[0])/cell)+1, int((y[1]-y[0])/cell)+1; X, Y = np.meshgrid(np.linspace(*x, nx), np.linspace(*y, ny), indexing='ij'); i = np.arange(nx*ny).reshape(nx, ny); F = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4); r = np.random.default_rng(3); P = np.stack([X, Y, 0*X+z0+.02*np.sin(9*X+4*Y)], -1).reshape(-1, 3); T = f.tris(P, F)
    E = np.concatenate([np.stack([i[:-1], i[1:]], -1).reshape(-1, 2), np.stack([i[:, :-1], i[:, 1:]], -1).reshape(-1, 2), np.stack([i[:-1, :-1], i[1:, 1:]], -1).reshape(-1, 2), np.stack([i[1:, :-1], i[:-1, 1:]], -1).reshape(-1, 2)]); nb = len(E); E = np.concatenate([E, np.stack([i[:-2], i[2:]], -1).reshape(-1, 2), np.stack([i[:, :-2], i[:, 2:]], -1).reshape(-1, 2)]); L = np.linalg.norm(P[E[:, 0]]-P[E[:, 1]], axis=1); L[:nb] *= 1.035; ce = np.where(np.arange(len(E)) < nb, 2e-9, 5e-7); k = r.permutation(len(E)); E, L, ce = E[k], L[k], ce[k]; x_, v = P.copy(), np.zeros_like(P); no = np.zeros(0, int)
    for s in range(steps//50): f._cloth(x_, v, np.ones(len(P)), E, L, ce, T, Q, Q, no, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), 50, 1/360., thick, .45, np.zeros_like(P), 1.1, 1.2, 9.81, .006)
    S, F2 = t.subdiv(F, len(P)); q = S@x_; UV = S@np.stack([X.ravel(), Y.ravel()], 1); T2 = np.concatenate([F2[:, [0, 1, 2]], F2[:, [0, 2, 3]]]); n = f.normals(q, T2); lp = f.loops(f.boundary(F2)); return q, T2, UV, n, lp
