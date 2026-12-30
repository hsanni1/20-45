"""Building blocks for the bake: one facade bay (3.2 wide, 3.0 high, room 3.4 deep) with everything behind and in front of its window. Local axes: x along the facade, -y out to the street, z up, origin bottom centre."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys; sys.path.insert(0, ROOT+'/lume')
import numpy as np, os, math
from lume import *
HERE = os.path.dirname(os.path.abspath(__file__)); PPL = None
class Bld:
    """collects boxes and meshes by material, with vertex colours"""
    def __init__(self): self.d = {}
    def add(self, m, P, T, C): P = np.asarray(P, np.float32); C = np.broadcast_to(np.asarray(C, np.float32), (len(P), 3)); q = self.d.setdefault(m, [[], [], [], 0]); q[0].append(P); q[1].append(np.asarray(T)+q[3]); q[2].append(C); q[3] += len(P)
    def box(self, m, c, h, col, rz=0., rx=0.):
        s = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)*h; T = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        if rz or rx: s = xform(s, TRS((0, 0, 0), (rx, 0, rz)))
        self.add(m, s+np.asarray(c, float), T, col)
    def quad(self, m, a, b, c, d, col): self.add(m, [a, b, c, d], [[0, 1, 2], [0, 2, 3]], col)
    def tube(self, m, path, r, col, n=5): P, T, _ = tube(path, r, n); self.add(m, P, T, col)
    def parts(self, M): return [dict(P=np.vstack(q[0]), I=np.vstack(q[1]), C=np.vstack(q[2]), mat=M[k]) for k, q in self.d.items()]
def curtain(b, m, x0, x1, y, z0, z1, col, r, waves=9):
    n = max(6, int((x1-x0)*28)); x = np.linspace(x0, x1, n); w = .025*np.sin(np.linspace(0, waves*2*np.pi*(x1-x0), n)+r.uniform(0, 6))+.008*r.normal(size=n); P = np.vstack([np.c_[x, y+w, np.full(n, z0)], np.c_[x, y+w*.6, np.full(n, z1)]]); i = np.arange(n-1); T = np.vstack([np.c_[i, i+1, i+1+n], np.c_[i, i+1+n, i+n]]); s = (1+.25*np.sin(np.linspace(0, waves*2*np.pi*(x1-x0), n)))[:, None]; b.add(m, P, T, np.vstack([np.asarray(col)*s, np.asarray(col)*s]))
WARM = [(1., .62, .30), (1., .70, .42), (1., .78, .55), (1, .55, .24)]; COLD = [(.80, .92, 1.), (.90, 1., .92), (.72, .86, 1.)]
def bay(r, state, kind=0, who=-1, lod='m', ww=None, near=False):
    """state: dark | curtain | room | screen. kind 0 plain, 1 AC below, 2 balcony, 3 caged window, 4 wide office glass, 5 blank with pipe. who: person index or -1. returns Bld and the lamp/screen info for real lights"""
    global PPL
    b = Bld(); W, H, D = 1.6, 3.0, 3.4; info = {}; w = ww or {0: .80, 1: .78, 2: 1.0, 3: .75, 4: 1.46, 5: 0}[kind]; z0, z1 = {0: (.85, 2.35), 1: (.95, 2.35), 2: (.15, 2.4), 3: (.9, 2.3), 4: (.55, 2.75), 5: (0, 0)}[kind]
    if near: z0 = .75 if kind != 2 else .15; z1 = 2.45
    wall = np.array([1., 1., 1.]); dk = lambda a: wall*a
    if kind == 5: b.quad('wall', (-W, 0, 0), (W, 0, 0), (W, 0, H), (-W, 0, H), dk(1)); b.tube('wall', [(.9, -.07, 0), (.9, -.07, H)], .055, dk(.6)); return b, info
    # wall round the opening, with rain dirt under the sill
    for q in (((-W, 0), (-w, H)), ((w, 0), (W, H)), ((-w, z1), (w, H))): (xa, za), (xb, zb) = q; b.quad('wall', (xa, 0, za), (xb, 0, za), (xb, 0, zb), (xa, 0, zb), dk(1.))
    xs = np.linspace(-w, w, 9); d = 1-.45*r.random(9)**2
    P = np.vstack([np.c_[xs, 0*xs, 0*xs], np.c_[xs, 0*xs, 0*xs+z0]]); i = np.arange(8); b.add('wall', P, np.vstack([np.c_[i, i+1, i+10], np.c_[i, i+10, i+9]]), np.r_[(.5+.5*d), d][:, None]*wall)
    dr = .16
    for (a, c) in (((-w, z0), (-w, z1)), ((w, z1), (w, z0)), ((-w, z1), (w, z1)), ((w, z0), (-w, z0))): b.quad('wall', (a[0], 0, a[1]), (a[0], dr, a[1]), (c[0], dr, c[1]), (c[0], 0, c[1]), dk(.8))
    fr = np.array([(.75, .74, .70), (.20, .19, .18), (.42, .30, .20), (.55, .57, .58)][r.integers(4)]); f = .028 if near else .04
    for x in ((-w+f, w-f, 0) if kind != 4 else (-w+f, w-f, -w/3, w/3)): b.box('paint', (x, dr, (z0+z1)/2), (f, .03, (z1-z0)/2), fr)
    for z in (z0+f, z1-f)+((z1-.45,) if r.random() < .4 and kind != 4 else ()): b.box('paint', (0, dr, z), (w, .028, f), fr)
    b.box('wall', (0, -.05, z0-.04), (w+.08, .09, .035), dk(.8)); state == 'dark' and b.quad('glass', (-w, dr, z0), (w, dr, z0), (w, dr, z1), (-w, dr, z1), (1, 1, 1))
    # behind
    if state == 'dark': b.quad('paint', (-w, dr+.35, z0), (w, dr+.35, z0), (w, dr+.35, z1), (-w, dr+.35, z1), (.03, .03, .035)); (r.random() < .6) and curtain(b, 'cloth', -w, -w+w*r.uniform(.5, 1.6), dr+.15, z0, z1, np.array([.35, .30, .26])*r.uniform(.4, 1.2), r)
    elif state == 'curtain':
        c = np.array([(1, .60, .28), (1, .72, .45), (.95, .85, .7), (1, .42, .25), (.75, .85, .95), (.55, .75, .55)][r.choice(6, p=[.3, .25, .2, .08, .1, .07])])*r.uniform(.25, 1.); n = 14; xs = np.linspace(-w, w, n); wv = .8+.35*np.sin(xs*r.uniform(16, 24)); P = np.vstack([np.c_[xs, 0*xs+dr+.1, 0*xs+z] for z in (z0, (z0+z1)/2, z1)]); i = np.arange(n-1); T = np.vstack([np.vstack([np.c_[i+k, i+1+k, i+1+k+n], np.c_[i+k, i+1+k+n, i+k+n]]) for k in (0, n)]); hot = np.exp(-((P[:, 0]-r.uniform(-.5, .5))/.7)**2-((P[:, 2]-2.1)/.8)**2)*1.1+.35; b.add('glow', P, T, np.clip(np.tile(wv, 3)[:, None]*hot[:, None]*c, 0, 1)); b.quad('paint', (-w, dr+.2, z0), (w, dr+.2, z0), (w, dr+.2, z1), (-w, dr+.2, z1), (.05,)*3)
    else:
        wc = np.array([(.72, .66, .54), (.62, .68, .66), (.78, .74, .70), (.70, .52, .42), (.55, .62, .50), (.60, .60, .68)][r.integers(6)]); y0, y1 = dr+.02, D
        b.quad('paint', (-W+.06, y1, 0), (W-.06, y1, 0), (W-.06, y1, H-.15), (-W+.06, y1, H-.15), wc); b.quad('paint', (-W+.06, y0, 0), (-W+.06, y1, 0), (-W+.06, y1, H-.15), (-W+.06, y0, H-.15), wc*.9); b.quad('paint', (W-.06, y1, 0), (W-.06, y0, 0), (W-.06, y0, H-.15), (W-.06, y1, H-.15), wc*.9); b.quad('paint', (-W, y0, H-.15), (-W, y1, H-.15), (W, y1, H-.15), (W, y0, H-.15), (.8, .8, .78)); b.quad('paint', (-W, y0, 0), (W, y0, 0), (W, y1, 0), (-W, y1, 0), (.36, .25, .17)); b.quad('paint', (-W, y0, 0), (-W, y0, H), (W, y0, H), (W, y0, 0), wc*.7) if False else None
        # things along the back wall
        if r.random() < .8:
            x = r.uniform(-.9, .9); b.box('paint', (x, y1-.2, .95), (.42, .18, .95), np.array([.40, .27, .17])*r.uniform(.5, 1.6))
            for k in range(9): b.box('paint', (x+r.uniform(-.36, .36), y1-.40, [.5, 1., 1.5][k % 3]), (r.uniform(.02, .07), .03, r.uniform(.08, .14)), r.random(3)*.7+.1)
        for k in range(r.integers(1, 4)): b.box('paint', (r.uniform(-1.2, 1.2), y1-.02, r.uniform(1.5, 2.1)), (r.uniform(.12, .32), .015, r.uniform(.12, .28)), r.random(3)*.6+.2)
        if r.random() < .5: b.box('paint', (r.choice([-1, 1])*1.05, y1-.9, .28), (.45, .85, .26), r.random(3)*.5+.3)   # bed
        for s in (-1, 1): r.random() < .75 and curtain(b, 'cloth', *sorted((s*w, s*(w-w*r.uniform(.10, .28)))), dr+.13, z0-.1, z1, r.random(3)*.4+np.array([.35, .28, .2]), r)
        lampcol = np.array((WARM if r.random() < .7 else COLD)[r.integers(3)]); px = r.uniform(-.25, .25); py = r.uniform(.85, 1.05) if near else r.uniform(.75, 1.0); scr = np.array([.45, .68, 1.]) if r.random() < .75 else np.array([.75, .85, 1.])
        lz = H-.55; lx = r.uniform(-.7, .7); ly = r.uniform(1.4, 2.4); bright = {'room': r.uniform(.5, 1.), 'screen': r.uniform(.03, .10)}[state]
        if bright > .02: a = icosphere(1); b.add('glow8', a[0]*[.17, .17, .13]+[lx, ly, lz], a[1], np.clip(lampcol*bright, 0, 1)**(1/2.2)); b.tube('paint', [(lx, ly, lz+.1), (lx, ly, H-.15)], .008, (.1,)*3, 4); info['lamp'] = ((lx, ly, lz), lampcol*bright)
        if who >= 0:
            if PPL is None: PPL = np.load(HERE+'/people.npz')
            kind_p = ('desk', 'phone', 'bed', 'sofa', 'look', 'sink')[who % 6]; P, T, C = (PPL['%s%d_%s' % (lod, who, q)] for q in 'PIC'); yaw = r.uniform(-35, 35)+(r.choice([-55, 55]) if kind_p in ('sofa', 'desk') else 0); M = TRS((px, py, 0), (0, 0, yaw)); b.add('skin', xform(P, M), T, C); dirv = M[:3, :3] @ np.array([0, -1., 0]); rt = M[:3, :3] @ np.array([1., 0, 0]); org = np.array([px, py, 0]); at = lambda x, y, z: org+rt*x-dirv*(-y)*1+np.array([0, 0, z]) if False else org+rt*x+dirv*y+np.array([0, 0, z])
            def screen(c, hw, hh, tilt, col, m='glow8'):
                u = rt*hw; vv = -dirv*math.sin(tilt)*-hh*-1+np.array([0, 0, math.cos(tilt)*hh]); q = [c-u-vv, c+u-vv, c+u+vv, c-u+vv]; b.quad(m, *q, np.clip(col, 0, 1)); info['screen'] = (c, -dirv, col, hw*hh*4)
            if kind_p == 'desk': b.box('paint', at(0, .62, .73), (.62, .33, .02), (.42, .30, .20), rz=yaw); screen(at(0, .60, .90), .17, .11, -.25, scr); [b.box('paint', at(sx*.55, .62, .36), (.025, .28, .36), (.2, .2, .2), rz=yaw) for sx in (-1, 1)]; b.box('paint', at(0, -.20, .70), (.22, .03, .26), (.15, .15, .17), rz=yaw); b.box('paint', at(.4, .5, .80), (.035, .035, .05), (.8, .3, .2), rz=yaw)
            elif kind_p in ('phone', 'bed'): h = 1.27 if kind_p == 'phone' else .93; screen(at(0, .40 if kind_p == 'phone' else .52, h), .045, .075, .6, scr*1.); kind_p == 'bed' and b.box('paint', at(0, -.35, .24), (.95, .55, .22), r.random(3)*.5+.35, rz=yaw)
            elif kind_p == 'sofa': b.box('paint', at(0, -.05, .22), (.75, .45, .20), (.35, .22, .18), rz=yaw); b.box('paint', at(0, -.42, .55), (.75, .12, .38), (.35, .22, .18), rz=yaw); screen(at(0, 1.35, 1.0), .48, .28, 0, scr)
            elif kind_p == 'sink': b.box('paint', at(0, .52, .45), (.9, .28, .45), (.6, .6, .58), rz=yaw)
            info['who'] = (who, px, py)
    # outside
    if kind == 1: b.box('paint', (r.uniform(-.3, .3), -.22, .48), (.40, .16, .27), (.62, .62, .58)); b.tube('paint', [(.45, -.03, .5), (.6, -.04, .9), (.62, -.04, 1.3)], .018, (.5,)*3, 4)
    if kind == 2:
        sol = r.random() < .45; bc = wall*r.uniform(.7, 1.); b.box('wall', (0, -.55, .0), (1.45, .55, .06), dk(.8))
        if sol: b.box('wall', (0, -1.08, .52), (1.45, .03, .48), bc)
        else:
            for x in np.linspace(-1.42, 1.42, 15): b.box('paint', (x, -1.08, .52), (.012, .012, .48), (.2, .2, .2))
        b.box('paint', (0, -1.08, 1.02), (1.46, .03, .025), (.3, .3, .3)); [b.box('wall' if sol else 'paint', (s*1.44, -.55, .52), (.02, .55, .48 if sol else .02), bc if sol else (.3,)*3) for s in (-1, 1)]
        if r.random() < .6:
            b.tube('paint', [(-1.4, -.8, 2.2), (1.4, -.8, 2.2)], .008, (.4,)*3, 4)
            for k in range(r.integers(2, 6)): x = r.uniform(-1.2, 1.2); hh = r.uniform(.25, .5); b.box('cloth', (x, -.8, 2.2-hh), (r.uniform(.12, .3), .012, hh), r.random(3)*.7+.15)
        for k in range(r.integers(0, 4)): s = r.uniform(.1, .3); b.box('paint', (r.uniform(-1.2, 1.2), -r.uniform(.3, .9), .06+s), (r.uniform(.1, .35), .15, s), r.random(3)*.5+.1)
    if kind == 3:
        for x in np.linspace(-w-.05, w+.05, 9): b.box('paint', (x, -.28, (z0+z1)/2), (.010, .010, (z1-z0)/2+.1), (.34, .26, .2))
        for z in np.linspace(z0-.1, z1+.1, 4): b.box('paint', (0, -.28, z), (w+.05, .010, .012), (.34, .26, .2))
        for s in (-1, 1): b.box('paint', (s*(w+.05), -.14, z0-.1), (.01, .14, .01), (.3,)*3)
        for k in range(r.integers(0, 5)): b.box('paint', (r.uniform(-w, w), -.17, z0), (.08, .07, r.uniform(.06, .16)), r.random(3)*[.4, .5, .3]+.1)
    return b, info
def mats(S):
    """materials of the bake. emitters are held back so that lit rooms, not lamps, are white"""
    return dict(wall=S.mat(base=(1, 1, 1), vcol=True, rough=.75, noise=.30, noise_scale=1.1, nbump=.05, nbump_scale=9), paint=S.mat(base=(1, 1, 1), vcol=True, rough=.55), skin=S.mat(base=(1, 1, 1), vcol=True, rough=.6), cloth=S.mat(base=(1, 1, 1), vcol=True, rough=.9, trans=.35), glass=S.mat(glass=1, thin=1, ior=1.5, base=(.86, .88, .87)), glow=S.mat(base=(0, 0, 0), emit=(1.5,)*3, vcol_emit=True), glow8=S.mat(base=(0, 0, 0), emit=(9.,)*3, vcol_emit=True))
