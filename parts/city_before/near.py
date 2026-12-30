"""The neighbours: the block across the lane, seen in the left pane. One window, one person. python3 near.py [width] [spp] -> near.npz (radiance, depth as seen from H)"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np, math, lume, cv2; from lume import *; from film import layout as L; import bays
HERE = bays.HERE; W = int(sys.argv[1]) if len(sys.argv) > 1 else 1024; spp = int(sys.argv[2]) if len(sys.argv) > 2 else 32
S = lume.Scene(); M = bays.mats(S); M['glow'] = S.mat(base=(0, 0, 0), emit=(2.4,)*3, vcol_emit=True); r = np.random.default_rng(12); A = 15.; NX, NF = 6, 9; Z0 = -24.4
base = TRS((-17.4, 43.0, Z0), (0, 0, A)) @ TRS((-1.6, 0, 0)); tint = np.array([[.50, .46, .40, .5]]); wm = S.mat(base=(.50, .46, .40), vcol=True, rough=.75, noise=.35, noise_scale=.9, nbump=.05, nbump_scale=9); M2 = {**M, 'wall': wm}
#        floors from the bottom, columns from the right: which life is behind the glass
plan = {}; want = [('screen', 0), ('room', 5), ('screen', 1), ('room', 3), ('screen', 2), ('curtain', -1), ('room', 4), ('dark', -1), ('screen', 9), ('room', 0), ('screen', 7), ('room', 14), ('dark', -1), ('screen', 6), ('room', 1), ('room', 17), ('screen', 8), ('room', 10), ('screen', 13), ('room', 12), ('screen', 3), ('room', 7), ('dark', -1), ('room', 2), ('screen', 15), ('room', 11), ('screen', 12), ('room', 9)]; k = 0
for j in range(NF):
    for i in range(NX):
        st, who = want[(k*5+j*2) % len(want)]; k += 1; kind = [0, 3, 1, 0, 2, 1][(i+j*2) % 6]; b, info = bays.bay(np.random.default_rng(900+k), st, kind, who, 'n', ww=.98 if kind != 2 else 1.1, near=True); X = base @ TRS((-3.2*i, 0, 3.0*j)); S.place(S.proto(b.parts(M2)), X)
        if j < 3: continue
        if 'lamp' in info: c, col = info['lamp']; S.sphere_light((X @ [*c, 1])[:3], .16, col*30, visible=False)
        if 'screen' in info:
            c, n, col, ar = info['screen']; n = X[:3, :3] @ n; n = n/np.linalg.norm(n); u = np.cross([0, 0, 1.], n); u /= np.linalg.norm(u); v = np.cross(n, u); q = math.sqrt(ar)/2; S.quad_light((X @ [*c, 1])[:3]+n*.02, u*q*1.2, v*q*.8, col*min(46., 1.15/ar), visible=False)
b = bays.Bld(); w = 3.2*NX; h = 3.0*NF
b.box('wall', (0.12, 7, h/2), (.12, 7, h/2), (.9,)*3); b.box('wall', (-w/2+.1, 7, h+.12), (w/2+.35, 7.3, .14), (.8,)*3); b.box('wall', (-w/2+.1, -.2, h+.55), (w/2+.25, .09, .45), (.95,)*3); b.box('wall', (.2, 7, h+.55), (.09, 7.2, .45), (.9,)*3); b.box('paint', (-w/2, 7.2, h/2), (w/2-.1, .05, h/2), (.02,)*3)
for j in range(NF): b.box('wall', (-w/2, -.04, 3.0*j), (w/2+.02, .05, .07), (.82,)*3)
b.tube('paint', [(-.22, -.10, 0), (-.22, -.10, h+.4)], .06, (.36, .34, .32), 8); b.tube('paint', [(-6.6, -.09, 0), (-6.6, -.09, h)], .045, (.3, .3, .3), 8)
# roof: tank, hut, aerials, dish, washing
P, T, _ = lathe([(0, 0), (1.05, 0), (1.1, .1), (1.05, 1.5), (.5, 1.8), (0, 1.85)], 28); b.add('paint', P+[-3.2, 3, h+1.5], T, (.16, .17, .18)); [b.tube('paint', [(-3.2+.8*sx, 3+.8*sy, h), (-3.2+.75*sx, 3+.75*sy, h+1.6)], .05, (.2,)*3) for sx in (-1, 1) for sy in (-1, 1)]; b.box('wall', (-9.5, 5, h+1.3), (1.6, 1.8, 1.3), (.8,)*3)
for x, y, q in ((-1.0, .6, 2.9), (-5.4, 1.2, 3.8), (-7.0, .8, 2.2)):
    b.tube('paint', [(x, y, h), (x+.03, y, h+q)], .022, (.25,)*3)
    for z in np.linspace(q-.9, q-.05, 6): b.tube('paint', [(x-.40, y, h+z), (x+.40, y+.1, h+z)], .010, (.3,)*3, 4)
for x, z, y in ((-.9, h+.55, -.4), (-4.9, h-3.4, -.45), (-8.0, h-6.6, -.4)): P, T, _ = lathe([(0, 0), (.18, .03), (.34, .11), (.42, .19)], 24); b.add('paint', xform(P, TRS((x, y, z), (62, 0, 35))), T, (.62, .60, .56))
for q in range(5): # loose cables down the front
    x = r.uniform(-w+1, -.5); y0 = -.12; n = 24; zz = np.linspace(h+.3, h-r.uniform(9, 24), n); b.tube('paint', np.c_[x+.18*np.sin(np.linspace(0, r.uniform(3, 9), n)+q)+np.linspace(0, r.uniform(-1.4, 1.4), n), np.full(n, y0-.04*q/5), zz], .014, (.05,)*3, 5)
S.place(S.proto(b.parts(M2)), base @ TRS((1.6, 0, 0)))
import skyb; S.env(skyb.sky())
S.quad_light((-14, 26, -23), (9, 0, 0), (0, 5, 0), np.array([1., .52, .20])*.95, visible=False); S.quad_light((-3, 30, -8), (0, 2.5, 0), (0, 0, 2.0), np.array([.35, .75, 1.])*-0+np.array([.9, .25, .35])*3.0, visible=False)  # lane lamps, a sign out of sight
S.quad_light((-20, 30, -14), (6, 0, 0), (0, 0, 4), np.array([1., .66, .40])*.06, visible=False); S.opts(max_diff=4, env_nee=1, clamp=8.)
fx = .7536; x0, x1, z0, z1 = -.7536, -.34, -.27, .26; full = W/((x1-x0)/(2*fx)); fw = int(round(full)); fh = int(round(fw*.54/1.5072)); cx = (0, int((.27-z1)/.54*fh), W, int(math.ceil((.27-z0)/.54*fh))); S.camera(L.H_EYE, L.H_EYE+np.array([0, 1., 0]), fov=2*math.degrees(math.atan(fx))); q = S.render(fw, fh, spp, 1, quality=2, crop=None if False else cx); print(fw, fh, cx, S.t, len(S._mats)); y0, y1 = cx[1], cx[3]; np.savez(HERE+'/near_raw.npz', rgb=q['rgb'][y0:y1, :W], depth=q['depth'][y0:y1, :W], fw=fw, fh=fh, y0=y0)
im = lume.grade(q['rgb'][y0:y1, :W], 1.05, 'film', .05); cv2.imwrite(ROOT+'/out/city_before/near.jpg', im[..., ::-1], [1, 93])
