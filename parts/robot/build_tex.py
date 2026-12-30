"""grime, scratches and weave. python3 build_tex.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); import numpy as np, cv2; from lume import fbm
HERE = os.path.dirname(os.path.abspath(__file__))+'/tex/'; n = 1024; r = np.random.default_rng(4); a = np.linspace(0, 2*np.pi, n, endpoint=False)
def per(f, o=5, seed=0): # tileable noise: blend of shifted copies
    y, x = np.mgrid[0:n, 0:n]/n; g = lambda dx, dy: fbm(np.stack([(x+dx)*f, (y+dy)*f], -1), o, seed=seed); wx = x*x*(3-2*x); wy = y*y*(3-2*y); return (g(0, 0)*wx+g(1, 0)*(1-wx))*wy+(g(0, 1)*wx+g(1, 1)*(1-wx))*(1-wy)
def scratches(k, lmin, lmax, w, curve=.4):
    S = np.zeros((n, n), np.float32)
    for i in range(k):
        p = r.uniform(0, n, 2); an = r.uniform(0, 2*np.pi); l = r.uniform(lmin, lmax); m = 14; cu = r.normal(0, curve)/m; q = [p]
        for j in range(m): an += cu; q.append(q[-1]+np.array([np.cos(an), np.sin(an)])*l/m)
        q = np.array(q); L = np.zeros_like(S)
        for dx in (-n, 0, n):
            for dy in (-n, 0, n): cv2.polylines(L, [np.round((q+[dx, dy])*16).astype(np.int32)], False, float(r.uniform(.25, 1)), w, cv2.LINE_AA, 4)
        S = np.maximum(S, L)
    return S
big, mid, fin = per(3, 5, 1), per(9, 5, 2), per(40, 4, 3); sm = lambda a, b, x: np.clip((x-a)/(b-a), 0, 1)**2*(3-2*np.clip((x-a)/(b-a), 0, 1))
for nm, dirt, sc, se in (('clean', .48, 44, 7), ('worn', 1., 130, 46)):
    s1 = scratches(sc, 20, 160, 1); s2 = scratches(se, 8, 60, 2, .2); smudge = sm(.0, .55, big+.35*mid); spots = sm(.42, .62, mid+.5*fin)*sm(-.1, .4, big); v = 1-dirt*(.17*smudge+.27*spots+.02*(fin+.5)); C = np.stack([v, v-dirt*.018*smudge-dirt*.03*spots, v-dirt*.045*smudge-dirt*.07*spots], -1); C = C*(1-.20*dirt*s1[..., None])*(1-(.30 if dirt > .5 else .10)*s2[..., None])
    cv2.imwrite(HERE+'%s.png' % nm, np.clip(C[..., ::-1]**(1/2.2)*255, 0, 255).astype(np.uint8)); R = .62+.16*smudge+.20*spots*dirt+.30*s1*(.5+.5*dirt)+.25*s2+.06*fin; cv2.imwrite(HERE+'%s_r.png' % nm, np.clip(R*255, 0, 255).astype(np.uint8))
# weave: 16 x 16 threads per tile, twill
m = 512; y, x = np.mgrid[0:m, 0:m]/m*16; ix, iy = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x-ix-.5, y-iy-.5; over = ((ix+iy) % 4) < 2; h = np.where(over, np.sqrt(np.clip(1-(fx*2)**2, 0, 1))*(.62+.38*np.cos(fy*np.pi*.8)), np.sqrt(np.clip(1-(fy*2)**2, 0, 1))*(.62+.38*np.cos(fx*np.pi*.8))); cv2.imwrite(HERE+'weave.png', (np.clip(h, 0, 1)*255).astype(np.uint8)); cv2.imwrite(HERE+'weave_c.png', (np.clip(.22+.78*h, 0, 1)*255).astype(np.uint8))
# light line, soft at the rim: u along, v across
u, v = np.meshgrid(np.linspace(-1, 1, 512), np.linspace(-1, 1, 64)); q = np.exp(-(v/.20)**2)+.10*np.exp(-(v/.55)**2); q *= np.clip((1-np.abs(u))/.16, 0, 1)**1.5; cv2.imwrite(HERE+'line.png', (np.clip(q, 0, 1)**(1/2.2)*255).astype(np.uint8))
