"""Geranium leaf atlas, 4 tiles: fresh, pale, yellow, dry. colour + height"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume')
import numpy as np, cv2
from lume import fbm
HERE = os.path.dirname(os.path.abspath(__file__)); n = 1024; C = lambda *a: np.array(a, np.float32)/255
y, x = np.mgrid[1.1:-1.1:n*1j, -1.1:1.1:n*1j].astype(np.float32); th = np.arctan2(y, x); rr = np.hypot(x, y); st = lambda a, b, v: (lambda t: t*t*(3-2*t))(np.clip((v-a)/(b-a), 0, 1))
r = np.random.default_rng(3); V = np.zeros((n, n), np.float32); V2 = V.copy(); px = lambda X, Y: (int((X+1.1)/2.2*n*16), int((1.1-Y)/2.2*n*16))
def vein(p, a, L, w, d):
    m = 14; bend = r.normal(0, .25)
    for i in range(m):
        q = p+np.array([math.cos(a), math.sin(a)])*L/m; cv2.line(V if d < 2 else V2, px(*p), px(*q), float(1-.35*i/m), max(1, int(round(w*(1-i/m*.8)))), cv2.LINE_AA, 4)
        if d < 3 and i > 1 and i % (3 if d == 0 else 4) == 0:
            for s in (-1, 1): vein(q.copy(), a+s*r.uniform(.55, .85), L*(.42-.018*i), w*.5, d+1)
        p = q; a += bend/m
for k in range(7): vein(np.zeros(2), (k-3)*.78, 1.02, 9, 0)
V = cv2.GaussianBlur(V, (0, 0), 1.2); V2 = cv2.GaussianBlur(V2, (0, 0), .9); v = np.clip(V+.45*V2, 0, 1); near = np.clip(cv2.GaussianBlur(V, (0, 0), 16)*2.2, 0, 1); N = lambda f, o, s: fbm(np.stack([x*f, y*f, x*0+s], -1), o); cell = N(26, 3, 1); big = N(2.2, 4, 2)
zone = np.exp(-((rr-.56+.06*N(3, 3, 5)+.05*np.cos(th/.78*2*np.pi))/.13)**2); q = lambda a: a[..., None]; mix = lambda a, b, k: a+(b-a)*q(k); edge = st(.60, 1.0, rr+.16*N(4, 4, 7)-.10*near)
fresh = mix(np.ones((n, n, 3), np.float32)*C(74, 122, 38), C(98, 146, 48), np.clip(.5+big*.6+cell*.25, 0, 1)); fresh = mix(fresh, C(46, 80, 30), zone*.55); fresh = mix(fresh, C(150, 178, 92), v*.62)
pale = mix(np.ones((n, n, 3), np.float32)*C(124, 134, 58), C(160, 152, 66), np.clip(.5+big*.9, 0, 1)); pale = mix(pale, C(94, 104, 44), zone*.35); pale = mix(pale, C(176, 176, 104), v*.5); pale = mix(pale, C(150, 104, 44), st(.72, 1, edge)*.8)
yel = mix(np.ones((n, n, 3), np.float32)*C(206, 164, 52), C(186, 178, 74), near*.7); yel = mix(yel, C(150, 92, 38), edge*.9); yel = mix(yel, C(96, 58, 30), st(.15, .6, N(7, 4, 9))*.6+st(.75, 1, edge)*.4); yel = mix(yel, C(206, 186, 110), v*.4)
dry = mix(np.ones((n, n, 3), np.float32)*C(150, 104, 58), C(108, 70, 38), np.clip(.5+N(5, 4, 11)*1.1, 0, 1)); dry = mix(dry, C(188, 140, 78), st(.1, .6, N(3, 4, 12))*.6); dry = mix(dry, C(84, 52, 30), v*.5); dry = dry*(1+.10*q(cell))
col = np.vstack([np.hstack([fresh, pale]), np.hstack([yel, dry])]); h = np.clip(.62-.42*v+.16*cell+.10*near, 0, 1); cv2.imwrite(HERE+'/tex/leaf_col.png', (np.clip(col[..., ::-1], 0, 1)*255+.5).astype(np.uint8)); cv2.imwrite(HERE+'/tex/leaf_hgt.png', (np.vstack([np.hstack([h, h])]*2)*255).astype(np.uint8)); cv2.imwrite(ROOT+'/out/desk/leaf.jpg', cv2.resize((np.clip(col[..., ::-1], 0, 1)*255).astype(np.uint8), (900, 900), interpolation=cv2.INTER_AREA))
