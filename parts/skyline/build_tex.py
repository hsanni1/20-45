"""window, panel, solar textures. 8 x 8 windows per picture"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, numpy as np, cv2; sys.path.insert(0, ROOT+'/lume'); from lume import fbm
T = os.path.dirname(os.path.abspath(__file__))+'/tex/'; r = np.random.default_rng(4); sv = lambda n, a: cv2.imwrite(T+n, np.clip(a[::-1, :, ::-1]*255, 0, 255).astype(np.uint8))   # row 0 = v 0 at the bottom after the flip
def windows(kind, n=256):
    A = np.zeros((8*n, 8*n, 3), np.float32); y, x = np.mgrid[0:1:n*1j, 0:1:n*1j].astype(np.float32)
    for j in range(8):
        for i in range(8):
            if kind == 'a': base = np.array([.20, .27, .31])*r.uniform(.75, 1.25); g = base*(.75+.5*y)[..., None]; k = r.random()
            else: base = np.array([.23, .28, .31])*r.uniform(.6, 1.2); g = base*(.8+.4*y)[..., None]; k = r.random()
            lit = r.random() < (.35 if kind == 'a' else .2)
            if lit: g = g+np.array([.5, .42, .28])*(np.exp(-((y-.86)/.03)**2)*(np.abs(((x*3) % 1)-.5) < .38))[..., None]*r.uniform(.4, 1.)     # ceiling lights
            for _ in range(r.integers(0, 3)):      # furniture, people, plants behind the glass
                cx, w, h = r.uniform(.1, .9), r.uniform(.04, .16), r.uniform(.15, .5); q = (np.abs(x-cx) < w) & (y < h); g[q] = g[q]*.45+np.array([(.10, .09, .08), (.22, .16, .10), (.10, .16, .07), (.3, .3, .32)][r.integers(4)])*.6
            if k < (.45 if kind == 'a' else .42):  # blinds
                h = r.uniform(.25, .95); q = y > h; c = np.array([.72, .70, .66])*r.uniform(.7, 1.05); g = np.where(q[..., None], c*(.86+.14*np.cos(y*2*np.pi*34))[..., None], g)
            elif kind == 'b' and k < .86:           # curtains
                c = np.array([(.78, .74, .68), (.70, .62, .52), (.55, .60, .62), (.74, .56, .44)][r.integers(4)]); s = r.uniform(.12, .42); q = (x < s) | (x > 1-s*r.uniform(.2, 1)); g = np.where(q[..., None], c*(.8+.2*np.sin(x*2*np.pi*13))[..., None]*(.7+.3*y)[..., None], g)
            fr = .022; m = (x < fr) | (x > 1-fr) | (y < .04) | (y > .975) | (np.abs(x-.5) < fr*.6) | ((np.abs(y-.30) < .012) if kind == 'a' else (x < 0)); fc = np.array([.30, .31, .33]) if kind == 'a' else np.array([.42, .36, .30]); g[m] = fc
            A[j*n:(j+1)*n, i*n:(i+1)*n] = g
    yy, xx = np.mgrid[0:8*n, 0:8*n]; A *= (1+.12*fbm(np.stack([xx, yy], -1)/90., 4))[..., None]; return A
sv('win_a.png', windows('a')); sv('win_b.png', windows('b'))
n = 1024; yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); th = xx/n*2*np.pi; ty = yy/n*2*np.pi; per = np.stack([np.cos(th)*2, np.sin(th)*2, np.cos(ty)*2+np.sin(ty)*3.1], -1)      # panel: 9.6 m, joints every 2.4 x 1.2 m, stains that run down
g = .93+.07*fbm(per, 5)+.05*fbm(per*6, 4, seed=3); st = fbm(np.stack([np.cos(th)*14, np.sin(th)*14, np.cos(ty)*.8], -1), 4, seed=5); g -= .10*np.clip(st, 0, 1)
for k in range(4):
    for l in range(8): g[l*128:(l+1)*128, k*256:(k+1)*256] *= r.uniform(.93, 1.02)
g[(xx % 256 < 3) | (yy % 128 < 3)] *= .72; A = np.repeat(g[..., None], 3, 2)*np.array([1., .99, .975]); sv('panel.png', np.clip(A, 0, 1))
n = 512; yy, xx = np.mgrid[0:n, 0:n]; A = np.ones((n, n, 3), np.float32)*np.array([.055, .085, .17]); 
for k in range(8):
    for l in range(8): A[l*64:(l+1)*64, k*64:(k+1)*64] *= r.uniform(.75, 1.3)
A[(xx % 64 < 3) | (yy % 64 < 3)] = (.28, .30, .34); A[(xx % 256 < 7) | (yy % 256 < 7)] = (.62, .63, .64); sv('solar.png', A)
n = 1024; yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); th = xx/n*2*np.pi; ty = yy/n*2*np.pi; per = np.stack([np.cos(th)*3, np.sin(th)*3+np.cos(ty)*2.2, np.sin(ty)*3], -1); f = fbm(per, 6); h = fbm(per*9, 4, seed=2); A = np.array([.30, .39, .16])*(1+.35*f+.35*h)[..., None]+np.array([.10, .05, .0])*np.clip(f, 0, 1)[..., None]; sv('green.png', A)
