"""tex/panel.png: pale composite skin, 40 m a tile: seams, tone of each panel, streaks. tex/skin.png finer one for the ships (24 m)."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys; sys.path.insert(0, ROOT+'/lume')
import numpy as np, cv2, os
from lume import fbm
HERE = os.path.dirname(os.path.abspath(__file__))
def make(path, cells, seed, seam, streak):
    n = 2048; r = np.random.default_rng(seed); a = np.ones((n, n), np.float32)*.86; y, x = np.mgrid[0:n, 0:n].astype(np.float32)/n
    def split(x0, y0, w, h, d):
        if d == 0 or (r.random() < .22 and d < 3):
            a[y0:y0+h, x0:x0+w] *= 1+r.normal(0, .035)
            a[y0:y0+3, x0:x0+w] *= seam; a[y0:y0+h, x0:x0+3] *= seam
            if r.random() < .10 and min(w, h) > 60: cv2.rectangle(a, (x0+w//4, y0+h//3), (x0+w//4+w//3, y0+h//3+max(h//8, 8)), .34, -1)      # vent
            if r.random() < .14 and min(w, h) > 60: cv2.rectangle(a, (x0+w//2, y0+h//2), (x0+w//2+w//5, y0+h//2+h//5), .60, 2)              # hatch
            return
        if w > h: k = w//2; split(x0, y0, k, h, d-1); split(x0+k, y0, w-k, h, d-1)
        else: k = h//2; split(x0, y0, w, k, d-1); split(x0, y0+k, w, h-k, d-1)
    c = n//cells
    for i in range(cells):
        for j in range(cells): split(i*c, j*c, c, c, 3)
    s = fbm(np.stack([x*60, y*2.5], -1), 4, seed=seed); a *= 1-streak*np.clip(s, 0, 1); a *= 1+.05*fbm(np.stack([x*5, y*5], -1), 5, seed=seed+3)
    cv2.imwrite(path, np.clip(a*255, 0, 255).astype(np.uint8))
make(HERE+'/tex/panel.png', 4, 1, .62, .22); make(HERE+'/tex/skin.png', 3, 2, .60, .16)
