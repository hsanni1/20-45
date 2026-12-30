"""python3 render.py room|world [--from F --to F] [--w 1920] [--spp 12] [--dir frames] [--step 1]
Final frames: traced, denoised, steadied, stored as 16 bit log PNG (one per frame, so a stopped run goes on where it was). Grading is a separate, quick pass (finish.py)."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[0])
import sys, os, argparse, time, threading, queue, numpy as np, cv2
sys.path.insert(0, ROOT)
from film import layout as L
FPS = 24
def enc(x): return np.clip((np.log2(np.maximum(x, 2.**-13))+13)/20*65535+.5, 0, 65535).astype(np.uint16)
def dec(u): x = 2.**(u.astype(np.float32)/65535*20-13); x[u == 0] = 0; return x
def size(scene, w): return (w, int(round(w/2.39/4))*4) if scene == 'room' else (w, int(round(w*9/16/2))*2)
def span(scene): f = int(round(L.T_BLACK*FPS)); return (0, f) if scene == 'room' else (f, int(round(L.T_FILM*FPS)))
def spp_at(t, base):
    """more rays where the picture needs them, fewer where motion or darkness hides them"""
    if 15.6 < t < 21.6: return int(base*1.35/4+.5)*4
    if t >= 21.6:
        if t < 23.2: return 6                                                   # a drop on black
        if 37.1 < t < 38.6 or 48.4 < t < 50.9: return max(4, base-3)            # fast pans and the rush home: motion hides it
        if 30.7 < t < 32.5 or 43.2 < t < 47.4 or t > 51.6: return base+1        # building site, hospital, the end
    return base
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('--from', dest='a', type=int); a.add_argument('--to', dest='b', type=int); a.add_argument('--w', type=int, default=1920); a.add_argument('--spp', type=int, default=12); a.add_argument('--dir', default='frames'); a.add_argument('--parts', default='all'); a.add_argument('--keep', type=float, default=.55); a.add_argument('--redo', action='store_true'); a.add_argument('--warm', type=int, default=3); k = a.parse_args()
    from film.build import Film
    from film.temporal import Steady
    f0, f1 = span(k.scene); f0 = max(f0, k.a) if k.a is not None else f0; f1 = min(f1, k.b) if k.b is not None else f1; w, h = size(k.scene, k.w); os.makedirs(k.dir, exist_ok=True); P = lambda f: '%s/%05d.png' % (k.dir, f)
    todo = [f for f in range(f0, f1) if k.redo or not os.path.exists(P(f))]
    if not todo: print('nothing to do'); sys.exit()
    F = Film(k.scene, None if k.parts == 'all' else [] if k.parts == 'none' else k.parts.split(','), fps=float(FPS)); S = Steady(k.keep); Q = queue.Queue(2)
    def writer():
        while True:
            j = Q.get()
            if j is None: break
            f, x = j; tmp = P(f)+'.tmp.png'; cv2.imwrite(tmp, enc(x)[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]); os.replace(tmp, P(f))
    th = threading.Thread(target=writer); th.start(); last = None; T0 = time.time(); n = 0
    cut = set()
    LIMIT = float(os.environ.get('LIMIT', 1e9)); T00 = time.time()
    for f in todo:
        if time.time()-T00 > LIMIT: break
        pre = [] if last == f-1 else [g for g in range(max(f-k.warm, span(k.scene)[0]), f)]
        if pre: S.reset()
        for g in pre+[f]:
            t = L.warp(g/FPS); F.S.dt = (L.warp((g+.5)/FPS)-t); F.S.fps = 1/max(t-L.warp((g-1)/FPS), 1e-3)
            if g in cut: S.reset()
            t0 = time.time(); F.set(t); t1 = time.time(); q = F.S.render(w, h, spp_at(t, k.spp) if g == f else 6, seed=g*7+1, quality=1); mv = q['mv']; hole = 15.7 < t < 21.7; y = S(q['rgb'], q['depth'], mv, 0. if hole and t > 17.5 else (.35 if hole else None)); last = g
        Q.put((f, y.copy())); n += 1
        if n % 5 == 1: T = F.S.t; print('%d t=%.2f set %.2f trace %.1f denoise %.1f | %d of %d, %.1f s/frame, %.0f min left' % (f, t, t1-t0, T['trace'], T['denoise'], n, len(todo), (time.time()-T0)/n, (time.time()-T0)/n*(len(todo)-n)/60), flush=True)
    Q.put(None); th.join(); print('done', n, 'frames in %.1f min' % ((time.time()-T0)/60))
