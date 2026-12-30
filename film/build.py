"""Puts parts together. Film('room'|'world') loads every parts/<name>/<name>.py that has a class Part for that scene, and simple stand-ins for the ones that are missing."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[1])
import sys, os, importlib.util, time, traceback, numpy as np
sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import lume
from film import layout as L, camera as K, stand_ins, look
PARTS = ROOT+'/parts'
#        name       scenes it lives in
ALL = dict(clock=('room', 'world'), desk=('room', 'world'), coffee=('room', 'world'), paper=('room',), gadgets=('room',), room=('room',), city_before=('room',),
           sky=('world',), roads=('world',), cars=('world',), maglev=('world',), towers=('world',), skyline=('world',), flyers=('world',), drones=('world',), site=('world',), plaza=('world',), ward=('world',), elevator=('world',), studio=('world',))
def load(name):
    f = '%s/%s/%s.py' % (PARTS, name, name)
    if not os.path.exists(f): return None
    sp = importlib.util.spec_from_file_location('part_'+name, f); m = importlib.util.module_from_spec(sp); sys.modules['part_'+name] = m; sp.loader.exec_module(m); return getattr(m, 'Part', None)
class Film:
    def __init__(self, scene, parts=None, standins=True, fps=30., strict=False, verbose=True):
        """parts: list of names to load for real (None = all that exist). The rest become stand-ins, or nothing with standins=False"""
        self.scene = scene; self.S = S = lume.Scene(); S.fps = fps; S.shutter = .5; S.dt = S.shutter/fps; self.parts = {}; missing = set()
        for n, sc in ALL.items():
            if scene not in sc: continue
            P = None
            if parts is None or n in parts:
                try:
                    P = load(n); t0 = time.time()
                    if P is not None and scene in getattr(P, 'SCENES', sc): self.parts[n] = P(S, scene); verbose and print('  %-12s %.1fs' % (n, time.time()-t0), flush=True)
                    else: P = None
                except Exception:
                    if strict: raise
                    traceback.print_exc(); P = None
            if P is None: missing.add(n)
        self.stand = stand_ins.add(S, scene, missing if standins else set()); self.missing = missing
    def set(self, t, cam=None):
        S = self.S; S.opts(time=t)
        for f in self.stand: f(t)
        for n, p in self.parts.items(): p.update(t)
        if self.scene == 'room':
            c, r = L.hole(t); h = getattr(self.parts.get('coffee'), 'hole', None)
            if h is not None: k = h(t); S.hole(**k) if k else S.hole(None)
            elif r > 1e-5: S.hole(c, rs=r, axis=(.10, -.16, 1), rin=3*r, rout=min(12*r, .55), reach=max(.35, 14*r), gain=1.2*float(L.sm(17., 19., t)), phase=2*(t-16), doppler=.7)
            else: S.hole(None)
            S.opts(max_diff=2, env_nee=1, ambient=(.02, .014, .010))
        else:
            inside = np.linalg.norm(K.cam(t)['eye']-L.DROP) < L.DROP_R; past = (K.cam(t)['eye']-L.DROP) @ L.DROP_DIR > 0; S.opts(max_diff=2, env_nee=0, mask=0. if (t > L.T_DROP+1. or (past and not inside)) else 1., drop_in=int(inside))
        S.camera(**(cam or K.kw(t, S.dt, S.fps)))
    def shot(self, t, path, w=640, h=None, spp=8, cam=None, bars=True, quality=2, ev=None):
        """one graded frame of the film at time t. cam: dict for lume.camera to look from somewhere else"""
        import cv2; h = h or int(round(w*9/16/2)*2); self.set(t, cam); q = self.S.render(w, h, spp, seed=int(t*1000), quality=quality); im = look.finish(q['rgb'], t, bars=bars and cam is None, ev=ev); os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); cv2.imwrite(path, im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); T = self.S.t; print('%s t=%.2f %dx%d %dspp build %.2f trace %.2f denoise %.2f' % (path, t, w, h, spp, T['build'], T['trace'], T['denoise']), flush=True); return im
