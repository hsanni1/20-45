"""python3 stage.py out.jpg asset.npz[:x,y,yaw] ... [--fov] : plain studio to look at figures, film sun from behind or front light"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT); sys.path.insert(0, ROOT+'/parts/folk')
import numpy as np, math, lume, cv2
from lume import *
def studio(back=False):
    S = lume.Scene(); h = 64; v = np.linspace(0, np.pi, h)[:, None]; u = np.zeros((1, 2*h)); e = np.cos(v)+0*u; sky = np.array([.55, .65, .85])*(.6+.4*np.abs(e))[..., None]; S.env(sky); az = math.radians(20 if back else 200); el = math.radians(12 if back else 40); S.sun((math.sin(az)*math.cos(el), math.cos(az)*math.cos(el), math.sin(el)), E=(5, 3.8, 2.7), angle=1.2, vis=100); S.opts(ambient=(.1, .1, .12)); P, T, uv = grid(2, 2, (-50, 50), (-50, 50)); S.place(S.proto(dict(P=P, I=T, mat=S.mat(base=(.25, .27, .22), rough=.9)))); S.dt = 1/60; return S
def look(S, path, views, w=480, h=640, spp=12):
    ims = []
    for eye, at, fov in views: S.camera(eye, at, fov=fov); q = S.render(w, h, spp); ims.append(grade(q['rgb'], .2)[..., ::-1])
    cv2.imwrite(path, np.hstack(ims), [cv2.IMWRITE_JPEG_QUALITY, 90])
