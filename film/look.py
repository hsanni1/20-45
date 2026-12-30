"""Exposure and grade over film time. One film stock for the whole picture."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[1])
import sys, numpy as np
sys.path.insert(0, ROOT+'/lume')
import lume
from . import layout as L
def exposure(t):
    """stops. room is dark (lamp light), the world is daylight. the sun at 37-39 s blows out, then settles like an eye"""
    if t < L.T_BLACK: return 1.05-.75*float(L.sm(17.5, 19.5, t))
    return 0.
BAR = (1-(16/9)/2.39)/2      # height of one black bar as a fraction, BEFORE only. in the hole everything is black, and afterwards the bars simply never come back
def finish(rgb, t, bars=True, ev=None, grain=True, bloom=None):
    b = bloom if bloom is not None else (.05 if t < L.T_BLACK else .045); im = lume.grade(rgb, exposure(t) if ev is None else ev, 'film', b)
    if bars and t < L.T_BLACK: n = int(round(im.shape[0]*BAR)); im[:n] = 0; im[-n:] = 0
    return im

def final(x, t, f, W, H):
    """last step for a finished frame: linear picture (its own size) -> uint8 W x H with glow, film curve, faint vignette, grain and, before the hole, bars"""
    import cv2
    h, w = x.shape[:2]; ev = exposure(t); b = .05 if t < L.T_BLACK else .045; yy, xx = np.mgrid[-1:1:h*1j, -1:1:w*1j].astype(np.float32); vg = 1-.16*np.clip((xx*xx*.8+yy*yy*.55)-.25, 0, 1.2); im = lume.grade(x*vg[..., None], ev, 'film', b).astype(np.float32)
    r = np.random.default_rng(f*17+3); g = r.normal(0, 1, (h, w)).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), .7*w/1920+.25); g *= 1/max(g.std(), 1e-6); l = im.mean(2)/255; amp = (1.7 if t < L.T_BLACK else 1.25)*(.35+1.3*np.sqrt(np.clip(l, 0, 1))*(1-l*.75)); im = im+(g*amp)[..., None]
    im = im*float(1-L.sm(L.T_END-.8, L.T_END-.05, t))
    if w != W: im = cv2.resize(im, (W, int(round(h*W/w))), interpolation=cv2.INTER_LANCZOS4); s = cv2.GaussianBlur(im, (0, 0), 1.0); im = im+(im-s)*.35
    im = np.clip(im+.5, 0, 255).astype(np.uint8); h = im.shape[0]
    if h != H: o = np.zeros((H, W, 3), np.uint8); y = (H-h)//2; o[y:y+h] = im; im = o
    return im
