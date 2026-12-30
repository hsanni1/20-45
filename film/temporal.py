"""Steadies denoised frames: the last finished frame is moved along the motion vectors and mixed in where it still fits (same depth, colour inside the local range)."""
import numpy as np, cv2
class Steady:
    def __init__(self, keep=.55): self.keep = keep; self.prev = None; self.pd = None
    def reset(self): self.prev = None
    def __call__(self, rgb, depth, mv, keep=None):
        """rgb linear float32 (h,w,3), depth (h,w), mv (h,w,2) = where this pixel was one frame ago, minus where it is now, in pixels"""
        k = self.keep if keep is None else keep; x = np.log1p(np.maximum(rgb, 0)*4)          # work in a log-like space so that highlights do not smear
        if self.prev is None or k <= 0 or self.prev.shape != x.shape: self.prev = x; self.pd = depth.copy(); return rgb
        h, w = depth.shape; gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); m = cv2.blur(mv, (3, 3)); mx, my = gx+m[..., 0], gy+m[..., 1]
        p = cv2.remap(self.prev, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); pd = cv2.remap(self.pd, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mu = cv2.blur(x, (5, 5)); sg = np.sqrt(np.maximum(cv2.blur(x*x, (5, 5))-mu*mu, 0)); lo, hi = mu-1.1*sg-.012, mu+1.1*sg+.012; c = np.clip(p, lo, hi)
        out = (mx < 0) | (my < 0) | (mx > w-1) | (my > h-1); rel = np.abs(pd-depth)/np.maximum(np.minimum(pd, depth), .02); q = np.where(out, 0, k*np.clip(1.4-rel*6, 0, 1)); sp = np.hypot(mv[..., 0], mv[..., 1]); q = q*np.clip(1.25-sp/60., .35, 1); d = np.abs(p-c).max(2); q = q*np.clip(1.1-d*5, .25, 1)
        y = x*(1-q[..., None])+c*q[..., None]; self.prev = y; self.pd = depth.copy(); return np.expm1(y)/4
