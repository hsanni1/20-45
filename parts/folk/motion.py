"""time functions shared by the builds and the part. no numba here"""
import numpy as np, math
F0, F1, FPS = 40., 48.3, 30.
def sm(a, b, x): t = min(max((x-a)/(b-a), 0.), 1.); return t*t*(3-2*t)
def oar(phi, m):
    """rower's frame (he looks at +y, the stern). returns handle point and blade direction for side m, phi 0..1 of the stroke"""
    a = 2*math.pi*phi; lock = np.array([m*.70, .40, .50]); y = .05-.24*math.cos(a); z = .20-.075*math.sin(a); d = np.array([-m*.50, y, z]); d = d/np.linalg.norm(d); return lock+d*.62, lock, d
def oar_mat(phi, m): h, l, d = oar(phi, m); z = -d; x = np.cross([0, 0, 1.], z); x /= np.linalg.norm(x); M = np.eye(4); M[:3, 0] = x; M[:3, 1] = np.cross(z, x); M[:3, 2] = z; M[:3, 3] = l; return M    # local z runs from the lock out to the blade
ROW, WAVE = 2.4, .8
