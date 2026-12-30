"""Sky, clouds, sun, air: the light of the second half of the film.
ring_dir(u, k): the great ring. u 0 = right foot on the horizon, 1 = left foot; k -1 = inner (lower) edge, 0 = middle, 1 = outer edge. Unit directions, x right, y away, z up."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, math; sys.path.insert(0, ROOT+'/lume'); sys.path.insert(0, ROOT)
import numpy as np
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__))
# ---------------------------------------------------------------- the ring: seen from a planet's surface at latitude RING_LAT, radius in planet radii, its top in the direction RING_AZ (degrees, 0 = straight ahead, + right)
RING_LAT, RING_AZ, RING_R = 40., -12.5, (1.735, 1.875)
#            from  to   colour (linear rgb), k from -1 (inner, lower edge) to 1 (outer edge)
RING_BANDS = [(-1.0, -.66, (.72, .80, .95)), (-.72, -.22, (1.0, .74, .34)), (-.26, .16, (1.0, .50, .44)), (.14, .66, (1.0, .84, .60)), (.62, 1.0, (1.0, .62, .50))]   # five soft wide bands
def ring_dir(u, k=0.):
    """unit direction(s) on the ring. u, k: numbers or arrays"""
    u = np.asarray(u, float); a = (RING_R[0]+RING_R[1])/2+np.asarray(k, float)*(RING_R[1]-RING_R[0])/2; f = math.radians(RING_LAT); A = math.radians(RING_AZ); l0 = np.arccos(1/(a*math.cos(f))); l = l0*(1-2*u)
    s = a*math.sin(f)*np.cos(l); e = a*np.sin(l); z = a*math.cos(f)*np.cos(l)-1; d = np.stack(np.broadcast_arrays(s*math.sin(A)+e*math.cos(A), s*math.cos(A)-e*math.sin(A), z), -1); return d/np.linalg.norm(d, axis=-1, keepdims=True)
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):
        self.S = S; seen = np.load(HERE+'/sky_seen.npy', mmap_mode='r'); S.env(seen, which='seen'); S.env(np.load(HERE+'/sky_light.npy'), which='light'); self.update(24.)
    def update(self, t):
        S = self.S; S.sun(L.SUN_DIR, E=(21., 17.2, 12.6), angle=.6, vis=7.); S.fog(.00030, 90, L.GROUND, (.30, .39, .54), (1.5, 1.15, .75), .7, 9000); S.opts(ambient=(.30, .30, .30))
