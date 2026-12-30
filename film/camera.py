"""The eyes. cam(t) -> dict for lume.Scene.camera. One unbroken path in three stretches joined where the picture is all black (21.6 s) and all sun (38.4 s)."""
import math, numpy as np
from . import layout as L
from scipy.interpolate import PchipInterpolator
C = lambda *a: np.array(a, float)
_h = L.H_EYE+L.H_DIR*2.; cl = L.CLOCK['pos']; cup = C(*L.CUP['pos'])
#   t      eye                     looks at                 fov   sharp at (point)           aperture (lens radius, m)
A = [(0.0, (-.262, -.060, .088), (-.317, .125, .060), 38, (-.317, .128, .060), .0040),
     (1.6, (-.258, -.095, .096), (-.320, .125, .059), 38, (-.317, .128, .060), .0040),
     (3.3, (-.225, -.285, .150), (-.300, .120, .050), 43, (-.330, .130, .060), .0055),
     (4.7, (-.135, -.430, .235), (-.110, -.020, .000), 45, (-.030, .035, .000), .0050),
     (6.0, (-.010, -.480, .235), (.030, -.140, .010), 46, (-.005, -.190, .008), .0050),
     (7.4, (.150, -.520, .270), (.390, .000, .090), 48, (.430, .030, .110), .0050),
     (8.4, (.080, -.780, .400), (.110, .500, .260), 58, (.000, .570, .400), .0030),
     (9.2, tuple(L.H_EYE), tuple(_h), L.H_FOV, (.0, 60., .0), .0016),
     (10.4, tuple(L.H_EYE+C(0, .012, 0)), tuple(_h+C(0, .012, 0)), L.H_FOV, (.0, 60., .0), .0016),
     (11.45, (.300, -.480, .220), (.418, .000, .128), 37, (.430, .030, .120), .0040),
     (13.3, (.306, -.440, .212), (.414, .000, .130), 34, (.430, .030, .120), .0040),
     (13.85, (.320, -.420, .186), (-.110, .080, .060), 42, (-.340, .130, .060), .0060),
     (14.7, (.322, -.405, .174), (-.120, .080, .060), 42, (-.340, .130, .060), .0060),
     (15.8, (.185, -.250, .270), (.095, -.015, .070), 42, (.100, -.020, .074), .0040),
     (17.0, (.120, -.300, .390), (.100, -.005, .085), 46, (.100, -.020, .080), .0030),
     (18.6, (.030, -.720, .400), (.090, .010, .215), 58, (.085, .020, .230), .0022),
     (20.1, (.010, -.760, .330), (.086, .020, .258), 60, (.085, .020, .262), .0020),
     (20.9, (.050, -.360, .290), (.085, .020, .262), 64, (.085, .020, .262), .0010),
     (21.35, (.076, -.072, .268), (.085, .020, .262), 66, (.085, .020, .262), .0000),
     (21.7, (.081, -.052, .264), (.085, .020, .262), 66, (.085, .020, .262), .0000)]
D, U = L.DROP, L.DROP_DIR
def _w(t):  # helper: point on the whale's flank
    c, a = L.whale(t); return c
_wa, _wb = C(*L.WARD['a']), C(*L.WARD['b']); _wd = (_wb-_wa)/np.linalg.norm(_wb-_wa); _wr = np.cross(_wd, (0, 0, 1.))
WD = lambda x, y, z: tuple(_wa+_wr*x+_wd*y+C(0, 0, z))      # hospital hall: right, along, up
T0 = L.T_DROP; UP = C(0, 0, 1)
B = [(21.5, D-U*2.60, D, 58, D, .0), (22.1, D-U*1.95, D, 58, D, .0), (22.8, D-U*.62, D+U*2, 60, D, .0), (T0, D-U*.005, D+U*20, 66, D+U*30, .0), (T0+.45, D+U*4+C(0, 0, .1), D+U*60+C(2, 0, -1), 74, D+U*30, .0),
     (25.0, (22.0, 280., -16.2), (62., 352., -13.), 76, (60., 340., -18.), .002), (26.2, (45., 326., -15.6), (92., 420., -9.), 76, (80., 390., -15.), .002), (27.4, (73., 372., -13.8), (96., 470., 0.), 74, (90., 430., -10.), .002), (28.6, (85., 412., -7.), (52., 500., 20.), 72, (60., 470., 10.), .002),
     (29.7, (74., 438., 10.), (6., 466., 32.), 66, (10., 466., 30.), .002), (30.5, (46., 447., 28.5), (6., 465., 32.8), 62, (12., 464., 32.), .003), (31.1, (30.5, 454., 33.5), (8., 465., 32.3), 60, (13., 463., 32.), .003), (31.7, (25.8, 461.5, 33.5), (8., 467.3, 31.6), 62, (13., 466., 32.), .003), (32.25, (25.2, 469., 34.0), (9., 472.3, 32.0), 63, (13., 471., 32.), .003), (32.8, (29.5, 484., 41.), (26., 520., 50.), 68, (28., 510., 46.), .002), (33.5, (43., 514., 59.), (70., 640., 88.), 70, (70., 620., 86.), .002),
     (34.5, (78., 574., 86.), (128., 760., 104.), 74, (120., 700., 96.), .002), (35.6, (106., 640., 142.), (176., 1300., 180.), 74, (160., 1200., 170.), .002), (36.8, (124., 690., 196.), (196., 1500., 190.), 74, (190., 1400., 180.), .002), (38.2, (158., 706., 196.), (420., 560., 110.), 74, (300., 560., 110.), .002),
     (39.4, (178., 640., 156.), (130., 380., 70.), 74, (140., 480., 90.), .002), (40.6, (150., 490., 100.), (60., 230., 34.), 72, (90., 330., 60.), .002), (41.5, (108., 376., 64.), (70., 262., 35.), 70, (70., 260., 36.), .002), (42.3, (86.5, 314., 43.), (68., 262., 36.5), 66, (72., 275., 37.), .002), (42.8, (79.6, 294.3, 38.4), (67.8, 262., 37.3), 66, (72., 275., 37.), .002),
     (43.25, WD(.1, .3, 1.7), WD(-.6, 20, 2.0), 66, WD(-2., 14, 1.5), .002), (44.0, WD(.35, 6.2, 1.66), WD(-2.5, 19.5, 2.25), 64, WD(-2.6, 15.5, 1.5), .002), (44.6, WD(.55, 10.4, 1.62), WD(-2.7, 20.5, 2.35), 64, WD(-2.8, 18., 1.5), .002), (45.0, WD(.35, 13.6, 1.62), WD(-1.6, 21.5, 2.1), 64, WD(-2., 20., 1.8), .002),
     (45.42, WD(-.75, 17.0, 1.55), WD(2.75, 21.2, 1.12), 62, WD(3.3, 20.8, 1.), .002), (45.95, WD(-.1, 22.4, 1.60), WD(-.9, 33., 1.7), 63, WD(-2., 32.8, 1.5), .002), (46.35, WD(.55, 26.2, 1.62), WD(-2.25, 33., 1.85), 62, WD(-1.9, 32.8, 1.5), .003), (46.98, WD(.85, 27.7, 1.60), WD(-2.1, 33.2, 1.85), 62, WD(-1.9, 32.8, 1.5), .003), (47.32, WD(.55, 31.0, 1.6), WD(.0, 44., .9), 65, WD(-1., 36., 1.5), .002), (47.68, WD(0, 38.7, 1.2), (54., 207., 28.), 68, (54., 215., 30.), .002),
     (48.2, (51.5, 222., 34.), (42., 176., 19.), 68, (44., 190., 28.), .002)]
B += [(t+5.8, *q) for t, *q in [(43.2, (38., 180., 25.), (4., 0., 1.), 62, (0., 0., 0.), .002),
     (44.2, (16., 82., 11.), (.6, -1., 0.), 52, (0., 0., 0.), .002), (45.0, (6.4, 22., 3.6), (0., -.4, .1), 50, (0., 0., 0.), .002), (45.7, (3.3, 5.6, 1.35), (0., 0., .1), 54, (0., 0., .1), .002), (46.3, (2.25, 2.0, .92), (.1, .05, .15), 60, (.5, .3, .1), .002), (47.0, (1.72, -.05, .66), (.05, .15, .14), 64, (.2, .1, .1), .0016), (47.65, (.98, -1.02, .54), (-.02, .55, .22), L.H_FOV, (.2, .1, .1), .0014),
     (48.3, L.H_EYE, L.H_EYE+L.H_DIR*2, L.H_FOV, (.20, .02, .05), .0011), (50.0, L.H_EYE, L.H_EYE+L.H_DIR*2, L.H_FOV, (-.2, .1, .06), .0010), (51.0, L.H_EYE+C(0, .01, .001), L.H_EYE+L.H_DIR*2+C(0, .01, .001), L.H_FOV, (0., 60., 0.), .0012), (53.2, L.H_EYE+C(0, .03, .004), L.H_EYE+L.H_DIR*2+C(0, .03, .004), L.H_FOV, (0., 60., 0.), .0012)]]
def _bake(K, s=.16, hz=120):
    t = np.array([k[0] for k in K]); eye = np.array([k[1] for k in K], float); tg = np.array([k[2] for k in K], float); dd = tg-eye; dist = np.linalg.norm(dd, axis=1); dr = dd/dist[:, None]; fo = np.einsum('ij,ij->i', np.array([k[4] for k in K], float)-eye, dr)
    V = np.column_stack([eye, dr, [k[3] for k in K], np.log(np.maximum(fo, .01)), [k[5] for k in K]]); T = np.arange(t[0], t[-1]+1/hz, 1/hz); X = PchipInterpolator(t, V, axis=0)(np.clip(T, t[0], t[-1])); n = int(3*s*hz); g = np.exp(-.5*(np.arange(-n, n+1)/hz/s)**2); g /= g.sum(); P = np.vstack([2*X[:1]-X[n:0:-1], X, 2*X[-1:]-X[-2:-n-2:-1]]); return T, np.column_stack([np.convolve(P[:, i], g, 'valid') for i in range(X.shape[1])])
_A, _B = _bake(A), _bake(B, .22)
def _n(t, s): # slow drift, sum of sines, about -1..1
    return .5*math.sin(1.31*t+s)+.3*math.sin(2.17*t+1.7*s+1)+.2*math.sin(3.71*t+2.3*s+2)
def cam(t):
    T, X = _A if t < L.T_BLACK else _B; x = np.array([np.interp(t, T, X[:, i]) for i in range(X.shape[1])]); eye = x[:3].copy(); d = x[3:6]/np.linalg.norm(x[3:6]); fov = x[6]; foc = math.exp(x[7])
    # life: breath and tiny head drift, scaled to how close we are
    amp = 1. if t < 19.5 else (0. if t < T0+.4 else 12.*float(1-L.sm(41.6, 42.8, t)+L.sm(47.2, 48., t)-L.sm(49.4, 51.2, t))+.8); eye = eye+C(_n(t, 1), .4*_n(t, 5), .8*_n(t*.8, 3))*.0016*amp; r = .0016*(amp if amp < 2 else 1.6); d = d+C(_n(t*.9, 8), 0, _n(t*.8, 11))*r; d /= np.linalg.norm(d)
    roll = .25*_n(t*.6, 20)*(1 if amp else 0)
    if L.T_DROP+.6 < t < 52.8: # bank into the turns of the flight
        h = .25; a = np.array([np.interp(t+h, T, X[:, i]) for i in range(6)]); b = np.array([np.interp(t-h, T, X[:, i]) for i in range(6)]); ya = math.atan2(a[3], a[4])-math.atan2(b[3], b[4]); roll += float(np.clip(math.degrees(ya)/(2*h)*.42, -15, 15))*float(1-L.sm(50.4, 51.8, t))*float(1-L.sm(42.2, 42.9, t)*(1-L.sm(47.6, 48.3, t)))
    return dict(eye=eye, target=eye+d*max(foc, .02), fov=float(fov), roll=roll, focus=max(foc, .01), aperture=float(max(x[8], 0.)))
def kw(t, dt, fps=30.):
    """camera keywords for a frame that opens at t and closes at t+dt"""
    a, b, p = cam(t), cam(t+dt), cam(t-1/fps); s = lambda u, v: u < L.T_BLACK <= v
    if s(t, t+dt): b = a
    if s(t-1/fps, t): p = a
    return dict(eye=a['eye'], target=a['target'], fov=a['fov'], roll=a['roll'], focus=a['focus'], aperture=a['aperture'], eye1=b['eye'], target1=b['target'], fov1=b['fov'], roll1=b['roll'], focus1=b['focus'], prev=p)

_TT = np.arange(L.T_DROP, L.T_END+.01, 1/48.); _EE = None
def clearance(P, t):
    """distance (metres) from points P (n,3) to the camera's eye at time t. use it to keep moving things out of our face: hide or shift a vehicle that comes nearer than its own size + 2 m"""
    return np.linalg.norm(np.asarray(P, float)-cam(t)['eye'], axis=-1)
def path_distance(P):
    """for things that stand still: nearest distance of each point to the whole flight path after the drop, and the time when that happens"""
    global _EE
    if _EE is None: _EE = np.array([cam(t)['eye'] for t in _TT])
    from scipy.spatial import cKDTree
    d, i = cKDTree(_EE).query(np.asarray(P, float)); return d, _TT[i]
