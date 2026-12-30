"""20:45. Shared numbers: time, places, moving things. Every part imports this. Units metres, seconds. x right, y away from us, z up.
The room and the world after share ONE coordinate system and ONE viewpoint: desk top centre = origin, z = 0 is the desk top."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[1])
import sys, math, numpy as np
sys.path.insert(0, ROOT+'/lume')
import lume
from lume import TRS, axis_rot, fbm
# ---------------------------------------------------------------- time (film seconds)
T_FLIP = 14.0      # 20:44 -> 20:45. everything in the room freezes: rain, traffic, ticking
T_DONE = 11.7      # the laptop: training reaches 100%, "now improving itself"
T_OPEN = 15.7      # the hole opens in the coffee
T_DIVE = 20.1      # we fall
T_BLACK = 21.6     # all black. ROOM scene ends, WORLD scene begins
T_DROP = 23.5      # we burst through the hanging raindrop, right over the smart highway
T_SITE = 31.4      # we pass the working floor of the tower that robots and people build together
T_REVEAL = 36.8    # highest point: the whole city, the space elevator, a ship on its way up
T_WARD = 43.2      # we fly slowly through the hospital wing, in at one open end ...
T_BELL = 46.3      # ... the last cancer patient rings the bell ...
T_WARD_OUT = 47.3  # ... out at the other end
T_PLAZA = 48.2     # we pass the sky plaza (landing pads, people and robots)
T_HOME = 51.5      # we glide into the studio, over the open edge of the terrace
T_SEAT = 54.1      # we sit at the desk again, same view as before
T_CUP = 54.8       # a robot hand puts the coffee down
T_LIFE = 56.0      # the clock flips to LI|FE
T_END = 58.8
# the hospital runs at two thirds of the speed (a breath of slow motion), so the finished film is WARP seconds longer than these times
_wt = np.arange(0, T_END+.001, .01); _box = lambda a, b: 1/(1+np.exp(-(_wt-a)/.09))-1/(1+np.exp(-(_wt-b)/.09)); _wr8 = 1+.5*_box(43.35, 47.15)+.9*_box(30.9, 32.35); _wf = np.r_[0, np.cumsum((_wr8[1:]+_wr8[:-1])/2*.01)]; WARP = float(_wf[-1]-T_END); T_FILM = float(_wf[-1])
def warp(tf): """seconds in the finished film -> story time used by all parts"""; return float(np.interp(tf, _wf, _wt))
def unwarp(t): """story time -> seconds in the finished film (for the sound)"""; return float(np.interp(t, _wt, _wf))
def scene_at(t): return 'room' if t < T_BLACK else 'world'
def sm(a, b, x): t = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1); return t*t*(3-2*t)          # smoothstep
def sm5(a, b, x): t = np.clip((np.asarray(x, float)-a)/(b-a), 0, 1); return t*t*t*(t*(6*t-15)+10) # softer
def lerp(a, b, k): return np.asarray(a, float)*(1-k)+np.asarray(b, float)*k
# ---------------------------------------------------------------- the desk (z = 0 is its top)
DESK = dict(x=(-.80, .80), y=(-.36, .40), thick=.035, floor=-.74)
CLOCK = dict(pos=(-.36, .17, 0.), yaw=14., size=(.205, .072, .112))        # yaw about z: its face looks at (sin14, -cos14). digits centre z .060, front glass y = -.036 local
CUP = dict(pos=(.10, -.02, 0.), r=.040, h=.090, saucer=.070, coffee_z=.074, handle=-40.)      # coffee surface radius .0355
LAMP = dict(base=(.74, .27, 0.), head=(.60, .10, .42))                      # shade opening looks down and a little to the desk centre
LAPTOP = dict(pos=(.47, -.05, 0.), yaw=-24., base=(.315, .22), lid=.21)     # screen faces us
PLANT = dict(pos=(-.64, .20, 0.), pot_r=.065, pot_h=.12)
PILE = dict(pos=(-.13, -.06, 0.), yaw=6.)                                   # the bills
DRAWING0 = dict(pos=(-.115, -.025, .0008), yaw=-9.)                         # the drawing under the bills. its upper right corner (the sun) peeks out
PHONE = dict(pos=(-.005, -.205, 0.), yaw=20.)
NOODLES = dict(pos=(.24, .24, 0.), r=.05, h=.11)
JAR_OLD = dict(pos=(.31, .30, 0.), r=.036, h=.10)                               # AFTER: jar of wild flowers, the drawing leans on it
CRAYONS_OLD = dict(pos=(-.13, .27, 0.))
PILLS = dict(pos=(-.21, .22, 0.)); BLISTER = dict(pos=(.035, .15, 0.), yaw=-30.)
KEYS = dict(pos=(.27, -.235, 0.)); GLASSES = dict(pos=(-.45, -.10, 0.), yaw=24.); PEN = dict(pos=(-.30, -.16, 0.), yaw=62.)
WALL_Y = .52       # inner face of the window wall
WINDOW = dict(x=(-1.15, 1.15), z=(.10, 1.45), mullions=(-.62, .62), glass_y=.57)
ROOM = dict(x=(-1.7, 1.9), y=(-2.6, .52), z=(-.74, 1.75))
# ---------------------------------------------------------------- the hero view H: the seat at the desk. first seen at 9.6 s (rain, city), again at the end (the world after)
H_EYE = np.array([0., -.95, .46]); H_PITCH = -4.; H_FOV = 66.
H_DIR = np.array([0., math.cos(math.radians(H_PITCH)), math.sin(math.radians(H_PITCH))]); H_UP = np.array([0., -math.sin(math.radians(H_PITCH)), math.cos(math.radians(H_PITCH))])
def project_H(P, asp=16/9):
    """world points -> picture coordinates in the hero view: x -1..1 left to right, y -1..1 bottom to top, and depth"""
    d = np.asarray(P, float)-H_EYE; w = d @ H_DIR; t = math.tan(math.radians(H_FOV/2)); return d[..., 0]/w/t, (d @ H_UP)/w/(t/asp), w
PAPER = (.297, .210)            # the drawing, A4 landscape
PAPER_DIST = .30                # it hangs this far in front of H, square to the view, before it sinks
def project_paper(P):
    """world points -> metres on the paper (x right, y up, origin its centre) so that drawing and world line up exactly when seen from H"""
    d = np.asarray(P, float)-H_EYE; w = d @ H_DIR; return d[..., 0]/w*PAPER_DIST, (d @ H_UP)/w*PAPER_DIST
# ---------------------------------------------------------------- the land (same ground and the same curves before and after)
SUN_AZ, SUN_EL = -58., 21.      # degrees, seen from H: from the left and a little ahead, a clear morning
SUN_DIR = np.array([math.sin(math.radians(SUN_AZ))*math.cos(math.radians(SUN_EL)), math.cos(math.radians(SUN_AZ))*math.cos(math.radians(SUN_EL)), math.sin(math.radians(SUN_EL))])
WATER_Z = -26.
# BEFORE: this curve is the jammed road. AFTER: it is the river.
_RC = np.array([[520, 10], [330, 45], [190, 78], [95, 112], [38, 150], [6, 205], [14, 262], [42, 318], [84, 388], [96, 455], [62, 540], [54, 640], [96, 760], [150, 900], [170, 1100], [120, 1400], [160, 1900]], float)
def _spline(C, n=40):
    out = []
    for i in range(len(C)-1):
        p0, p1, p2, p3 = C[max(i-1, 0)], C[i], C[i+1], C[min(i+2, len(C)-1)]; t = np.linspace(0, 1, n, endpoint=False)[:, None]; out.append(.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
    return np.vstack(out+[C[-1:]])
RIVER = _spline(_RC)            # (n,2) centre line, from near right to far
RIVER_W = 19.                   # half width of deck A, the main highway
_RS = np.r_[0, np.cumsum(np.linalg.norm(np.diff(RIVER, axis=0), axis=1))]
def river_at(s):
    """point (x,y) and unit direction on the centre line, s metres from its near end"""
    s = np.asarray(s, float); x = np.interp(s, _RS, RIVER[:, 0]); y = np.interp(s, _RS, RIVER[:, 1]); e = 2.; dx = np.interp(s+e, _RS, RIVER[:, 0])-np.interp(s-e, _RS, RIVER[:, 0]); dy = np.interp(s+e, _RS, RIVER[:, 1])-np.interp(s-e, _RS, RIVER[:, 1]); l = np.hypot(dx, dy); return np.stack([x, y], -1), np.stack([dx/l, dy/l], -1)
_kd = None
def river_dist(x, y):
    """distance to the centre line, and arc length s of the nearest point"""
    global _kd
    from scipy.spatial import cKDTree
    if _kd is None: _kd = cKDTree(RIVER)
    q = np.stack([np.asarray(x, float).ravel(), np.asarray(y, float).ravel()], 1); d, i = _kd.query(q); return d.reshape(np.shape(x)), _RS[i].reshape(np.shape(x))
GROUND = -26.                    # the city floor, flat
def ground(x, y): return np.full(np.broadcast(np.asarray(x, float), np.asarray(y, float)).shape, GROUND)
def on_ground(x, y): return np.array([x, y, GROUND])
class Lane:
    """a smooth 3-D curve to drive or fly along. pts (n,3). s = metres from its start.
    at(s, off, up) -> points: off = metres to the RIGHT of the driving direction, up = metres above. frame(s) -> pos, forward, right, up. mats(s, off, up, bank) -> (n,4,4) with local x = right, y = forward, z = up"""
    def __init__(self, pts, name='', closed=False):
        P = np.asarray(pts, float); n = 40; out = []; m = len(P)
        for i in range(m if closed else m-1):
            g = (lambda j: P[j % m]) if closed else (lambda j: P[min(max(j, 0), m-1)]); p0, p1, p2, p3 = g(i-1), g(i), g(i+1), g(i+2); t = np.linspace(0, 1, n, endpoint=False)[:, None]; out.append(.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t**3))
        Q = np.vstack(out+[P[:1] if closed else P[-1:]]); S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; self.len = S[-1]; self.closed = closed; self.name = name; k = max(int(self.len/2), 8); self.S = np.linspace(0, self.len, k); self.P = np.stack([np.interp(self.S, S, Q[:, j]) for j in range(3)], 1)
        T = np.gradient(self.P, axis=0); self.T = T/np.linalg.norm(T, axis=1, keepdims=True); h = np.unwrap(np.arctan2(self.T[:, 1], self.T[:, 0])); self.curv = np.convolve(np.pad(np.gradient(h)/np.gradient(self.S), 8, 'edge'), np.ones(17)/17, 'valid')      # + = turns left
    def _i(self, A, s): s = np.asarray(s, float); s = s % self.len if self.closed else s; return np.stack([np.interp(s, self.S, A[:, j]) for j in range(3)], -1) if A.ndim > 1 else np.interp(s, self.S, A)
    def frame(self, s, bank=0.):
        """bank: 1 = lean into the turns like a train or an aircraft at about 45 m/s, 0 = level"""
        p, f = self._i(self.P, s), self._i(self.T, s); f = f/np.linalg.norm(f, axis=-1, keepdims=True); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r, axis=-1, keepdims=True); u = np.cross(r, f)
        if bank: a = np.clip(bank*np.arctan(self._i(self.curv, s)*45**2/9.8), -.7, .7)[..., None]; r, u = r*np.cos(a)+u*np.sin(a), u*np.cos(a)-r*np.sin(a)
        return p, f, r, u
    def at(self, s, off=0., up=0., bank=0.): p, f, r, u = self.frame(s, bank); return p+r*np.asarray(off, float)[..., None]+u*np.asarray(up, float)[..., None]
    def mats(self, s, off=0., up=0., bank=0., flip=False):
        """flip: vehicles that drive the other way"""
        s = np.atleast_1d(np.asarray(s, float)); p, f, r, u = self.frame(s, bank); M = np.zeros((len(s), 4, 4)); k = -1. if flip else 1.; M[:, :3, 0] = r*k; M[:, :3, 1] = f*k; M[:, :3, 2] = u; M[:, :3, 3] = p+r*np.broadcast_to(off, len(s))[:, None]+u*np.broadcast_to(up, len(s))[:, None]; M[:, 3, 3] = 1; return M
def flow(lane, speed, gap, seed=0, jitter=.35):
    """an endless stream on a lane: returns f(t) -> s (n,) in metres, one per vehicle, always the same vehicle at the same index. speed in m/s (negative = drives towards s 0), gap = mean distance in metres.
    A vehicle that reaches the end starts again at the other end, so compare s(t) and s(t+dt) and hide it (scale 0) when it jumped."""
    r = np.random.default_rng(seed); n = max(int(lane.len/gap), 1); s0 = (np.arange(n)+r.uniform(-jitter, jitter, n))*lane.len/n; return lambda t: (s0+speed*t) % lane.len
# ---------------------------------------------------------------- AFTER: the roads. decks are ribbons along these lanes. z = road surface. width = full width in metres
DECK_A = -20.                    # main smart highway on the same curve as the jammed road, 6 m over the ground, 38 m wide
_far = np.array([[60, 2400], [180, 3000]], float); _m = np.vstack([_RC, _far])
HWY = Lane(np.c_[_m, np.full(len(_m), DECK_A)], 'main')     # s grows from the near right end to the far city. right of the driving direction = lanes that go AWAY from us
HWY_LANES = (4.6, 8.4, 12.2, 16.)                           # lane centres left and right of the middle. |off| < 2.6 is the median: light strip, no cars. WE FLY THERE at z about -16.5
ROADS = [                                                   # (Lane, full width). all are decks with traffic both ways, one lane each side per 7 m
    (HWY, 38.),
    (Lane([(-420, 150, -10), (-260, 235, -7), (-130, 305, -6), (-20, 338, -4), (70, 330, -4), (160, 300, -5), (300, 290, -8), (480, 330, -12)], 'cross'), 15.),       # crosses over the highway at y 332: we shoot under it
    (Lane([(520, 60, -11), (330, 98, -8), (215, 150, -3), (140, 250, 3.5), (128, 350, 6), (150, 430, 9), (225, 465, 14), (330, 455, 14), (520, 420, 8)], 'right'), 12.),       # flyover on the right
    (Lane([(-420, 480, 2), (-240, 505, 8), (-110, 520, 14), (-10, 545, 18), (90, 560, 16), (180, 590, 10), (330, 640, 4), (560, 660, 0)], 'far'), 15.),
    (Lane([(182+23*math.cos(a)+(0 if i else 0), 384+23*math.sin(a), -20+i*2.05) for i, a in enumerate(np.linspace(-.5*math.pi, 6.5*math.pi, 43))], 'helix'), 8.),       # cars climb round tower 3
    (Lane([(-420, 690, -6), (-250, 660, 6), (-120, 700, 22), (0, 745, 30), (120, 750, 26), (260, 770, 14), (520, 820, 0)], 'far2'), 15.)]
MAGLEV = Lane(np.vstack([[(460, -30, -9), (300, -14, -9)], np.c_[np.array([[170, 18], [62, 62], [2, 118], [-24, 190], [-20, 262], [6, 330], [36, 392], [30, 470], [10, 548], [6, 630], [44, 760], [96, 900], [116, 1100], [66, 1400], [106, 1900]], float), np.r_[-8, -6, -3, 0, 3, 5, 5, 6, 7, 8, 10, 10, 10, 10, 10]]]), 'maglev')     # z = top of the guideway. left of the highway, higher than deck A
# ---------------------------------------------------------------- AFTER: the sky lanes, flying cars in layers. half width of a lane 6 m, vehicles in two or three rows
SKY = [
    Lane([(-900, 640, 96), (-420, 600, 92), (-180, 560, 88), (-40, 556, 86), (60, 590, 86), (130, 660, 88), (120, 800, 92), (60, 960, 98), (70, 1300, 110), (160, 2000, 130)], 'sky0'),      # we join this one at 33-35 s
    Lane([(160, 2000, 150), (-60, 1200, 150), (-60, 900, 146), (74, 770, 140), (170, 752, 133), (206, 604, 120), (184, 470, 102), (130, 352, 82), (60, 240, 62), (-20, 150, 52), (-160, 90, 50), (-420, 60, 56), (-900, 90, 70)], 'sky1'),      # comes back towards us: we dive beside it at 38-42 s
    Lane([(900, 120, 60), (420, 170, 46), (200, 190, 38), (60, 176, 32), (-60, 190, 30), (-200, 210, 34), (-480, 190, 46), (-900, 230, 60)], 'sky2'),      # across the hero view, right to left
    Lane([(-900, 330, 74), (-420, 312, 64), (-160, 300, 58), (0, 300, 56), (150, 286, 58), (330, 300, 66), (900, 260, 80)], 'sky3'),      # across the hero view, left to right
    Lane([(-900, 780, 190), (-300, 790, 180), (60, 770, 176), (420, 760, 180), (900, 800, 190)], 'sky4'),
    Lane([(900, 480, 130), (420, 492, 124), (60, 500, 120), (-200, 480, 122), (-900, 500, 130)], 'sky5'),
    Lane([(-300, 1700, 240), (-200, 1100, 230), (60, 1040, 226), (330, 1060, 230), (900, 1300, 250)], 'sky6')]
# ---------------------------------------------------------------- AFTER: the towers. x, y, height above the ground, radius, yaw. same places as BEFORE
TOWERS = [(-62, 262, 46, 14, 10), (92, 236, 41, 13, -14), (-30, 352, 72, 15, 24), (192, 384, 60, 15, 5), (8, 462, 58, 13, -20), (262, 540, 88, 17, 12), (-112, 418, 52, 14, 0), (14, 690, 126, 21, 18), (232, 684, 82, 16, -8), (-92, 622, 88, 18, 30), (150, 830, 150, 22, 0), (-196, 706, 72, 16, 12), (306, 868, 98, 18, 20), (-10, 960, 118, 20, -12)]
TOWERS2 = [(-66, 262, 168, 15, 10), (98, 236, 128, 14, -14), (-58, 368, 118, 15, 24), (182, 384, 118, 14, 5), (4, 466, 57, 14, -20), (262, 540, 230, 19, 12), (-112, 418, 205, 16, 0), (-26, 692, 262, 23, 18), (236, 684, 300, 19, -8), (-104, 622, 236, 20, 30), (268, 930, 340, 24, 0), (-196, 706, 330, 19, 12), (420, 1040, 430, 22, 20), (-70, 960, 320, 22, -12)]
I_SITE, I_HELIX, I_PLAZA = 4, 3, 1      # the tower still being built (top floor = SITE), the tower with the climbing road, the tower with the sky plaza
SITE = dict(pos=(4., 466., 31.), r=14.)                      # working floor (disc) of the unfinished tower. we pass its right side (x about 32) at T_SITE, eye about z 34
PLAZA = dict(pos=(72., 224., 27.), r=15.)                    # round sky plaza, tied to tower 1 by a bridge. we pass on its left at T_PLAZA, facing home
WARD = dict(a=(76., 284., 36.), b=(62., 250., 36.), w=13., h=4.6)      # hospital wing: a long glass hall, floor centre line from a (we come in) to b (we go out), w wide, h high, both ends open. tied to tower 1 by a bridge on its +x side. we fly through it with the eye about 1.65 m above the floor
ELEVATOR = dict(pos=(236., 2390.), base_r=70.)               # the space elevator: tether straight up into the sky, climbers with lights on it
LAUNCH = dict(pos=(-330., 2500.), t0=33.2)                   # a ship climbs from here
STUDIO = dict(x=(-4.6, 5.4), y=(-5.5, 5.0), z=(-.74, 2.75), tower=dict(x=(-26., 28.), y=(-46., 5.), top=150.))      # AFTER: the desk stands in a studio on an open terrace, on the 8th floor of a tower. edge of the terrace y 5
ROBO_DESK = dict(pos=(.84, .52, -.74), facing=(-.80, -.60))  # the robot that brings the coffee
PAIR = dict(human=(-1.75, 3.7, -.74), robot=(-.95, 4.05, -.74))                 # a person and a robot at work together on the terrace
CUP2 = dict(pos=(.20, .02, 0.))                              # where the robot puts the cup
# ---------------------------------------------------------------- the raindrop we fly through
DROP = np.array([9.0, 236., -16.4]); DROP_R = .07
DROP_DIR = np.array([.20, .979, .015]); DROP_DIR = DROP_DIR/np.linalg.norm(DROP_DIR)
# ---------------------------------------------------------------- the hole
def hole(t):
    """centre and Schwarzschild radius of the black hole. it opens in the coffee and rises"""
    k = sm5(16.9, 19.4, t); c = lerp((CUP['pos'][0], CUP['pos'][1], CUP['coffee_z']-.004), (.085, .02, .262), k); a = max(0., t-T_OPEN); rs = .0042*float(sm(0, 1.4, a))+.020*float(sm5(1.0, 3.0, a))+.036*float(sm5(2.6, 5.0, a)); return c, rs
def swirl(M0, t, seed=0, light=1., t0=None):
    """transform of a loose thing on the desk. M0: its 4x4 at rest. light: 1 paper, .5 pen, .2 phone, .08 laptop. It rests until the hole wakes up, lifts, circles, spirals in.
    returns 4x4, and scale goes to 0 when it is swallowed."""
    r = np.random.default_rng(seed*7919+13); M0 = np.asarray(M0, float); p0 = M0[:3, 3].copy(); hc, _ = hole(max(t, T_OPEN)); d0 = p0-hc; R0 = math.hypot(d0[0], d0[1])+1e-6; wake = (t0 if t0 is not None else 16.3+1.5*R0+.9*(1-light)+r.uniform(-.25, .35)); a = t-wake
    if a <= 0: return M0
    life = 3.0+1.4*(1-light)+r.uniform(-.5, .6); k = min(a/life, 1.); lift = (.16+.30*r.random())*sm5(0, 1.5, a)*(1-.55*k); ang0 = math.atan2(d0[1], d0[0]); Rm = .20+.13*r.random(); R = (R0+(Rm-R0)*float(sm(0, .5, k)))*(1-k**2.6)+.01; w = 1.1*float(sm(0, .5, k))*a+2.2*(max(a-.5, 0)**1.7)*.35/(max(R, .07)/.25)**.25; ang = ang0+w
    c = lerp(p0, hc, float(sm(0, .55, k))); tilt = .22*r.uniform(-1, 1); p = np.array([hc[0]+R*math.cos(ang), hc[1]+R*math.sin(ang), c[2]*0+(p0[2]*(1-float(sm(0, .7, k)))+hc[2]*float(sm(0, .7, k)))+lift*.35*(1-k)+R*(.62*float(sm(0, .3, k))+.4*tilt)*math.sin(ang)]); ax = r.normal(size=3); ax /= np.linalg.norm(ax); spin = axis_rot(ax, math.degrees(1.3*a*float(sm(0, .8, a))*(.4+light)*r.uniform(.6, 1.3))); M = np.eye(4); s = float((1-.55*sm(.25, .85, k))*(1-sm(.93, 1., k))*(1-sm(20.5, 20.95, t))); M[:3, :3] = spin[:3, :3] @ M0[:3, :3]*max(s, 1e-4); M[:3, 3] = p; return M
def frozen(t): """clock for things that stop dead at T_FLIP (rain, traffic, falling leaf)"""; return min(t, T_FLIP)
