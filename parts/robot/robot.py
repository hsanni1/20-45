"""THE ROBOT: a 1.74 m humanoid work robot for every scene. Rigid parts, forward kinematics.
    from parts.robot import robot                                   # with the repo root in sys.path
    R = robot.Robot(S, style='studio'|'site', lod=0|1|2)            # prototypes once per scene and look. lod0 close up, lod1 from 8 m, lod2 beyond 40 m
    h = R.add(M, pose, belt=False, props=())                        # M: 4x4 at the feet on the floor, local +y = forward, z up. props: 'torch' in the right hand, 'tablet' lying on the left
    h.set(M, pose, M1=None, pose1=None)                             # shutter open and close: give M1 and/or pose1 for motion blur
    h.show(on)
    POSES[name], pose(**joints), blend(a, b, k), walk(phase, stride), hand(M, pose, side), reach(M, pose, side, target, body), plant(pose, r, l), grip_cylinder(radius)
    bake(style, lod, pose, belt, props) -> mesh dicts merged by material (names), palette(S, style) -> {name: material id} for them
POSE: dict of angles in degrees (x y z in metres). pose(elbow=40, r_shoulder=70, ...) starts from a neutral stand. Without r_/l_ a side joint is set on both sides.
  body   x y z shift of the hips, yaw (+ left), lean (whole body forward from the hips), roll (+ to the right); waist: bend (forward), side (+ right), turn (+ left); head: nod (down), look (+ left), tilt (+ right)
  arm    shoulder (arm forward/up), out (away from the body), twist (+ turns the forearm inwards), elbow (bend), fore (forearm twist: 0 thumb forward/up, + palm down, - palm up), wrist (bend towards the palm), wrist_side (+ towards the thumb)
  hand   index middle ring little = (knuckle, middle, tip) curl or one number, 0 straight, about 60 a fist; fingers = all four; thumb = (round, fold, joint, tip); spread
  leg    hip (thigh forward), hip_out, hip_twist, knee (bend), ankle (toes up), ankle_out, toe (toes up)
  After changing x y z yaw lean roll or hip joints call plant(pose) to put the feet back on the floor.
PALM FRAME (hand, reach): origin = centre of the grip, the axis of an 8 cm wide cup in the hand; z = towards the thumb edge = axis of the held cylinder; y = where straight fingers point; right hand: x = out through the back of the hand (left hand: from the palm into the grip). So for an upright cup held by its body the target is TRS(centre of the cup, yaw), and yaw 0 has the fingers pointing to +y with the palm facing -x."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os; sys.path.insert(0, ROOT+'/lume')
import numpy as np, lume, importlib.util
from lume import TRS
HERE = os.path.dirname(os.path.abspath(__file__)); _sp = importlib.util.spec_from_file_location('robot_skel', HERE+'/skel.py'); K = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(K)
POSES, STRIDE, HIP, GRIP = K.POSES, K.STRIDE, K.HIP, K.GRIP
pose, blend, walk, hand, reach, plant, grip_cylinder, fk = K.pose, K.blend, K.walk, K.hand, K.reach, K.plant, K.grip_cylinder, K.fk
TORCH_TIP = np.array([0., .110, .160, 1.])      # end of the torch's wire: hand(M, pose, 'r') @ TORCH_TIP (sparks, glow)
HEIGHT = 1.74; TX = HERE+'/tex/'
# ------------------------------------------------------------------ materials
def _mats(style):
    site = style == 'site'; worn = dict(base_tex=TX+'worn.png', rough_tex=TX+'worn_r.png'); clean = worn if site else dict(base_tex=TX+'clean.png', rough_tex=TX+'clean_r.png'); sh = dict(rough=.50, spec=.5, coat=.30, coat_rough=.16, proj='box', tile=.30, vcol=True, noise=.025, noise_scale=7., rough_var=.08, nbump=.006, nbump_scale=45.); white = (.60, .588, .560) if not site else (.56, .54, .495)
    return dict(shell=dict(base=white, **sh, **clean), shell_d=dict(base=tuple(.96*np.array(white)), **{**sh, 'tile': .24}, **worn), accent=dict(base=(.52, .085, .008), **sh, **worn) if site else dict(base=white, **sh, **clean),
        dark=dict(base=(.040, .042, .045), rough=.50, spec=.45, rough_var=.12, noise=.12, noise_scale=30., nbump=.03, nbump_scale=900.), gap=dict(base=(.012, .012, .012), rough=.8, spec=.2),
        weave=dict(base=(.075, .078, .084), base_tex=TX+'weave_c.png', bump_tex=TX+'weave.png', bump=.0009, rough=.78, spec=.3, sheen=.25), metal=dict(base=(.60, .585, .56), metal=1., rough=.30, rough_var=.12, noise=.05, noise_scale=60., nbump=.03, nbump_scale=1500.),
        glass=dict(base=(.0045, .0050, .0062), rough=.055, spec=.55, coat=1., coat_rough=.02, rough_var=.015, noise_scale=12.), rubber=dict(base=(.034, .034, .036) if not site else (.05, .046, .042), rough=.72, spec=.35, noise=.15, noise_scale=40., nbump=.05, nbump_scale=1200.),
        line=dict(base=(.0045, .0050, .0062), rough=.055, spec=.55, coat=1., coat_rough=.02, emit=(8.5, 9.6, 10.), emit_tex=TX+'line.png'), led=dict(base=(.1, .1, .1), rough=.2, emit=(1.2, 7.5, 5.2)), print=dict(base=(.085, .09, .10), rough=.45, spec=.4),
        strap=dict(base=(.055, .05, .04), rough=.85, bump_tex=TX+'weave.png', bump=.0004, sheen=.3), pouch=dict(base=(.22, .13, .06), rough=.7, noise=.35, noise_scale=30., nbump=.08, nbump_scale=500.), orange=dict(base=(.52, .085, .008), rough=.4, noise=.1), copper=dict(base=(.75, .38, .22), metal=1., rough=.35, noise=.4, noise_scale=70.))
def palette(S, style='studio'):
    """{material name: id}. created once per scene and style"""
    c = S.__dict__.setdefault('_robot_mats', {})
    if style not in c: c[style] = {n: S.mat('robot_%s_%s' % (style, n), **k) for n, k in _mats(style).items()}
    return c[style]
# ------------------------------------------------------------------ parts of each level of detail: (mesh, frame) in the body, and on each side
_FJ = [f+str(i) for f in K.FN+('thumb',) for i in range(3)]
_CORE = {0: [('pelvis', 'pelvis'), ('chest', 'chest'), ('head', 'head')]+[('waistring', 'waist%d' % i) for i in range(K.NW)]+[('neckring', 'neck%d' % i) for i in range(K.NN)], 1: [('pelvis', 'pelvis'), ('waist', 'waist'), ('chest', 'chest'), ('neck', 'neck'), ('head', 'head')], 2: [('pelvis', 'pelvis'), ('chest', 'chest'), ('head', 'head')]}
_LIMB = {0: [(n, n) for n in ['cap', 'uarm', 'elbow', 'forea', 'foreb', 'wrist', 'palm', 'thigh', 'hip', 'shin', 'knee', 'ankle', 'foot', 'toe']+_FJ]+[('kneeball', 'knee')], 1: [(n, n) for n in ['cap', 'uarm', 'elbow', 'forea', 'foreb', 'palm', 'thigh', 'hip', 'shin', 'knee', 'ankle', 'foot', 'toe']]+[('kneeball', 'knee')]+[('index%d' % i, 'index%d' % i) for i in range(3)]+[('trio%d' % i, 'middle%d' % i) for i in range(3)]+[('thumb%d' % i, 'thumb%d' % i) for i in range(3)], 2: [(n, n) for n in ('cap', 'uarm', 'forea', 'palm', 'thigh', 'shin', 'foot')]}
_AS = {}
def _asset(l):
    if l not in _AS: _AS[l] = lume.load_asset(HERE+'/robot%d.npz' % l)
    return _AS[l]
def _parts(lod, belt=False, props=()):
    L = [(m, f, 0) for m, f in _CORE[lod]]+[(m, (s, f), s == 'l') for s in ('r', 'l') for m, f in _LIMB[lod]]+([('belt', 'pelvis', 0)] if belt else [])
    return L+[(q, 'prop_'+q, 0) for q in props]
def _frames(p, lod):
    if lod == 1:
        p = dict(p)
        for s in ('r_', 'l_'): p[s+'middle'] = tuple(np.mean([K._c(p[s+f]) for f in K.FN[1:]], 0)); p[s+'spread'] = 0.
    F = fk(p, lod < 2); F['prop_torch'] = F['r', 'palm'] @ K.palm_local('r'); F['prop_tablet'] = F['l', 'palm'] @ K.palm_local('l') @ TRS((-.036, .055, .015), (0, 0, 180)); return F
def _mirror(q): q = dict(q); q['P'] = q['P']*np.float32([-1, 1, 1]); q['N'] = q['N']*np.float32([-1, 1, 1]); q['I'] = np.asarray(q['I'])[:, ::-1]; return q
class Handle:
    def __init__(self, R, M, p, belt, props):
        self.R = R; self.L = _parts(R.lod, belt, props); F = _frames(p, R.lod); M = np.asarray(M, float); self.h = [R.S.place(R._proto(m, l), M @ F[f]) for m, f, l in self.L]
    def set(self, M, pose, M1=None, pose1=None):
        F = _frames(pose, self.R.lod); M = np.asarray(M, float); S = self.R.S
        if M1 is None and pose1 is None:
            for h, (m, f, l) in zip(self.h, self.L): S.move(h, M @ F[f])
        else:
            F1 = F if pose1 is None else _frames(pose1, self.R.lod); M1 = M if M1 is None else np.asarray(M1, float)
            for h, (m, f, l) in zip(self.h, self.L): S.move(h, M @ F[f], M1 @ F1[f])
    def show(self, on=True): [self.R.S.show(h, on) for h in self.h]
class Robot:
    STRIDE = K.STRIDE; HEIGHT = HEIGHT
    def __init__(self, S, style='studio', lod=0):
        self.S = S; self.style = style; self.lod = lod; self.m = palette(S, style); self._p = {}
    def _proto(self, name, left):
        k = (name, bool(left)); c = self.S.__dict__.setdefault('_robot_protos', {}); g = (self.style, self.lod)+k
        if g not in c: ps = _asset(0 if name in ('torch', 'tablet') else 1 if name == 'belt' and self.lod == 2 else self.lod)[name]; c[g] = self.S.proto([{**(_mirror(q) if left else q), 'mat': self.m[q['mat']]} for q in ps], quality=2)
        return c[g]
    def add(self, M, pose=None, belt=False, props=()): return Handle(self, M, pose or POSES['stand'], belt, props)
def bake(style='studio', lod=2, pose=None, belt=False, props=()):
    """one still robot at the origin as mesh dicts (P I N UV C mat=name), merged by material: S.proto([{**q, 'mat': palette(S, style)[q['mat']]} for q in bake(...)]) and S.scatter it"""
    F = _frames(pose or POSES['stand'], lod); D = {}
    for m, f, l in _parts(lod, belt, props):
        A = F[f]
        for q in _asset(0 if m in ('torch', 'tablet') else 1 if m == 'belt' and lod == 2 else lod)[m]: q = _mirror(q) if l else q; D.setdefault(q['mat'], []).append(((q['P'] @ A[:3, :3].T+A[:3, 3]).astype(np.float32), q['I'], (q['N'] @ A[:3, :3].T).astype(np.float32), q['UV'], q['C']))
    out = []
    for m, L in D.items(): k = np.r_[0, np.cumsum([len(x[0]) for x in L])]; out.append(dict(P=np.concatenate([x[0] for x in L]), I=np.concatenate([np.asarray(x[1], np.uint32)+np.uint32(k[i]) for i, x in enumerate(L)]), N=np.concatenate([x[2] for x in L]), UV=np.concatenate([x[3] for x in L]), C=np.concatenate([x[4] for x in L]), mat=m))
    return out
def bake_proto(S, style='studio', lod=2, pose=None, belt=False, props=()):
    """bake() straight to a prototype id for S.place / S.scatter"""
    m = palette(S, style); return S.proto([{**q, 'mat': m[q['mat']]} for q in bake(style, lod, pose, belt, props)], quality=2)
