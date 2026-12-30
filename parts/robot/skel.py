"""Skeleton of the robot: joints, poses, forward kinematics, walking, arm reach. Pure numpy. See robot.py for the public API.
Frames at rest: standing, arms hanging, palms facing the thighs. x right, y forward, z up. RIGHT side is +x. The left side is the mirror image (S A S with S = diag(-1,1,1))."""
import math, numpy as np
HIP = .900; WAIST = 1.020                     # heights of the hip axis and the waist pivot, metres
NECK = (0., -.012, .462); HEAD = (0., .004, .058)          # neck pivot in the chest frame, head pivot in the neck frame
SHOULDER = (.178, -.006, .372); UPPER, FORE, WRIST = .295, .255, 0.          # arm lengths
HIPX = .090; THIGH, SHIN, ANKLE = .415, .400, .085; TOE = (0., .112, -.066)          # leg lengths, toe hinge in the foot frame
FING = {'index': ((0., .0318, -.098), (.045, .028, .024), .0094), 'middle': ((0., .0106, -.102), (.050, .031, .025), .0097), 'ring': ((0., -.0106, -.099), (.046, .029, .024), .0094), 'little': ((0., -.0312, -.091), (.036, .023, .022), .0085)}
THUMB = ((-.006, .029, -.026), (.043, .036, .028), .0112)
FN = ('index', 'middle', 'ring', 'little')
GRIP = np.array([-.056, 0., -.076])           # centre of the grip in the hand frame (right hand)
STRIDE = 1.30                                 # metres per walk cycle (two steps)
S4 = np.diag([-1., 1., 1., 1.])
def Rx(a): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[1., 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.]])
def Ry(a): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[c, 0, s, 0], [0, 1., 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.]])
def Rz(a): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1., 0], [0, 0, 0, 1.]])
def T(x, y=None, z=None):
    if y is None: x, y, z = x
    M = np.eye(4); M[:3, 3] = (x, y, z); return M
# ------------------------------------------------------------------ pose
SIDE = dict(shoulder=0., out=5., twist=0., elbow=10., fore=0., wrist=0., wrist_side=0., spread=2., index=(8., 14., 8.), middle=(10., 16., 9.), ring=(12., 18., 10.), little=(14., 20., 11.), thumb=(28., 8., 14., 12.),
            hip=0., hip_out=1.5, hip_twist=4., knee=0., ankle=0., ankle_out=0., toe=0.)
BODY = dict(x=0., y=0., z=0., yaw=0., lean=0., roll=0., bend=0., side=0., turn=0., nod=0., look=0., tilt=0.)
def pose(**k):
    """a full pose. keys: body joints as they are; 'r_elbow' for one side, 'elbow' for both. angles in degrees, x y z in metres"""
    p = {**BODY}; [p.update({s+n: v for n, v in SIDE.items()}) for s in ('r_', 'l_')]
    for n, v in k.items():
        if n in p: p[n] = v
        elif n in SIDE: p['r_'+n] = v; p['l_'+n] = v
        elif n == 'fingers' or n[2:] == 'fingers':
            for s in ('r_', 'l_') if n == 'fingers' else (n[:2],):
                for i, f in enumerate(FN): p[s+f] = v if np.ndim(v) else (v, v*1.1, v*.7)
        else: raise KeyError(n)
    return p
def _c(v): return (v, v*1.1, v*.7) if np.ndim(v) == 0 else tuple(v)
def arm_fk(p, s, out=None):
    """right-handed arm chain in the chest frame, for side prefix s"""
    A = T(SHOULDER) @ Rx(p[s+'shoulder']) @ Ry(-p[s+'out']); U = A @ Rz(p[s+'twist']); E = U @ T(0, 0, -UPPER); F = E @ Rx(p[s+'elbow']); G = F @ Rz(p[s+'fore']); W = G @ T(0, 0, -FORE); H = W @ Ry(p[s+'wrist']) @ Rx(p[s+'wrist_side'])
    if out is not None: out.update(cap=A, uarm=U, elbow=E @ Rx(p[s+'elbow']/2), forea=F, foreb=G, wrist=W @ Ry(p[s+'wrist']/2) @ Rx(p[s+'wrist_side']/2), palm=H)
    return H
def hand_fk(p, s, H, out):
    for i, f in enumerate(FN):
        b, L, r = FING[f]; a = _c(p[s+f]); M = H @ T(b) @ Rx((1.5-i)*p[s+'spread']) @ Ry(a[0]); out[f+'0'] = M; M = M @ T(0, 0, -L[0]) @ Ry(a[1]); out[f+'1'] = M; M = M @ T(0, 0, -L[1]) @ Ry(a[2]); out[f+'2'] = M
    b, L, r = THUMB; o, c, m, i = p[s+'thumb']          # o = 0 beside the palm .. 90 opposite the fingers, c = folds in at the root, then the two outer joints
    M = H @ T(b) @ Ry(o) @ Rx(40-.32*min(max(o, 0), 100)) @ Rz(90+min(o, 100)*.9) @ Ry(c); out['thumb0'] = M; M = M @ T(0, 0, -L[0]) @ Ry(m); out['thumb1'] = M; M = M @ T(0, 0, -L[1]) @ Ry(i); out['thumb2'] = M
def leg_fk(p, s, out):
    A = T(HIPX, 0, 0) @ Rx(p[s+'hip']) @ Ry(-p[s+'hip_out']) @ Rz(-p[s+'hip_twist']); K = A @ T(0, 0, -THIGH); C = K @ Rx(-p[s+'knee']); N = C @ T(0, 0, -SHIN); F = N @ Rx(p[s+'ankle']) @ Ry(p[s+'ankle_out'])
    out.update(hip=T(HIPX, 0, 0) @ Rx(p[s+'hip']/2) @ Ry(-p[s+'hip_out']/2), thigh=A, knee=K @ Rx(-p[s+'knee']/2), shin=C, ankle=N @ Rx(p[s+'ankle']/2), foot=F, toe=F @ T(TOE) @ Rx(p[s+'toe']) @ T(-np.array(TOE))); return F
NW, NN = 6, 5            # rings of the waist and neck sleeves
def fk(p, hands=True):
    """pose -> {part name: 4x4 in the robot's frame}. sides are ('r', name), ('l', name)"""
    o = {}; P = T(p['x'], p['y'], HIP+p['z']) @ Rz(p['yaw']) @ Rx(-p['lean']) @ Ry(p['roll']); o['pelvis'] = P; b = lambda k: Rz(p['turn']*k) @ Rx(-p['bend']*k) @ Ry(p['side']*k)
    for i in range(NW): k = (i+.5)/NW; o['waist%d' % i] = P @ T(0, 0, WAIST-HIP) @ b(k) @ T(0, 0, -.054+.022*i)
    o['waist'] = P @ T(0, 0, WAIST-HIP) @ b(.5); C = P @ T(0, 0, WAIST-HIP) @ b(1); o['chest'] = C; n = lambda k: Rz(p['look']*k) @ Rx(-p['nod']*k) @ Ry(p['tilt']*k)
    for i in range(NN): k = .6*(i+.5)/NN; o['neck%d' % i] = C @ T(NECK) @ n(k) @ T(np.array(HEAD)*(i/(NN-1))+[0, 0, -.012])
    o['neck'] = C @ T(NECK) @ n(.3); o['head'] = C @ T(NECK) @ n(.6) @ T(HEAD) @ n(.4)
    for s in ('r', 'l'):
        q = {}; H = arm_fk(p, s+'_', q)
        if hands: hand_fk(p, s+'_', H, q)
        g = {}; leg_fk(p, s+'_', g); m = (lambda M: S4 @ M @ S4) if s == 'l' else (lambda M: M); PC, PP = (S4 @ C @ S4, S4 @ P @ S4) if s == 'l' else (C, P)
        for k, M in q.items(): o[s, k] = m(PC @ M)
        for k, M in g.items(): o[s, k] = m(PP @ M)
    return o
# ------------------------------------------------------------------ palm frame and reach
_PR = np.array([[1., 0, 0, GRIP[0]], [0, 0, 1., GRIP[1]], [0, -1., 0, GRIP[2]], [0, 0, 0, 1]])   # columns: x = away from the grip through the back of the hand, y = along the fingers, z = towards the thumb
_PL = S4 @ _PR @ S4; _PL = _PL @ np.diag([-1., 1, 1, 1]) @ np.diag([-1., 1, 1, 1])
def palm_local(side): return _PR if side[0] == 'r' else S4 @ _PR @ S4
def _side(s): return 'r' if s[0] == 'r' else 'l'
def hand(M, p, side='r'):
    """4x4 of the palm frame. origin = centre of the grip (axis of an 8 cm cup held in the hand); z = towards the thumb edge = axis of a held cylinder (up, for an upright cup); y = where the straight fingers point; x = world completes it (right hand: out through the back of the hand, left hand: into the grip away from the palm)"""
    s = _side(side); return np.asarray(M, float) @ fk(p, False)[s, 'palm'] @ palm_local(s)
_J = ('shoulder', 'out', 'twist', 'elbow', 'fore', 'wrist', 'wrist_side'); _LO = np.array([-70., -8, -80, 2, -95, -55, -42]); _HI = np.array([185., 130, 95, 142, 95, 60, 42]); _W = np.array([.25, .5, .35, .15, .35, 1., 1.6])*.0009
def _log(D):
    v = np.array([D[2, 1]-D[1, 2], D[0, 2]-D[2, 0], D[1, 0]-D[0, 1]])*.5; n = np.linalg.norm(v); a = math.atan2(n, (np.trace(D)-1)/2)
    if n < 1e-3: return v if a < 1 else np.array([a, 0, 0])
    return v*(a/n)
def reach(M, p, side, target, body=0., free=False, rot=1., it=45):
    """arm IK: returns a copy of the pose in which the palm frame (see hand()) of that side meets target (4x4, same space as M). It starts from the pose's own arm and stays as near to it as it can.
    body 0..1: how much waist and hips may help (bend, side, turn, lean; the feet stay where they are). free=True: the hand may come from any side round the target's z axis (a cup without a handle, a pole). rot = weight of the orientation, 0 = position only.
    It stops at the joint limits: compare hand() of the result with the target when the target is far away"""
    s = _side(side); k = s+'_'; q = dict(p); R = np.linalg.inv(np.asarray(M, float)) @ np.asarray(target, float); bj = ('bend', 'side', 'turn', 'lean') if body > 0 else (); X = np.array([p[k+j] for j in _J]+[p[j] for j in bj], float); x0 = X.copy(); nb = len(bj)
    lo = np.r_[_LO, [-15, -12, -35, -8][:nb]]; hi = np.r_[_HI, [36, 12, 35, 34][:nb]]; w = np.r_[_W, np.full(nb, .0007/max(body, .05))]*np.r_[np.ones(7), [1, 1.5, .8, 1.][:nb]]; L = palm_local(s); lean0 = p['lean']
    def f(X):
        for j, v in zip(_J, X): q[k+j] = v
        for j, v in zip(bj, X[7:]): q[j] = v
        q['y'] = p['y']-.0022*(q['lean']-lean0); P = T(q['x'], q['y'], HIP+q['z']) @ Rz(q['yaw']) @ Rx(-q['lean']) @ Ry(q['roll']) @ T(0, 0, WAIST-HIP); C = P @ Rz(q['turn']) @ Rx(-q['bend']) @ Ry(q['side']); H = C @ arm_fk(q, k) if s == 'r' else C @ S4 @ arm_fk(q, k) @ S4; H = H @ L; e = _log(R[:3, :3].T @ H[:3, :3]); e[2] *= (0. if free else 1.); return np.r_[H[:3, 3]-R[:3, 3], e*.12*rot]
    e = f(X)
    for n in range(it):
        J = np.empty((6, len(X)))
        for i in range(len(X)): Y = X.copy(); Y[i] += .2; J[:, i] = (f(Y)-e)/.2
        act = ~(((X <= lo+1e-6) & (J.T @ e > 0)) | ((X >= hi-1e-6) & (J.T @ e < 0))); J = J*act; g = .02*.5**max(n-15, 0); A = J.T @ J+np.diag(w**2*g+1e-9); d = np.linalg.solve(A, -J.T @ e-w**2*g*(X-x0)); d = np.clip(d*act, -18, 18); X = np.clip(X+d, lo, hi); e = f(X)
        if n > 20 and np.linalg.norm(e) < 1e-4: break
    f(X); o = {**q, **{k+j: float(q[k+j]) for j in _J}}
    if nb: F = fk(p, False); [_leg(o, a, F[a, 'foot']) for a in ('r', 'l')]
    return o
def grip_cylinder(radius=.0375, squeeze=0.):
    """finger angles that close the hand round a cylinder of this radius lying on the grip axis through the palm frame's z. returns a dict for pose(): fingers and thumb, without a side"""
    out = {}; c = np.array([GRIP[0], GRIP[2]])
    for f in FN:
        b, L, r = FING[f]; th = 0.; q = np.array([b[0], b[2]]); a = []
        for i, l in enumerate(L):
            best = None; tr = r*(1.-.06*i)+.0012-squeeze; g = np.arange(0, 105 if i else 95, .5)+th; e = q+l*np.stack([-np.sin(np.radians(g)), -np.cos(np.radians(g))], 1); u = (e-q)/l; t = np.clip(((c-q)*u).sum(1), 0, l*.98); d = np.linalg.norm(q+u*t[:, None]-c, axis=1)-radius-tr; ok = np.where(d < 0)[0]; k = max(ok[0]-1, 0) if len(ok) else len(g)-1; k = k if len(ok) else int(np.argmin(np.abs(d))); a.append(float(g[k]-th)); th = g[k]; q = e[k]
        out[f] = tuple(a)
    from scipy.optimize import minimize
    def cost(x):
        o = {}; p = {'t_'+f: (0, 0, 0) for f in FN}; p['t_spread'] = 0; p['t_thumb'] = x; hand_fk(p, 't_', np.eye(4), o); b, L, r = THUMB; M2 = o['thumb2']; tip = (M2 @ [0, 0, -L[2]*.62, 1])[:3]; A = np.array([o['thumb0'][:3, 3], o['thumb1'][:3, 3], M2[:3, 3], tip]); D = lambda P: np.hypot(P[..., 0]-c[0], P[..., 2]-c[1])-radius; tt = np.linspace(0, 1, 9)[:, None]; S = np.vstack([A[i]*(1-tt)+A[i+1]*tt for i in range(1, 3)]); pen = np.minimum(D(S)-r*.97, 0); n = -M2[:3, 0]; v = c-np.array([tip[0], tip[2]]); v /= np.linalg.norm(v)
        return (D(tip)-r*.93+squeeze)**2*4e4+(pen**2).sum()*4e4+.02*(tip[1]-.030)**2*1e4+.25*(1-(n[0]*v[0]+n[2]*v[1]))+10*max(0, -x[0])+10*max(0, x[0]-118)+sum(max(0, -10-q)+max(0, q-65) for q in x[1:])+2e-5*np.sum((np.array(x)-[80, 5, 22, 25])**2)*.3
    best = min((minimize(cost, x0, method='Nelder-Mead', options=dict(maxiter=700, xatol=.05, fatol=1e-6)) for x0 in ([60, 5, 20, 25], [80, 0, 20, 25], [100, 10, 30, 30], [90, -5, 10, 10])), key=lambda r: r.fun); out['thumb'] = tuple(float(np.clip(v, -30, 125)) for v in best.x); return out
# ------------------------------------------------------------------ legs
def _leg(p, s, F):
    """set the leg joints of side s so that the foot frame is F (4x4 in the robot frame)"""
    P = T(p['x'], p['y'], HIP+p['z']) @ Rz(p['yaw']) @ Rx(-p['lean']) @ Ry(p['roll']); m = S4 if s == 'l' else np.eye(4); F = m @ np.linalg.inv(P) @ F @ m; k = s+'_'; v = F[:3, 3]-[HIPX, 0, 0]; d = np.linalg.norm(v); d = min(d, (THIGH+SHIN)*.9995); kn = 180-math.degrees(math.acos((THIGH**2+SHIN**2-d*d)/(2*THIGH*SHIN))); a = math.degrees(math.asin(np.clip(SHIN*math.sin(math.radians(kn))/d, -1, 1)))
    out = math.degrees(math.atan2(v[0], math.hypot(v[1], v[2]))); hp = math.degrees(math.atan2(v[1], -v[2])); yaw = p[k+'hip_twist']; p[k+'knee'] = kn
    # hip: point the hip->ankle line along v with the knee bending forwards
    x = np.array([p[k+j] for j in ('hip', 'hip_out')]); x = np.array([hp+a, out])
    for _ in range(12):
        def g(x): return (Rx(x[0]) @ Ry(-x[1]) @ Rz(-yaw) @ T(0, 0, -THIGH) @ Rx(-kn) @ np.array([0, 0, -SHIN, 1.]))[:3]
        e = g(x); J = np.stack([(g(x+[.1, 0])-e)/.1, (g(x+[0, .1])-e)/.1], 1); dx = np.linalg.lstsq(J, v*min(1, d/np.linalg.norm(v))-e, rcond=None)[0]; x = x+dx
        if np.abs(dx).max() < .005: break
    p[k+'hip'], p[k+'hip_out'] = map(float, x); C = Rx(x[0]) @ Ry(-x[1]) @ Rz(-yaw) @ Rx(-kn); D = C[:3, :3].T @ F[:3, :3]; p[k+'ankle'] = math.degrees(math.atan2(D[2, 1], D[1, 1])); p[k+'ankle_out'] = math.degrees(math.atan2(D[0, 2], D[0, 0])); return p
def plant(p, r=None, l=None):
    """keep the feet on the ground while the body leans, sinks or shifts (x y z yaw lean roll of the pose). r, l: (x, y, yaw degrees outward, heel lift degrees, height) of each foot. default: where they stand in 'stand'"""
    p = dict(p)
    for s, f in (('r', r), ('l', l)):
        f = tuple(f or (.100, 0., 7.))+(0.,)*5; f = f[:3]+tuple(f[3:5]); sg = 1 if s == 'r' else -1; x, y, yw, lift, h = f; B = T(x*(1 if f is None else 1)*(sg if abs(x) > 0 and (s == 'r') == (x > 0) else 1), y, h)
        B[0, 3] = x if (r if s == 'r' else l) is not None else .100*sg; G = B @ Rz(-yw*sg)
        F = G @ T(0, 0, ANKLE)
        if lift: F = G @ T(TOE[0], TOE[1], ANKLE+TOE[2]) @ Rx(-lift) @ T(-TOE[0], -TOE[1], -TOE[2])
        p[s+'_toe'] = lift; _leg(p, s, F)
    return p
def blend(a, b, k):
    """pose between a and b, k 0..1 (works for every key; fingers too)"""
    return {n: (tuple(x+(y-x)*k for x, y in zip(_c(v), _c(b[n]))) if np.ndim(v) or np.ndim(b[n]) else v+(b[n]-v)*k) if n[2:] != 'thumb' else tuple(x+(y-x)*k for x, y in zip(v, b[n])) for n, v in a.items()}
def _ease(x): x = min(max(x, 0.), 1.); return x*x*x*(x*(x*6-15)+10)
def walk(phase, stride=1., arms=1., base=None):
    """walking on the spot: phase 0..1 is one full cycle (two steps), right heel strikes at 0. Move the robot forward by STRIDE*stride metres per cycle and the feet stay put on the floor. arms 0 keeps the arms of the base pose (carrying). base: a pose to start from"""
    p = dict(base or POSES['relaxed']); ph = phase % 1.; W = STRIDE*stride; c, s = math.cos(2*math.pi*ph), math.sin(2*math.pi*ph); st = .60
    p['z'] = -.030-.012*stride-.016*stride*math.cos(4*math.pi*ph); p['y'] = .010; p['x'] = .016*math.sin(2*math.pi*ph)*1.; p['yaw'] = 5.*stride*c; p['roll'] = -1.6*s; p['lean'] = 1.5+1.5*stride; p['turn'] = -10.*stride*c*(.3+.7*arms); p['side'] = 1.6*s; p['nod'] = p['nod']; p['look'] = p['look']+5*stride*c*.8
    Q = {}
    for sd, o in (('r', 0.), ('l', .5)):
        u = (ph+o) % 1.; sg = 1 if sd == 'r' else -1; x = .082*sg; y0 = W*st/2-.005
        if u < st: # on the ground: fixed in the world
            y = y0-W*u; a = 17*stride*(1-_ease(u/.10)); lift = 46*stride*_ease((u-.36)/(st-.36))**1.15 if u > .36 else 0.
        else:
            k = (u-st)/(1-st); y1 = y0-W*st; y = y1+(y0-y1)*(k+(-W*(1-st)/(W*st) if 0 else 0)); a = lift = None; e = k*k*(3-2*k); v = -W*(1-st); y = y1*(2*k**3-3*k*k+1)+v*(k**3-2*k*k+k)+y0*(3*k*k-2*k**3)+v*(k**3-k*k)
        yaw = -5*sg; G = T(x, y, 0) @ Rz(yaw)
        heel = np.array([0, -.060, -ANKLE]); F_heel = lambda a: G @ T(0, 0, ANKLE) @ T(heel) @ Rx(a) @ T(-heel); F_toe = lambda l: G @ T(TOE[0], TOE[1], ANKLE+TOE[2]) @ Rx(-l) @ T(-TOE[0], -TOE[1], -TOE[2])
        if u < st: F = F_toe(lift) if lift > 0 else F_heel(a); toe = lift
        else:
            l1 = 46*stride; a0 = 17*stride; k2 = _ease(k); M0 = F_toe(l1); M1 = F_heel(a0); ang = -l1*(1-k)**1.3*(1+.7*k)+a0*k2; pos = M0[:3, 3]*(1-k2)+M1[:3, 3]*k2; pos[1] = y+(M0[1, 3]-y)*(1-k2)*1.+(M1[1, 3]-y)*k2; pos[2] += .055*stride*math.sin(math.pi*k)**1.5*(1-.3*k); F = G.copy(); F[:3, :3] = G[:3, :3] @ Rx(ang)[:3, :3]; F[:3, 3] = pos; toe = l1*(1-_ease(k/.4))
        p[sd+'_toe'] = toe; p[sd+'_hip_twist'] = 3.; _leg(p, sd, F)
    if arms > 0:
        for sd, g in (('r', -c), ('l', c)): p[sd+'_shoulder'] = 3+24*stride*g*arms; p[sd+'_elbow'] = 20+14*stride*max(g, -.6)*arms; p[sd+'_out'] = 6.
    return p
POSES = {}
def _poses():
    P = POSES; g8 = grip_cylinder(.0385); tool = grip_cylinder(.017); sd = lambda s, d: {s+k: v for k, v in d.items()}
    P['stand'] = plant(pose()); P['relaxed'] = plant(pose(z=-.012, x=.018, roll=-1.5, side=2., bend=2, nod=4, look=6, shoulder=2, elbow=16, r_out=7, l_out=6, r_fore=12, l_fore=16), (.105, .02, 10), (-.095, -.02, 9))
    P['point'] = plant(pose(z=-.012, bend=2, turn=8, nod=2, look=-14, r_shoulder=78, r_out=12, r_twist=-5, r_elbow=14, r_fore=35, r_index=(2, 4, 3), r_middle=(62, 78, 45), r_ring=(70, 82, 48), r_little=(74, 82, 48), r_thumb=(62, 12, 30, 35), l_elbow=22, l_out=7), (.105, .03, 10), (-.10, -.05, 12))
    c = plant(pose(z=-.03, lean=-3, bend=2, nod=6, shoulder=32, out=9, twist=-2, elbow=62, fore=-82, wrist=-6, index=(16, 20, 10), middle=(16, 20, 10), ring=(16, 20, 10), little=(18, 22, 12), thumb=(4, 0, 8, 6), spread=3), (.115, .06, 9), (-.115, -.05, 9)); P['carry'] = c      # palms up, a panel lies on both hands and forearms
    w = pose(z=-.445, y=-.03, lean=10, bend=26, turn=8, nod=22, look=-4, r_shoulder=52, r_out=14, r_twist=12, r_elbow=58, r_fore=22, r_wrist=4, l_shoulder=60, l_out=10, l_twist=20, l_elbow=62, l_fore=55, l_wrist=-20, l_fingers=22, **sd('r_', tool)); w = plant(w, (.13, -.30, 6), (-.13, .33, 8)); w = _kneel(w, 'r'); P['weld'] = reach(np.eye(4), w, 'r', T(.13, .56, .37) @ Rx(-52))      # right knee on the floor, tool in the right hand
    P['tablet'] = plant(pose(z=-.014, bend=6, nod=24, look=8, l_shoulder=24, l_out=8, l_twist=32, l_elbow=84, l_fore=-62, l_wrist=0, l_fingers=(18, 20, 12), l_thumb=(5, 4, 8, 6), r_shoulder=30, r_out=6, r_twist=34, r_elbow=86, r_fore=62, r_wrist=6, r_index=(18, 14, 8), r_middle=(48, 60, 35), r_ring=(55, 66, 38), r_little=(58, 68, 40), r_thumb=(40, 20, 25, 25)), (.10, .02, 10), (-.10, -.03, 10))
    P['wave'] = plant(pose(z=-.012, bend=-1, side=-3, nod=-3, look=-8, r_shoulder=60, r_out=62, r_twist=-78, r_elbow=108, r_fore=20, r_wrist=-4, r_fingers=(4, 7, 4), r_spread=5, r_thumb=(0, -4, 6, 5), l_elbow=18), (.105, .02, 10), (-.10, -.02, 10))
    P['hand_out'] = plant(pose(z=-.014, bend=6, nod=8, r_shoulder=44, r_out=6, r_twist=4, r_elbow=42, r_fore=-20, r_wrist=4, r_fingers=(8, 12, 8), r_thumb=(8, 0, 10, 10), r_spread=3, l_elbow=18), (.105, .05, 9), (-.10, -.04, 10))
    P['serve'] = plant(pose(z=-.02, lean=6, bend=22, turn=10, nod=10, look=-4, r_shoulder=52, r_out=8, r_twist=8, r_elbow=26, r_wrist=0, l_shoulder=-6, l_elbow=26, l_out=9, **sd('r_', g8)), (.105, .08, 9), (-.10, -.06, 11)); P['serve'] = reach(np.eye(4), P['serve'], 'r', T(.09, .56, .92) @ Rz(16))
    P['sit'] = _sit(pose(z=-.40, lean=-4, bend=6, nod=6, shoulder=30, out=7, twist=10, elbow=52, fore=62, wrist=-4, fingers=(14, 18, 10)))
def _kneel(p, s):
    k = s+'_'; p = dict(p); P = T(p['x'], p['y'], HIP+p['z']) @ Rz(p['yaw']) @ Rx(-p['lean']) @ Ry(p['roll']); hz = P[2, 3]; m = S4 if s == 'l' else np.eye(4); hz = (P @ m @ np.array([HIPX, 0, 0, 1.]))[2]; c = np.clip((hz-.062)/THIGH, -1, 1); th = math.degrees(math.acos(c)); p[k+'hip_out'] = 8.; p[k+'hip_twist'] = 0.; p[k+'hip'] = p['lean']-th*.0-math.degrees(math.acos(min(c/math.cos(math.radians(8)), 1))); a = p[k+'hip']-p['lean']; p[k+'knee'] = 90+a-3; p[k+'ankle'] = 8.; p[k+'toe'] = 0.; 
    p[k+'ankle'] = -20.; p[k+'toe'] = 50.; return p
def _sit(p): p = plant(p, (.13, .44, 8), (-.13, .44, 8)); return p      # seat 0.44 m high under the hips: pelvis at z .50
_poses()
