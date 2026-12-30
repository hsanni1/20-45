"""two delivery drones, their loads, the landing pad at the terrace -> drones.npz. origin of a drone: middle of the body. +y = forward"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys; sys.path.insert(0, ROOT+'/parts/maglev')
from tgeo import *
import lume, os
OUT = os.path.dirname(os.path.abspath(__file__)); A = {}
def pod(b, L_, W, H, z0, lab, n=40, m=36, e=2.5, tail=.55):
    """streamlined body along y, split by height into materials"""
    t = .5-.5*np.cos(np.pi*np.linspace(0, 1, n)); y = L_*(t-.5); k = np.clip(np.sin(np.pi*t**tail), 0, 1)**.55; a = np.linspace(0, 2*np.pi, m+1); c, s = np.cos(a), np.sin(a); X = np.zeros((n, m+1, 3)); X[..., 0] = W/2*k[:, None]*np.sign(c)*abs(c)**(2/e); X[..., 1] = y[:, None]; X[..., 2] = z0+H/2*k[:, None]*np.sign(s)*abs(s)**(2/e)
    la = np.empty((n-1, m), object)
    for i in range(n-1):
        for j in range(m): la[i, j] = lab((t[i]+t[i+1])/2, np.degrees((a[j]+a[j+1])/2))
    sheet(b, X, la, flip=True)
def sgn(P, N, R): r = np.maximum(np.hypot(P[:, 0], P[:, 1]), 1e-6); d = np.c_[P[:, :2]/r[:, None]*(r-R)[:, None], P[:, 2]]; s = np.sign((d*N).sum(1)); s[s == 0] = 1; return N*s[:, None]
def sgn0(P, N): s = np.sign((P*N).sum(1)); s[s == 0] = 1; return N*s[:, None]
UPN = lambda P: np.tile([0, 0, 1.], (len(P), 1))
def ring(b, mat, r0, r1, z, T=None, n=48): P, I, _ = lathe([(r0, z), (r1, z)], n); b.add(mat, (P, I, UPN(P)), T)
def duct(b, c, R, h, mat='white', lip='accent', m=40):
    pr = [(R*1.0, -h), (R*1.035, -h*.9), (R*1.10, -h*.2), (R*1.12, h*.5), (R*1.10, h*.9), (R*1.055, h*1.08), (R*1.01, h*.85), (R*.995, h*.4), (R*.985, -h*.5), (R*1.0, -h)]; P, I, _ = lathe(pr[::-1], m); N = lume.smooth_normals(P, I); T = TRS(c); b.add(mat, (P, I, sgn(P, N, R*1.05)), T)
    P, I, _ = lathe([(R*1.012, h*.87), (R*1.055, h*1.10), (R*1.10, h*.92)], m); N = lume.smooth_normals(P, I); N[N[:, 2] < 0] *= -1; b.add(lip, (P, I, N), T)
    P, I, _ = lathe([(.0001, h*.75), (R*.10, h*.72), (R*.17, h*.45), (R*.18, -h*.5), (R*.10, -h*.9), (.0001, -h)], 16); b.add('graphite', (P, I, sgn0(P, lume.smooth_normals(P, I))), T)
    for q in (0, 120, 240): b.add('graphite', bbox((R*.43, R*.02, h*.16), 0), T @ TRS((0, 0, 0), (0, 0, q+20)) @ TRS((R*.57, 0, -h*.55)))
    ring(b, 'disc', R*.18, R*.55, h*.3, T, m//2+8); ring(b, 'disc2', R*.55, R*.965, h*.32, T, m//2+8)
def tb(b, mat, pts, r, n=10): P, I, _ = tube(np.asarray(pts, float), r, n); b.add(mat, (P, I, lume.smooth_normals(P, I)))
ic = icosphere(3); ball = lambda b, m, T: b.add(m, (ic[0], ic[1], ic[0]), T)
# ------------------------------------------------ the parcel drone, 1.2 m
b = Bag()
def lab(t, a):
    if 200 < a < 340: return 'graphite'
    if a <= 14 or a >= 166: return 'seam' if 6 < a < 14 or 166 < a < 174 else 'white'
    if .165 < t < .185 or .80 < t < .815: return 'seam'
    if .185 < t < .30: return 'accent' if 14 < a < 166 else 'white'
    if t > .815 and 25 < a < 155: return 'visor'
    return 'white'
pod(b, .74, .27, .19, .02, lab, 52, 40)
for x in (-1, 1):
    for y in (-1, 1):
        c = np.array([x*.365, y*.335, .045]); duct(b, c, .185, .042); d = np.array([x*.10, y*.13, .03]); q = c-np.array([x*.15, y*.13, .02]); tb(b, 'white', [d, (d+q)/2+[0, 0, .012], q], [.034, .026, .024], 12)
        if y > 0: b.add('red' if x < 0 else 'green', bbox_n((.010, .018, .008), .005, 1), TRS((x*.570, y*.335, .05)))
        else: b.add('lamp', bbox_n((.018, .008, .007), .005, 1), TRS((x*.365, y*.540, .05)))
    tb(b, 'graphite', [(x*.13, .20, -.03), (x*.225, .21, -.20), (x*.235, .20, -.355), (x*.235, .10, -.375), (x*.235, -.18, -.375), (x*.235, -.21, -.355), (x*.225, -.21, -.20), (x*.13, -.20, -.03)], .0095, 8)
    b.add('graphite', bbox_n((.012, .10, .075), .006, 1), TRS((x*.198, 0, -.14), (0, x*4, 0))); b.add('accent', bbox_n((.006, .03, .012), .004, 1), TRS((x*.212, 0, -.15))); b.add('ink', word('417', .062), TRS((x*.1385, -.03, .035), (90, 0, 90*x)))
b.add('ink', word('417', .085), TRS((0, .02, .1185), (0, 0, 180)))
ball(b, 'graphite', TRS((0, .315, -.045), (0, 0, 0), .042)); ball(b, 'lens', TRS((0, .343, -.052), (0, 0, 0), .024)); b.add('lamp', bbox_n((.045, .006, .006), .004, 1), TRS((0, .352, .012)))
tb(b, 'graphite', [(0, -.18, .10), (0, -.19, .15), (0, -.20, .19)], .005, 6); ball(b, 'white', TRS((0, -.20, .197), (0, 0, 0), (.028, .028, .010))); [b.add('seam', bbox((.030, .004, .002), 0), TRS((0, y, .1125-(y-.02)**2*.35))) for y in (-.115, -.10, -.085, -.07)]
b.add('graphite', bbox_n((.13, .15, .018), .008, 1), TRS((0, 0, -.082))); A['drone'] = b.merged()
b = Bag(); b.add('box', bbox_n((.185, .20, .125), .012, 2)); b.add('tape', bbox((.187, .022, .1265), 0)); b.add('tape', bbox((.022, .202, .1265), 0)); b.add('label', bbox((.055, .045, .0005), 0), TRS((.10, .10, .1257))); b.add('label', bbox((.0005, .055, .035), 0), TRS((.1857, -.10, .03))); b.add('label', bbox((.045, .0005, .035), 0), TRS((.10, -.2007, .02)))
for i in range(6): b.add('ink', bbox((.0004, .0022+.0018*(i % 3), .014), 0), TRS((.1864, -.135+.013*i, .022))); b.add('ink', bbox((.0022+.0018*(i % 3), .0004, .014), 0), TRS((.07+.012*i, -.2013, .012)))
A['parcel'] = b.merged()      # its middle hangs .225 below the drone's origin
# ------------------------------------------------ the lifter, 3 m, six rotors
b = Bag()
def lab2(t, a):
    if 195 < a < 345: return 'graphite'
    if a <= 15 or a >= 165: return 'seam' if 8 < a < 15 or 165 < a < 172 else 'yellow'
    if .33 < t < .345 or .66 < t < .675: return 'seam'
    if t > .80 and 20 < a < 160: return 'visor'
    return 'white' if .345 < t < .66 else 'yellow'
pod(b, 1.75, .74, .40, .02, lab2, 52, 40, 3.)
for i in range(6):
    a = math.radians(30+60*i); u = np.array([math.cos(a), math.sin(a), 0]); duct(b, u*1.02+[0, 0, .16], .43, .055, 'graphite', 'yellow', m=44); tb(b, 'white', [u*.25+[0, 0, .04], u*.42+[0, 0, .10], u*.60+[0, 0, .13]], [.075, .06, .05], 12); tb(b, 'graphite', [u*.20+[0, 0, -.10], u*.42+[0, 0, .0], u*.62+[0, 0, .10]], .018, 6); b.add('red' if u[0] < -.3 else 'green' if u[0] > .3 else 'lamp', bbox_n((.03, .03, .018), .01, 1), TRS(u*1.51+[0, 0, .17]))
    a2 = a+math.radians(30); v = np.array([math.cos(a2), math.sin(a2), 0]); b.add('graphite', bbox((.05, .10, .02), 0), TRS(v*.885+[0, 0, .16], (0, 0, math.degrees(a2))))
for x in (-1, 1): tb(b, 'graphite', [(x*.26, .5, -.08), (x*.52, .5, -.42), (x*.56, .5, -.62), (x*.56, .62, -.66), (x*.56, -.62, -.66), (x*.56, -.5, -.62), (x*.52, -.5, -.42), (x*.26, -.5, -.08)], .022, 8); b.add('lamp', bbox_n((.05, .02, .03), .012, 1), TRS((x*.22, .80, -.02))); b.add('ink', word('08', .17), TRS((x*.375, .0, .03), (90, 0, 90*x)))
b.add('ink', word('08', .30), TRS((0, 0, .222), (0, 0, 180))); b.add('graphite', bbox_n((.20, .30, .09), .03, 1), TRS((0, 0, -.23))); P, I, _ = lathe([(.001, -.26), (.10, -.26), (.10, .26), (.001, .26)], 18); b.add('steel', (P, I), TRS((0, 0, -.30), (0, 90, 0))); [b.add('seam', bbox((.10, .012, .006), 0), TRS((0, y, .213))) for y in (-.42, -.38, -.34)]
b.add('beacon', bbox_n((.03, .03, .03), .02, 2), TRS((0, -.45, .23))); A['lifter'] = b.merged()
def sling(b, hx, hy, zt): [tb(b, 'steel', [(0, 0, -.34), (x*hx*.5, y*hy*.5, (zt-.34)/2), (x*hx, y*hy, zt)], .008, 5) for x in (-1, 1) for y in (-1, 1)]
b = Bag(); sling(b, .8, .55, -2.4)          # facade panels
for i in range(5): b.add('panel', bbox_n((.95, .035, .95), .015, 1), TRS((0, -.36+i*.18, -3.42))); b.add('pglass', bbox((.80, .038, .72), 0), TRS((0, -.36+i*.18, -3.42)))
b.add('yellow', bbox_n((1.0, .56, .05), .02, 1), TRS((0, 0, -2.42))); b.add('yellow', bbox_n((1.0, .56, .05), .02, 1), TRS((0, 0, -4.42))); [b.add('graphite', bbox((.03, .03, 1.0), 0), TRS((x*.98, y*.52, -3.42))) for x in (-1, 1) for y in (-1, 1)]; A['panels'] = b.merged()
b = Bag(); sling(b, .5, .5, -1.35); b.add('crate', bbox_n((.62, .62, .48), .03, 2), TRS((0, 0, -1.85))); [b.add('graphite', bbox((.64, .64, .025), 0), TRS((0, 0, -1.85+z))) for z in (-.38, .38)]; [b.add('graphite', bbox_n((.05, .05, .50), .01, 1), TRS((x*.60, y*.60, -1.85))) for x in (-1, 1) for y in (-1, 1)]; [b.add('ink', word('kg', .10), TRS((0, y*.623, -1.75), (90, 0, 0 if y < 0 else 180))) for y in (-1, 1)]; A['crate'] = b.merged()
# ------------------------------------------------ the pad at the edge of the terrace. origin: middle of its top
b = Bag(); R = .78
ring(b, 'rubber', .0001, R-.10, 0, None, 64); ring(b, 'padlight', R-.10, R-.075, .001, None, 64)
P, I, _ = lathe([(R-.075, .001), (R-.07, .012), (R-.02, .016), (R, .006), (R+.004, -.03), (R-.02, -.07), (R-.2, -.10), (.15, -.13), (.0001, -.13)], 64); b.add('white', (P, I, sgn0(P, lume.smooth_normals(P, I))))
ring(b, 'mark', .33, .355, .0015); b.add('mark', word('pad', .24), TRS((0, 0, .0018)))
for a in range(0, 360, 30): b.add('mark', bbox((.045, .012, .0008), 0), TRS((0, 0, .001), (0, 0, a)) @ TRS((.60, 0, 0))); b.add('steel', bbox_n((.010, .010, .004), .003, 1), TRS((0, 0, .015), (0, 0, a+15)) @ TRS((R-.045, 0, 0)))
for x in (-1, 1): b.add('white', loft([ell(.035, h, 14, 4)[:, [0, 2, 1]]+[x*u, y, z] for h, u, y, z in ((.05, .42, -2.05, -.02), (.075, .40, -1.2, -.09), (.05, .36, -.35, -.10))][::-1])); b.add('steel', bbox_n((.09, .02, .10), .01, 1), TRS((x*.42, -2.0, -.05)))
b.add('graphite', bbox_n((.10, .55, .012), .008, 1), TRS((0, -1.3, -.05))); b.add('padlight', bbox((.05, .5, .003), 0), TRS((0, -1.3, -.036)))
A['pad'] = b.merged(); lume.save_asset(OUT+'/drones.npz', A); print({n: sum(len(q['I']) for q in v) for n, v in A.items()})
