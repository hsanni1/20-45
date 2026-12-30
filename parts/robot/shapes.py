"""Every part of the robot as distance fields. shape(name) -> list of (material, field, lo, hi, grid, triangles[, dirt])
Frames: see skel.fk. right hand side parts; the left ones are mirrored when placed."""
import numpy as np, math
from sdf import *
import skel as K
A = lambda *a: np.asarray(a, np.float32)
W = .0010                      # half width of a seam
def seam(d, s, w=W, k=.0016): return smax(d, w-np.abs(s), k)
def slab(d, t=.0032, k=.0014): return smax(d, -(d+t), k)
def col(p): return p[:, 0], p[:, 1], p[:, 2]
# ------------------------------------------------------------------ torso
CH = loft([.040, .055, .10, .18, .27, .35, .41, .445, .470], [.092, .098, .108, .127, .143, .143, .118, .084, .062], [.070, .076, .086, .100, .108, .102, .084, .066, .054], [.074, .080, .088, .100, .106, .102, .088, .070, .058], [2.4, 2.4, 2.5, 2.7, 2.8, 2.7, 2.4, 2.2, 2.1], cy=-.004)
SH = A(*K.SHOULDER)
def st(a, b, v): t = np.clip((v-a)/(b-a), 0, 1); return t*t*(3-2*t)
def ch_step(p): # the chest plate and the hatch stand a little proud
    x, y, z = col(p); a = z-(.196+1.05*x*x); return .0034*st(-.0012, .0012, a)*(y > 0)*st(.03, .05, y+.02)+.0020*st(.0008, -.0008, rect2(x, z-.285, .066, .092, .020))*(y < 0)
def ch_shell(p):
    x, y, z = col(p); d = slab(CH(p)-ch_step(p), .0036); q = p.copy(); q[:, 0] = np.abs(x)
    d = smax(d, .058-z-.55*np.maximum(np.abs(x)-.03, 0)*0+.0*x, .003); d = smax(d, z-(.452-.10*np.maximum(y, 0)*0), .003); d = smax(d, .070-ln((q-SH)*A(.9, 1, 1)), .0045)
    d = smax(d, .0048-np.abs(y+.004-.10*(z-.30)), .003)                    # graphite strip down each side
    fr = y > 0; bk = ~fr
    s = np.where(fr, z-(.196+1.05*x*x+.0), 1.); d = seam(d, s); s = np.where(fr & (z < .196+1.05*x*x), np.abs(x)-.040-.10*(z-.06), 1.); d = seam(d, s)
    s = np.where(fr, z-(.405-1.9*np.maximum(np.abs(x)-.0, 0)**2*1.2), 1.); d = seam(d, s)       # collar piece
    h = rect2(x, z-.285, .066, .092, .020); d = np.where(bk, seam(d, h), d)                    # hatch on the back
    g = rect2(x, z-.352, .024, .0058, .0056); d = np.where(bk, smax(d, -g, .002), d)          # its handle
    for i in range(5):                                             # vents: slanted slots under the hatch, left and right
        xx = np.abs(x)-.052; zz = z-(.088+i*.0165)-.32*xx; d = np.where(bk, smax(d, -rect2(xx, zz, .0225, .0026, .0025), .0016), d)
    c = rect2(x, z-.124, .0135, .052, .013); d = np.where(bk, smax(d, -c, .003), d)             # spine channel
    s = np.where(bk & (np.abs(x) > .066), z-(.245+.55*(np.abs(x)-.066)), 1.); d = seam(d, s)
    u = np.where(fr, np.hypot(x+.056, z-.322)-.0072, 1.); d = smax(d, -u, .0012); return d
def ch_core(p):
    x, y, z = col(p); q = p.copy(); q[:, 0] = np.abs(x); d = CH(p)+.0062; d = smax(d, .062-z, .004); d = smax(d, z-.449, .004); d = smax(d, .062-ln(q-SH), .003)
    c = np.where(y < 0, rect2(x, z-.124, .016, .054, .013), 1.); d = smax(d, -smax(c, -(CH(p)+.016), .001), .002)
    b = rect2(x, z-.352, .026, .008, .006); d = smax(d, -smax(np.where(y < 0, b, 1.), -(CH(p)+.013), .001), .002)
    for i in range(6): d = smin(d, box(p, (0, -.0915-.0035*math.sin(i*.6)*0-.0085*min(i, 3)*.45, .082+i*.0168), (.0105, .0065, .0066), .0022), .001)       # vertebrae in the channel
    return d
def ch_collar(p): q = p.copy(); q[:, 0] = np.abs(p[:, 0]); r = q-SH; a = np.abs(np.hypot(r[:, 1], r[:, 2])-.047)-.006; b = np.abs(r[:, 0]+.030)-.008; return smax(a, b, .003)
def neckring(p): x, y, z = col(p); a = np.hypot(x, (y+.010))-.0; r = np.abs(a-.0545)-.0045; return smax(r, np.abs(z-.452)-.006, .004)
# ------------------------------------------------------------------ head. origin = head pivot, 0 at the jaw hinge height
_h1 = ell((0, -.002, .112), (.0745, .0955, .0965), 2.25); _h2 = ell((0, .030, .056), (.0530, .0590, .0560), 2.2)
HD = lambda p: smin(_h1(p), _h2(p), .045)
def vis_mask(p): x, y, z = col(p); u = np.arctan2(x, y+.030)*.098; w = .0800-.20*np.maximum(.105-z, 0); return np.where(y > -.02, rect2(u*.080/np.maximum(w, .02), z-.106, .080, .0560, .040), .05)
def hd_shell(p):
    x, y, z = col(p); d = slab(HD(p), .0034); d = smax(d, -(vis_mask(p)-.0016), .0022); d = smax(d, .004-z-.25*(y+.02), .003); d = smax(d, np.where(np.abs(x) > .04, .0235-np.hypot(y+.012, z-.100), -1.), .002); d = smax(d, np.where((z > .10) | (y < -.03), np.where((y < 0) | (z > .15), .0215+.06*np.maximum(z-.15, 0)-np.abs(x), -1.), -1.), .003); s = np.where((y < -.02) & (np.abs(x) > .0155), z-(.064-.12*(y+.09)), 1.); d = seam(d, s)
    return d
def hd_visor(p): d = HD(p)+.0014; return smax(slab(d, .006, .0015), vis_mask(p)-.0004, .0024)
def hd_core(p):
    x, y, z = col(p); d = HD(p)+.0050; d = d+.0016*(np.abs(np.abs(x)-.0125) < .0009)*(y < .05); d = smax(d, .008-z, .004)
    for i in range(4): d = np.where(y < 0, smax(d, -rect2(x, z-(.036+i*.0075), .0110-.0006*i, .0016, .0015), .0010), d)
    d = d; d = smin(d, smax(np.hypot(y+.012, z-.100)-.0225, np.abs(x)-.0715, .0025), .001); return smin(d, cap(p, (0, .001, -.006), (0, .001, .05), .0415), .004)
# ------------------------------------------------------------------ pelvis. origin = middle of the hip axis
PV = loft([-.112, -.095, -.06, -.02, .02, .055, .085], [.030, .044, .072, .104, .121, .118, .106], [.040, .052, .072, .088, .092, .086, .078], [.044, .058, .082, .098, .100, .092, .082], [2.2, 2.3, 2.5, 2.6, 2.7, 2.6, 2.5], cy=-.004)
def pv_shell(p):
    x, y, z = col(p); q = p.copy(); q[:, 0] = np.abs(x); d = slab(PV(p), .0036); d = smax(d, z-(.078-.16*np.abs(y)), .003); d = smax(d, -.104-z, .004); d = smax(d, .0775-ln((q-A(K.HIPX+.012, 0, -.008))*A(.92, 1, .92)), .004)
    d = seam(d, y+.004); s = np.where(y > 0, np.abs(x)-(.036+.35*np.maximum(z, 0)), 1.); d = seam(d, s); s = np.where(y < 0, z-(.034-1.2*x*x), 1.); d = seam(d, s); return d
def pv_core(p): x, y, z = col(p); q = p.copy(); q[:, 0] = np.abs(x); d = smax(PV(p)+.0062, z-.076, .004); return smax(d, .066-ln(q-A(K.HIPX, 0, 0)), .003)
# ------------------------------------------------------------------ arm
_cp = ell((.006, 0., .002), (.0560, .0620, .0600), 2.25)
def cp_shell(p): x, y, z = col(p); d = slab(_cp(p), .0036); d = smax(d, -z-.026-.55*x, .004); d = smax(d, -x-.030, .004); s = z-(.016+.25*x); return seam(d, np.where(x > .0, s, 1.))
def cp_core(p): return smax(sph(p, (0, 0, 0), .0500), -p[:, 2]-.043, .004)
L1, L2 = K.UPPER, K.FORE
UA = loft([-.02, -.045, -.085, -.15, -.21, -.26, -.30], [.040, .0425, .0440, .0415, .0385, .0380, .038], [.043, .0465, .0480, .0440, .0400, .0385, .0385], [.043, .0465, .0490, .0460, .0405, .0385, .038], 2.35, cx=.002)
def cy_x(p, c, r): return r-np.hypot(p[:, 1]-c[1], p[:, 2]-c[2])
def ua_shell(p):
    x, y, z = col(p); d = slab(UA(p), .0032); d = smax(d, z+.041+.42*x, .0035); d = smax(d, cy_x(p, (0, 0, -L1), .0475), .0035); d = seam(d, z+.100+.42*x); s = np.where(z < -.100-.42*x, np.abs(y+.004)-.0, 1.); return seam(d, s)
def ua_core(p): x, y, z = col(p); d = smax(UA(p)+.0058, z+.030, .003); d = smax(d, cy_x(p, (0, 0, -L1), .040), .003); r = np.hypot(x-.002, y); d = smin(d, smax(np.abs(r-.0405)-.0040, np.abs(z+.034+.42*x)-.0030, .003), .001); return smin(d, elbow_discs(p-A(0, 0, -L1), .0405, .0275, .0055), .002)
def elbow_discs(p, x0, r, h): q = p.copy(); q[:, 0] = np.abs(p[:, 0]); a = cyl(q, (x0-.0035, 0, 0), 0, r, h, .002); arm = box(q, (x0-.0040, 0, r*1.2), (.0038, r*.72, r*1.35), .003); return smin(a, arm, .006)
FA = loft([-.02, -.045, -.08, -.125, -.17, -.215, -.235], [.0385, .0410, .0425, .0385, .0335, .0295, .0285], [.0385, .0410, .0420, .0385, .0335, .0290, .0280], [.0385, .0420, .0440, .0385, .0335, .0285, .0275], [2.4, 2.4, 2.3, 2.05, 2.3, 2.5, 2.5])
SP = -.128
def fa_shell(p): x, y, z = col(p); d = slab(FA(p), .0032); d = smax(d, cy_x(p, (0, 0, 0), .0475), .0035); d = smax(d, SP+.0042-z, .002); return seam(d, np.where(y < 0, x, 1.))
def fa_core(p): x, y, z = col(p); d = smax(FA(p)+.0058, cy_x(p, (0, 0, 0), .040), .003); d = smax(d, SP-.002-z, .001); d = smin(d, smax(np.abs(FA(p)+.0032)-.0022, np.abs(z-SP)-.0032, .0015), .001); return smin(d, elbow_discs(p*A(1, 1, -1), .0295, .0265, .0045), .002)
def fb_shell(p):
    x, y, z = col(p); d = slab(FA(p), .0032); d = smax(d, z-SP+.0042, .002); d = smax(d, -.222-z+.0*x, .003); g = np.where(x > 0, rect2(y, z+.172, .0105, .026, .010), 1.); d = seam(d, g); return seam(d, z+.206)
def fb_core(p): x, y, z = col(p); d = smax(smax(FA(p)+.0058, z-SP-.002, .001), -.226-z, .003); return smin(d, cap(p, (0, 0, -.215), (0, 0, -.240), .0175, .0155), .004)
# ------------------------------------------------------------------ hand. origin = wrist. x = back of the hand, y = thumb side, -z = fingers
PM = loft([.004, -.008, -.030, -.060, -.085, -.106], [.0125, .0135, .0150, .0150, .0140, .0120], [.0210, .0240, .0350, .0410, .0425, .0420], [.0210, .0240, .0340, .0405, .0415, .0410], [2.3, 2.4, 2.7, 3.0, 3.2, 3.2])
def knuck(p, r): return np.minimum.reduce([np.hypot(p[:, 0]-K.FING[f][0][0], p[:, 2]-K.FING[f][0][2])-r+np.maximum(np.abs(p[:, 1]-K.FING[f][0][1])-.0106, 0)*4 for f in K.FN])
def pm_shell(p):
    x, y, z = col(p); d = slab(PM(p), .0026, .0012); d = smax(d, -.0015-x, .0025); d = smax(d, z+.011, .002); d = smax(d, -knuck(p, .0118), .002); d = smax(d, -.112-z, .002); d = seam(d, z+.074+.25*np.abs(y)*0, .0007); d = seam(d, np.where(z > -.074, np.abs(y)-.0185-.10*(z+.074), 1.), .0007); return smax(d, .0145-ln(p-A(-.004, .034, -.030)), .002)
def pm_core(p):
    x, y, z = col(p); d = smax(PM(p)+.0042, z-.002, .003); d = smax(d, -knuck(p, .0104), .001); d = smax(d, -.107-z, .002)
    for f in K.FN: b, L, r = K.FING[f]; q = p.copy(); q[:, 1] = np.abs(p[:, 1]-b[1]); d = smin(d, box(q, (b[0], .0088, b[2]+.006), (r*.72, .0013, .013), .0011), .001)
    d = smin(d, cap(p, (-.003, .016, -.030), (-.006, .028, -.027), .0115, .0118), .006); return smin(d, cap(p, (0, 0, .004), (0, 0, -.02), .0125, .013), .004)
def pm_pad(p):
    x, y, z = col(p); d = PM(p)-.0010; d = smax(d, x+.0035, .003); d = smax(d, z+.016, .004); d = smax(d, -.0965-z+.10*np.abs(y), .003); d = smax(d, -knuck(p, .0110), .002); a = smax(d, .0014-np.abs(z+.066+.10*y), .0025); b = np.where(z < -.066-.1*y, np.minimum.reduce([np.abs(y-c) for c in (-.0208, 0, .0208)]), 1.); a = smax(a, .0011-b, .002); return smax(a, .0150-ln(p-A(-.006, .034, -.028)), .003)
def phal(L, r0, r1, last, thumb=False):
    """one finger bone: hinge at 0, bends towards -x round y (thumb: round x towards +y ... see below)"""
    b = L-(r1*.86 if last else 0.); body = lambda p: cap(p*A(1, 1.02, 1), (0, 0, -r0*.4), (0, 0, -b), r0, r1); gap = r1*1.02
    def endcut(p): return .012*0-1.+0*p[:, 0] if last else gap-np.hypot(p[:, 0], p[:, 2]+L)
    def shell(p):
        x, y, z = col(p); d = slab(body(p), .0020, .0009); d = smax(d, (-.0012 if not last else .0018)-x, .0016); d = smax(d, r0*1.03-np.hypot(x, z), .0016); d = smax(d, endcut(p), .0016)
        return smax(d, -(b+r1*.30)-z, .002) if last else d
    def core(p):
        x, y, z = col(p); d = body(p)+.0028; d = smax(d, r0*.93-np.hypot(x, z), .001); d = smax(d, endcut(p)-r1*.06, .001); h = cyl(p, (0, 0, 0), 1, r0*.86, r0*.70, .0008); d = smin(d, h, .0008); d = smin(d, box(p, (0, 0, -r0*.8), (r0*.62, r0*.62, r0*.9), .001), .001)
        if not last: q = p.copy(); q[:, 1] = np.abs(y); d = smin(d, box(q, (0, r1*.86, -L+r1*.55), (r1*.62, .00125, r1*1.15), .0010), .0012); d = smin(d, cyl(q, (0, r1*.86, -L), 0+1, r1*.62, .00125, .0008), .0008)
        return d
    def pad(p):
        x, y, z = col(p); d = body(p)*1.; d = smax(d, x+(.0002 if last else .0026), .0016) if not last else smax(d, smin(x-.0006, z+b+r1*.42, .004), .0016); d = smax(d, r0*1.10-np.hypot(x, z), .0018); d = smax(d, endcut(p), .0016)
        if last: d = d+.00022*np.cos(z*2*math.pi/.0016)*(x < -r1*.35)*(z > -b-r1*.4)
        return d
    return [('shell', shell), ('dark', core), ('rubber', pad)]
# ------------------------------------------------------------------ leg
L3, L4 = K.THIGH, K.SHIN
TH = loft([.055, .02, -.03, -.09, -.17, -.26, -.33, -.37, -.40], [.056, .066, .0730, .0745, .0690, .0590, .0525, .0505, .050], [.060, .069, .0770, .0800, .0745, .0640, .0570, .0545, .054], [.062, .071, .0790, .0810, .0735, .0600, .0500, .0480, .047], [2.3, 2.3, 2.35, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4], cx=.004)
def th_shell(p):
    x, y, z = col(p); d = slab(TH(p), .0036); d = smax(d, z-(.030+.75*x-.55*np.maximum(y, 0)), .005); d = smax(d, cy_x(p, (0, 0, -L3), .0610), .004); s = np.where(x > 0, y-.012-.10*(z+.2), 1.); d = seam(d, s); s = z+.285-.35*y; return seam(d, s)
def th_core(p): x, y, z = col(p); d = smax(TH(p)+.0064, z-(.012+.75*x-.55*np.maximum(y, 0)), .004); d = smax(d, cy_x(p, (0, 0, -L3), .0535), .003); return smin(d, elbow_discs(p-A(0, 0, -L3), .0535, .0390, .0065), .002)
def hip_ball(p): return smin(sph(p, (-.002, 0, 0), .0610), cyl(p, (-.03, 0, 0), 0, .05, .02, .006), .004)
SN = loft([-.02, -.05, -.10, -.16, -.23, -.30, -.345, -.37], [.0500, .0530, .0545, .0520, .0450, .0385, .0365, .0365], [.0470, .0500, .0500, .0465, .0420, .0385, .0370, .0370], [.0480, .0560, .0660, .0665, .0540, .0400, .0360, .0360], 2.35, cx=.002)
def sn_shell(p):
    x, y, z = col(p); d = slab(SN(p), .0036); d = smax(d, cy_x(p, (0, 0, 0), .0610), .004); d = smax(d, -.352-z-.35*np.maximum(-y, 0)*0, .004); s = np.where(np.abs(x) > .004, y+.010-.06*(z+.2), 1.); d = seam(d, np.where(z > -.305, s, 1.)); d = seam(d, z+.305)
    for i in range(4): d = np.where(y < 0, smax(d, -rect2(x, z+.215+i*.013, .0165-.0015*i, .0022, .0021), .0014), d)
    return d
def sn_core(p): x, y, z = col(p); d = smax(SN(p)+.0064, cy_x(p, (0, 0, 0), .0535), .003); d = smax(d, -.356-z, .004); d = smin(d, elbow_discs(p*A(1, 1, -1), .0400, .0375, .0055), .002); return smin(d, cap(p, (0, 0, -.34), (0, 0, -.385), .024, .022), .006)
_kc = ell((0, .002, 0), (.0480, .0600, .0660), 2.4)
def kneecap(p): x, y, z = col(p); d = slab(_kc(p), .0042, .0018); d = smax(d, .026-y, .004); d = smax(d, rect2(x, z, .0375, .0500, .024), .004); return seam(d, rect2(x, z+.002, .0245, .0360, .016), .0008)
def kc_core(p): x, y, z = col(p); return smax(smax(_kc(p)+.0052, .012-y, .003), rect2(x, z, .032, .044, .020), .003)
# foot: along y. floor at z = -ANKLE
_fo = loft([-.086, -.070, -.030, .010, .050, .090, .130, .165, .184], [.018, .0310, .0385, .0410, .0435, .0465, .0460, .0365, .018], [.018, .0340, .0560, .0620, .0480, .0350, .0270, .0195, .010], .040, [2.3, 2.4, 2.4, 2.4, 2.4, 2.5, 2.5, 2.4, 2.2])       # y up here
def FO(p): q = np.stack([p[:, 0]-.004*np.clip(p[:, 1]/.1, -1, 1.5), p[:, 2]+.066, p[:, 1]], -1); return _fo(q)
FL = -K.ANKLE
def ft_shell(p, toe=False):
    x, y, z = col(p); d = slab(FO(p), .0036); d = smax(d, -.0665-z+np.where(y < -.04, .0, 0), .003); d = smax(d, .0465-ln(p-A(0, -.002, .010)), .004); d = smax(d, -.084-y, .004) if not toe else smax(d, y-.182, .003); c = y-.110+3.*x*x; d = smax(d, (-c if toe else c)+.0022, .0025)
    if not toe: d = seam(d, np.where(y < .0, z+.040+.5*(y+.04), 1.)); d = seam(d, np.where((y > .0), np.abs(x)-.020+.05*y, 1.))
    return d
def ft_core(p, toe=False): x, y, z = col(p); d = smax(FO(p)+.0062, -.071-z, .002); c = y-.110+3.*x*x; d = smax(d, (-c if toe else c), .002); d = smax(d, .040-ln(p-A(0, -.002, .010)), .003); return d if toe else smin(d, smin(cap(p, (0, 0, .010), (0, 0, -.05), .0215, .026), cyl(p, (0, 0, 0), 0, .0165, .0330, .002), .003), .003)
def ft_sole(p, toe=False):
    x, y, z = col(p); q = p.copy(); q[:, 2] = -.066; d = FO(q)-.0012; d = smax(d, -.0680+0*z+z+.0*y+.0680*2-.0680+0., .003) if 0 else smax(d, z+.0676, .0025); up = np.maximum(y-.15, 0)*.22+np.maximum(-.062-y, 0)*.25; d = smax(d, FL+up-z, .003); c = y-.110+3.*x*x; d = smax(d, (-c if toe else c)+.0008, .002); g = np.abs((y+200*x*x*.02) % .0125-.00625)-.0014; d = smax(d, -np.maximum(g, z+.0805), .001); return smax(d, .0007-np.abs(z+.0745), .001)
# ------------------------------------------------------------------ list
def shape(n):
    B = lambda a, b: (a, b)
    if n == 'chest': b = B((-.16, -.125, .04), (.16, .125, .47)); return [('shell', ch_shell, *b, .0011, 78000), ('dark', ch_core, *b, .0018, 22000), ('dark', ch_collar, (-.18, -.07, .30), (.18, .07, .45), .0014, 9000), ('dark', neckring, (-.07, -.08, .44), (.07, .06, .466), .001, 4500)]
    if n == 'head': b = B((-.085, -.105, -.01), (.085, .105, .216)); return [('shell', hd_shell, *b, .0009, 52000), ('glass', hd_visor, *b, .0011, 26000), ('dark', hd_core, *b, .0015, 11000)]
    if n == 'pelvis': b = B((-.13, -.11, -.12), (.13, .10, .09)); return [('shell', pv_shell, *b, .0011, 36000), ('dark', pv_core, *b, .0018, 9000)]
    if n == 'cap': b = B((-.06, -.07, -.07), (.07, .07, .07)); return [('accent', cp_shell, *b, .0009, 17000), ('dark', cp_core, *b, .0016, 4000)]
    if n == 'uarm': b = B((-.055, -.06, -.335), (.055, .06, .01)); return [('shell', ua_shell, *b, .0009, 20000), ('dark', ua_core, *b, .0012, 12000)]
    if n == 'forea': b = B((-.05, -.055, -.14), (.05, .05, .035)); return [('accent', fa_shell, *b, .0008, 13000), ('dark', fa_core, *b, .0011, 11000)]
    if n == 'foreb': b = B((-.045, -.045, -.262), (.045, .045, -.11)); return [('accent', fb_shell, *b, .0008, 15000), ('dark', fb_core, *b, .0012, 5000)]
    if n == 'palm': b = B((-.028, -.05, -.118), (.028, .056, .02)); return [('shell', pm_shell, *b, .0006, 12000), ('dark', pm_core, *b, .0007, 13000), ('rubber', pm_pad, *b, .0007, 9000)]
    if n[:-1] in K.FN or n[:-1] == 'thumb':
        i = int(n[-1]); L, r = (K.FING[n[:-1]] if n[:-1] in K.FN else K.THUMB)[1:]; r0 = r*(1-.06*i); r1 = r*(1-.06*(i+1)); q = r+.003; out = []
        for m, f in phal(L[i], r0, r1, i == 2): out.append((m, f, (-q, -q, -L[i]-r-.002), (q, q, r+.002), .0003, {'shell': 2600, 'dark': 3200, 'rubber': 2600}[m]))
        return out
    if n == 'thigh': b = B((-.08, -.09, -.46), (.09, .09, .07)); return [('shell', th_shell, *b, .0012, 24000), ('dark', th_core, *b, .0015, 12000)]
    if n == 'hip': return [('dark', hip_ball, (-.07, -.07, -.07), (.07, .07, .07), .002, 3000)]
    if n == 'shin': b = B((-.065, -.075, -.415), (.065, .06, .05)); return [('shell_d', sn_shell, *b, .0011, 22000), ('dark', sn_core, *b, .0014, 11000)]
    if n == 'knee': b = B((-.05, .005, -.06), (.05, .068, .06)); return [('shell_d', kneecap, *b, .0008, 9000), ('dark', kc_core, *b, .0015, 2000)]
    if n in ('foot', 'toe'):
        t = n == 'toe'; b = B((-.055, .07 if t else -.092, -.088), (.055, .192 if t else .13, .04)); g = lambda f: (lambda p: f(p, t)); return [('shell_d', g(ft_shell), *b, .0009, 7000 if t else 17000), ('dark', g(ft_core), *b, .0014, 2500 if t else 8000), ('rubber', g(ft_sole), *b, .0009, 7000 if t else 14000)]
    raise KeyError(n)
PARTS = ['chest', 'head', 'pelvis', 'cap', 'uarm', 'forea', 'foreb', 'palm']+[f+str(i) for f in K.FN+('thumb',) for i in range(3)]+['thigh', 'hip', 'shin', 'knee', 'foot', 'toe']
def low(n):
    """far away version: closed soft solids"""
    B = lambda s: (tuple(-np.asarray(s[0])), tuple(s[1])); sp = lambda c, r: (lambda p: sph(p, c, r))
    if n == 'head': return [('shell', lambda p: smax(HD(p), .006-vis_mask(p), .003), (-.09, -.11, -.01), (.09, .11, .22), .005, 300), ('glass', lambda p: smax(HD(p)+.0015, vis_mask(p)-.002, .003), (-.09, -.11, -.01), (.09, .11, .22), .005, 170)]
    if n == 'chest': return [('shell', lambda p: smax(smax(CH(p), .055-p[:, 2], .01), .062-ln(p*A(1, 1, 1)*np.where(p[:, :1] < 0, A(-1, 1, 1), A(1, 1, 1))-SH), .006), (-.17, -.13, .03), (.17, .13, .48), .008, 460), ('dark', lambda p: np.minimum(sph(np.where(p[:, :1] < 0, -1, 1)*p*A(1, 0, 0)+p*A(0, 1, 1), SH, .049), cap(p, (0, -.012, .44), (0, -.006, .54), .050)), (-.24, -.08, .30), (.24, .08, .56), .008, 200)]
    if n == 'pelvis': return [('shell', lambda p: smax(PV(p), .070-ln(np.abs(p*A(1, 0, 0))+p*A(0, 1, 1)-A(K.HIPX+.012, 0, 0)), .006), (-.14, -.12, -.12), (.14, .12, .1), .007, 260), ('dark', lambda p: np.minimum(sph(np.abs(p*A(1, 0, 0))+p*A(0, 1, 1), (K.HIPX, 0, 0), .062), ln((p-A(0, 0, .12))*A(.86, 1, .8))-.070), (-.17, -.1, -.08), (.17, .1, .24), .008, 170)]
    if n == 'cap': return [('accent', lambda p: smax(_cp(p), -p[:, 2]-.03-.5*p[:, 0], .004), (-.07, -.07, -.08), (.07, .07, .07), .006, 130)]
    if n == 'uarm': return [('shell', lambda p: smax(smax(UA(p), p[:, 2]+.04, .004), -.262-p[:, 2], .004), (-.06, -.06, -.28), (.06, .06, .0), .006, 120), ('dark', cap_(0, 0, -.25, -.31, .034), (-.05, -.05, -.35), (.05, .05, -.2), .007, 70)]
    if n == 'forea': return [('accent', lambda p: smax(smax(FA(p), p[:, 2]+.034, .004), -.224-p[:, 2], .004), (-.055, -.055, -.24), (.055, .055, .0), .006, 130)]
    if n == 'palm': return [('dark', lambda p: smin(PM(p), np.minimum(smax(box(p, (-.012, 0, -.135), (.010, .040, .050), .008), 0*p[:, 0]-1, .001), cap(p, (-.004, .03, -.03), (-.018, .056, -.085), .011)), .01), (-.04, -.055, -.2), (.03, .075, .02), .005, 130)]
    if n == 'thigh': return [('shell', lambda p: smax(smax(TH(p), p[:, 2]-.02-.6*p[:, 0]+.5*np.maximum(p[:, 1], 0), .006), -.362-p[:, 2], .005), (-.08, -.09, -.38), (.09, .09, .08), .008, 150), ('dark', cap_(0, 0, -.35, -.43, .047), (-.06, -.06, -.49), (.06, .06, -.29), .008, 70)]
    if n == 'shin': return [('shell_d', lambda p: smax(smax(SN(p), p[:, 2]+.045, .005), -.350-p[:, 2], .004), (-.07, -.08, -.37), (.07, .07, .0), .008, 150), ('dark', cap_(0, 0, -.34, -.39, .024), (-.03, -.03, -.42), (.03, .03, -.3), .006, 40)]
    if n == 'foot': return [('shell_d', lambda p: smax(FO(p), -.066-p[:, 2], .004), (-.06, -.1, -.07), (.06, .2, .02), .006, 130), ('rubber', lambda p: smax(FO(np.stack([p[:, 0], p[:, 1], 0*p[:, 2]-.066], -1)), np.abs(p[:, 2]+.0755)-.0095, .002), (-.06, -.1, -.088), (.06, .2, -.06), .006, 60)]
def cap_(x, y, z0, z1, r): return lambda p: cap(p, (x, y, z0), (x, y, z1), r)
LOW = ['head', 'chest', 'pelvis', 'cap', 'uarm', 'forea', 'palm', 'thigh', 'shin', 'foot']

def BASE(n):
    """outer surface and thickness of the shell of a part, to throw away the inside that nobody sees"""
    return {'chest': (lambda p: CH(p)-ch_step(p), .0036), 'head': (HD, .0034), 'pelvis': (PV, .0036), 'cap': (_cp, .0036), 'uarm': (UA, .0032), 'forea': (FA, .0032), 'foreb': (FA, .0032), 'palm': (PM, .0026), 'thigh': (TH, .0036), 'shin': (SN, .0036), 'knee': (_kc, .0042), 'foot': (FO, .0036), 'toe': (FO, .0036)}.get(n)
