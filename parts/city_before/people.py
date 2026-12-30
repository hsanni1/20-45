"""Single people for the windows: capsule bodies melted together, skin/hair/clothes as vertex colours. Seat height .45, floor z 0, facing -y (to the street). python3 people.py writes people.npz"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys; sys.path.insert(0, ROOT+'/lume')
import numpy as np, os
from skimage.measure import marching_cubes
HERE = os.path.dirname(os.path.abspath(__file__))
def body(pose, skin, hair, top, legs, long_hair=False, res=.022):
    """pose: joints. returns P,I,C"""
    J = pose; c = []  # (a, b, ra, rb, colour)
    A = lambda a, b, ra, rb, col: c.append((np.array(a, float), np.array(b, float), ra, rb, np.array(col, float)))
    A(J['pel'], J['che'], .135, .150, top); n = J['neck']
    for s in ('l', 'r'):
        A(J['che']+np.array([0, 0, .07]), J['sh'+s], .10, .062, top); A(J['sh'+s], J['el'+s], .056, .046, top); A(J['el'+s], J['ha'+s], .043, .032, top); h = J['ha'+s]; d = h-J['el'+s]; d /= np.linalg.norm(d); A(h+d*.01, h+d*.09, .037, .030, skin)
        A(J['pel'], J['hi'+s], .12, .095, legs); A(J['hi'+s], J['kn'+s], .092, .066, legs); A(J['kn'+s], J['fo'+s], .062, .045, legs); f = J['fo'+s]; A(f, f+np.array([0, -.16, -.03]), .045, .04, (.06, .06, .07))
    hd = J['head']; f = J['face']; f = f/np.linalg.norm(f); up = np.array([0, 0, 1.])-f*f[2]; up /= np.linalg.norm(up)
    A(J['che']+np.array([0, 0, .12]), hd-up*.05, .055, .052, skin); A(hd-up*.035+f*.030, hd+up*.045+f*.012, .070, .083, skin); A(hd-up*.085+f*.062, hd-up*.07+f*.055, .032, .034, skin); A(hd-up*.015+f*.105, hd-up*.032+f*.118, .010, .013, skin)
    A(hd+up*.055-f*.022, hd+up*.062+f*.012, .092, .084, hair); A(hd-up*.01-f*.045, hd+up*.02-f*.04, .075, .085, hair)
    if long_hair: A(hd-f*.05, hd-up*.20-f*.055, .078, .055, hair)
    a = np.array([q[0] for q in c]); b = np.array([q[1] for q in c]); lo = np.minimum(a, b).min(0)-.2; hi = np.maximum(a, b).max(0)+.2; ax = [np.arange(lo[k], hi[k], res) for k in range(3)]; X = np.stack(np.meshgrid(*ax, indexing='ij'), -1).astype(np.float32); D = []
    def sd(X):
        out = []
        for p, q, ra, rb, _ in c: v = q-p; t = np.clip(((X-p) @ v)/max(v @ v, 1e-9), 0, 1); out.append(np.linalg.norm(X-p-t[..., None]*v, axis=-1)-(ra+(rb-ra)*t))
        return np.stack(out, -1)
    D = sd(X); k = .018; F = -k*np.log(np.exp(-np.clip(D, -.5, .5)/k).sum(-1)); P, T, _, _ = marching_cubes(F, 0., spacing=(res,)*3); P = P+lo; d = sd(P.astype(np.float32)); w = np.exp(-d/.006); w /= w.sum(1, keepdims=True); C = w @ np.array([q[4] for q in c]); return P.astype(np.float32), T.astype(np.uint32), C.astype(np.float32)
def pose(kind, r):
    v = lambda *a: np.array(a, float); j = lambda s=.012: r.normal(0, s, 3)
    if kind in ('desk', 'bed', 'sofa'):
        lean = dict(desk=-.13, bed=-.20, sofa=.10)[kind]; p = v(0, 0, .56); ch = v(0, lean, 1.0)+j(); J = dict(pel=p, che=ch, neck=ch, hil=v(-.10, -.05, .55), hir=v(.10, -.05, .55), knl=v(-.14, -.47, .53), knr=v(.14, -.46, .53), fol=v(-.13, -.42, .08), fo_=0, **{'for': v(.15, -.50, .08)})
        J.update(shl=ch+v(-.19, .01, .10), shr=ch+v(.19, .01, .10)); hd = ch+v(0, -.07 if kind != 'sofa' else -.02, .345); J['head'] = hd; J['face'] = dict(desk=v(0, -1, -.30), bed=v(.08, -1, -.75), sofa=v(0, -1, .02))[kind]
        if kind == 'desk': J.update(ell=ch+v(-.25, -.12, -.17), elr=ch+v(.25, -.12, -.17), hal=ch+v(-.10, -.36, -.17), har=ch+v(.12, -.36, -.17))
        if kind == 'bed': J.update(ell=ch+v(-.22, -.12, -.20), elr=ch+v(.22, -.12, -.20), hal=ch+v(-.05, -.32, -.06), har=ch+v(.06, -.32, -.06))
        if kind == 'sofa': J.update(ell=ch+v(-.27, -.06, -.18), elr=ch+v(.27, -.06, -.18), hal=ch+v(-.20, -.30, -.28), har=ch+v(.14, -.30, -.25))
    else:
        ch = v(.02, -.02, 1.32)+j(); J = dict(pel=v(0, 0, .95), che=ch, neck=ch, hil=v(-.09, 0, .90), hir=v(.09, 0, .90), knl=v(-.10, -.03, .50), knr=v(.12, -.05, .50), fol=v(-.10, .03, .08), **{'for': v(.14, 0, .08)}); J.update(shl=ch+v(-.19, .0, .10), shr=ch+v(.19, .0, .10)); J['head'] = ch+v(0, -.05, .345); J['face'] = v(.1, -1, -.6)
        if kind == 'phone': J.update(ell=ch+v(-.23, -.08, -.20), elr=ch+v(.24, -.06, -.19), hal=ch+v(-.06, -.30, -.10), har=ch+v(.05, -.31, -.05))
        if kind == 'look': J.update(ell=ch+v(-.25, -.02, -.22), elr=ch+v(.30, -.18, .02), hal=ch+v(-.10, -.24, -.20), har=ch+v(.27, -.42, .22)); J['face'] = v(-.15, -1, -.18); J['head'] = ch+v(-.01, -.10, .34)
        if kind == 'sink': J.update(ell=ch+v(-.24, -.08, -.22), elr=ch+v(.24, -.08, -.22), hal=ch+v(-.12, -.32, -.34), har=ch+v(.12, -.32, -.34))
    J['head'] = J['head']+j(); return J
KINDS = ('desk', 'phone', 'bed', 'sofa', 'look', 'sink'); SKIN = [(.88, .68, .55), (.72, .50, .36), (.45, .29, .20), (.93, .75, .63), (.60, .40, .28)]; HAIR = [(.07, .05, .04), (.16, .09, .05), (.35, .33, .32), (.05, .05, .06), (.42, .25, .10)]; TOP = [(.62, .60, .56), (.30, .36, .45), (.55, .20, .16), (.75, .72, .66), (.24, .32, .26), (.70, .52, .22), (.42, .32, .46)]
if __name__ == '__main__':
    out = {}
    for i in range(18):
        r = np.random.default_rng(100+i); k = KINDS[i % 6]
        for lod, res in (('n', .02), ('m', .042)):
            P, T, C = body(pose(k, np.random.default_rng(i)), SKIN[r.integers(5)], HAIR[r.integers(5)], TOP[r.integers(7)], [(.16, .18, .24), (.2, .19, .18), (.35, .35, .36)][r.integers(3)], r.random() < .45, res); out['%s%d_P' % (lod, i)] = P; out['%s%d_I' % (lod, i)] = T; out['%s%d_C' % (lod, i)] = C
        print(i, k, len(T))
    np.savez(HERE+'/people.npz', **out)
