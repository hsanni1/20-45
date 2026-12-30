"""python3 build_fly.py -> flyers.npz. four vehicles, each: paint / rest (without ducts), ducts d0.., rotors r0.., all baked together (near traffic), light version. origin: middle, belly at z about 0, x right, y forward."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, ROOT, ROOT+'/lume']
import numpy as np, math, json
from geo import *
from film.kit import bbox_n
from lume import save_asset
T = np.load(HERE+'/text.npz')
W = (1, 1, 1)
class Bag:
    def __init__(s): s.d = {}
    def add(s, m, M, X=None, C=None):
        if len(M[1]) == 0: return
        M = compact(M if X is None else mv(M, X)); s.d.setdefault(m, []).append((*M, np.broadcast_to(np.asarray(W if C is None else C, float), M[0].shape)))
    def parts(s, only=None, skip=()):
        o = []
        for m, L in s.d.items():
            if (only and m not in only) or m in skip: continue
            k = np.r_[0, np.cumsum([len(x[0]) for x in L])]; q = dict(P=np.vstack([x[0] for x in L]).astype(np.float32), I=np.vstack([x[1]+k[i] for i, x in enumerate(L)]).astype(np.uint32), N=np.vstack([x[2] for x in L]).astype(np.float32), mat=m)
            if m in ('vc', 'vcs'): q['C'] = np.vstack([x[3] for x in L]).astype(np.float32)
            o.append(q)
        return o
    def join(s, o, X=None):
        for m, L in o.d.items():
            for x in L: s.add(m, x[:3], X, None if m not in ('vc', 'vcs') else x[3])
def box(h, c=(0, 0, 0), b=.02, r=(0, 0, 0), seg=2): return mv(bbox_n(np.asarray(h, float), b, seg), TRS(c, r))
_s = lath([(math.sin(a), -math.cos(a)) for a in np.linspace(0, np.pi, 9)], 12)
def ell(c, r, rot=(0, 0, 0)): return mv(_s, TRS(c, rot, r))
def cap(a, b, ra, rb=None):
    a, b = np.asarray(a, float), np.asarray(b, float); rb = ra if rb is None else rb; d = nrm(b-a); return tub([a-d*ra*.95, a-d*ra*.6, a, b, b+d*rb*.6, b+d*rb*.95], [ra*.3, ra*.8, ra, rb, rb*.8, rb*.3], 10)
SK = [(.80, .62, .52), (.55, .38, .28), (.36, .23, .16), (.70, .50, .38), (.88, .72, .62)]
def seat(B, p, w=.24, C=(.20, .20, .22), acc=(.62, .40, .22), seg=2):
    x, y, z = p; B.add('vcs', box((w, .25, .07), (x, y+.05, z-.07), .05, seg=seg), None, C); B.add('vcs', box((w, .06, .33), (x, y-.24, z+.30), .05, (10, 0, 0), seg), None, C); B.add('vcs', box((w*.55, .05, .10), (x, y-.31, z+.72), .045, (6, 0, 0), seg), None, C); B.add('vcs', box((.02, .008, .30), (x, y-.175, z+.30), .005, (10, 0, 0), seg), None, acc); B.add('vcs', box((w*.7, .2, .10), (x, y, z-.24), .02, seg=seg), None, (.09, .09, .10))
def person(B, p, s=1., shirt=(.3, .4, .5), pants=(.12, .13, .17), hair=(.06, .04, .03), skin=0, turn=0., wave=0, lap=0, long=0, lean=0.):
    """seated, p = middle of the seat's top, looks along +y"""
    sk = SK[skin % 5]; q = Bag(); a = lambda m, C: q.add('vc', m, None, C)
    a(ell((0, -.02, .10), (.165, .125, .12)), pants); a(ell((0, -.06, .33), (.175, .115, .27)), shirt); a(ell((0, -.065, .47), (.205, .10, .11)), shirt); a(cap((0, -.06, .56), (0, -.045, .66), .052), sk)
    H = TRS((0, -.03, .755), (0, 0, turn)); hd = lambda m, C: q.add('vc', m, H, C); hd(ell((0, .0, .0), (.075, .094, .115)), sk); hd(ell((0, .02, -.055), (.056, .072, .062)), sk); hd(ell((0, .098, -.008), (.013, .02, .022)), sk); hd(ell((0, -.018, .028), (.084, .094, .105)), hair); hd(ell((0, .036, .088), (.066, .058, .035)), hair)
    for e in (-1, 1): hd(ell((e*.03, .084, .016), (.013, .009, .007)), (.05, .04, .04)); hd(ell((e*.076, 0, -.01), (.012, .02, .03)), sk)
    if long: hd(ell((0, -.055, -.08), (.075, .055, .15)), hair)
    for e in (-1, 1):
        a(cap((e*.09, .02, .08), (e*.11, .42, .09), .078, .058), pants); a(cap((e*.11, .43, .07), (e*.10, .47, -.30), .055, .042), pants); a(ell((e*.10, .54, -.34), (.045, .12, .042)), (.85, .85, .83)); sh = (e*.205, -.06, .49)
        if wave == e: el = (e*.31, .05, .36); h = (e*.34, .12, .62)
        elif lap: el = (e*.25, .02, .24); h = (e*.05, .24, .24)
        else: el = (e*.25, .0, .24); h = (e*.13, .30, .19)
        a(cap(sh, el, .052, .042), shirt); a(cap(el, h, .040, .030), shirt if skin % 2 else sk); a(ell(h, (.035, .045, .03)), sk)
    if lap: q.add('vc', box((.10, .07, .006), (0, .24, .27), .004, (35, 0, 0)), None, (.06, .06, .07))
    B.join(q, TRS(p, (lean, 0, 0), s))
def decal(B, key, mat, h, c, lf, side=1, stretch=1.):
    """word on the flank at c=(y, z)"""
    P, I = T[key+'_P'], T[key+'_I']; y = c[0]+side*P[:, 0]*h*stretch; z = c[1]+P[:, 1]*h
    def X(y, z): w, zc, a, b, n = lf.at(y); d = z-zc; return w*np.maximum(1-(np.abs(d)/np.where(d > 0, a, b))**n, 1e-4)**(1/n)
    x = X(y, z); e = .01; N = nrm(np.stack([np.ones_like(x), -(X(y+e, z)-X(y-e, z))/2/e, -(X(y, z+e)-X(y, z-e))/2/e], 1)); Q = np.stack([x, y, z], 1)+N*.004; Q[:, 0] *= side; N[:, 0] *= side; g = np.cross(Q[I[:, 1]]-Q[I[:, 0]], Q[I[:, 2]]-Q[I[:, 0]]); I = np.where((np.sum(g*N[I[:, 0]], 1) < 0)[:, None], I[:, ::-1], I); B.add(mat, (Q, I, N))
class Body(dict):
    """mat -> mesh, cut further and further"""
    def carve(s, f, into=None, src=('paint',), w=.007, seam='seam', depth=.006, inset=0.):
        for m in list(src):
            if m not in s: continue
            if w and HI: i, b, o = band(s[m], f, w); s.put(seam, push(b, -depth))
            else: i, o = cut(s[m], f)
            s[m] = o; s.put(into or m, push(i, -inset) if inset else i)
    def put(s, m, M):
        if len(M[1]) == 0: return
        M = compact(M); s[m] = (np.vstack([s[m][0], M[0]]), np.vstack([s[m][1], M[1]+len(s[m][0])]), np.vstack([s[m][2], M[2]])) if m in s else M
    def drop(s, f, src=None):
        for m in list(src or s): s[m] = cut(s[m], f)[1]
    def to(s, B):
        for m, M in s.items(): B.add(m, M)
X_, Y_, Z_ = (lambda P: P[:, 0]), (lambda P: P[:, 1]), (lambda P: P[:, 2])
def side(f): return lambda P: f(P[:, 1], P[:, 2])                                   # drawn on the flank, both sides
def top(f, up=1, z0=0.): return lambda P: np.maximum(f(P[:, 0], P[:, 1]), (z0-P[:, 2])*up)      # drawn from above (up=1) or on the belly (-1)
def ends(front, y0, z0, h): return lambda P: np.maximum(np.abs(P[:, 2]-z0)-h, (y0-P[:, 1]) if front else (P[:, 1]-y0))
def louvre(B, c, hx, hy, n, rot=(0, 0, 0)):
    X = TRS(c, rot); B.add('seam', box((hx, hy, .006), b=.004), X)
    for i in range(n): B.add('trim', box((hx*.94, hy/n*.55, .004), (0, -hy+(i+.5)*2*hy/n, .010), .003, (28, 0, 0), 1), X)
def duct(R, sd, accent='paint2', deep=.62, flaps=3, blades=9):
    """ducted fan, axis z, air comes in at +z. returns static bag, rotor bag, light bag"""
    B, Q, Lo = Bag(), Bag(), Bag(); h = R*deep; t = .13*R+.03; z1, z0 = h*.5, -h*.55; n = 56; a = np.linspace(0, np.pi, 9)
    lip = [(R+t/2-math.cos(q)*t/2, z1-t*.45+math.sin(q)*t*.75) for q in a]; ins = [(R*.985, z0), (R*.97, z0*.5), (R*.985, 0), lip[0]]; o = [(R+t, z1-t*.45), (R+t*1.02, z1-t*1.4), (R+t*.93, z0*.25), (R+t*.62, z0*.7), (R+t*.22, z0)]
    if not HI: raise 0
    B.add('ductin', lath(ins, n)); B.add('metal', lath(lip, n)); m = lath(np.c_[smooth_key([(i, p[0]) for i, p in enumerate(o)], np.linspace(0, 4, 17), .1), np.interp(np.linspace(0, 4, 17), range(5), [p[1] for p in o])], n); b = Body(paint=m); b.carve(lambda P: np.abs(P[:, 2]+h*.18)-.05*R-.01, accent, w=.004); b.carve(lambda P: np.maximum(np.abs(P[:, 2]-h*.05), 0)-.0001, w=.004); b.carve(lambda P: np.maximum(rrect(P[:, 1], P[:, 2], 0, h*.18, .16*R, .10*R, .03), .3-np.abs(P[:, 0])), w=.004); b.to(B); B.add('trim', lath([(R*.985, z0), (R+t*.22, z0)], n))
    r = .20*R; B.add('paint2', lath([(1e-3, z1*1.02), (r*.45, z1*.94), (r*.8, z1*.72), (r, z1*.35)], 24)); B.add('trim', lath([(r, z1*.30), (r*1.02, z0*.3), (r*.85, z0*.8), (r*.35, z0*1.25), (1e-3, z0*1.35)], 24))
    for i in range(7): q = 360/7*i+13; B.add('trim', wing([((r*.9, 0, z0*.55), .20*R, .12, (0, 0, 1), (0, 1, 0)), ((R*.99, 0, z0*.55), .16*R, .11, (0, 0, 1), (0, 1, 0))], 6), TRS((0, 0, 0), (0, 0, q)))
    for i in range(flaps): y = (i-(flaps-1)/2)*R*.55; hx = math.sqrt(max(R*R*.93-y*y, .01)); B.add('metal2', wing([((-hx, y, z0*1.12), .20*R, .13, (0, .18, 1), (0, 1, -.18)), ((hx, y, z0*1.12), .20*R, .13, (0, .18, 1), (0, 1, -.18))], 6))
    for y in (-.5, .5): B.add('metal2', cap((sd*(R+t*.6), y*R*.5, z0*.6), (sd*(R+t*.9), y*R*.5, z1*.1), .014))
    B.add('trim', ell((sd*(R+t*1.02), 0, h*.05), (.05, .11, .055))); B.add('navg' if sd > 0 else 'navr', ell((sd*(R+t*1.08), .03, h*.05), (.045, .06, .04)))
    for i in range(blades):
        st = [((x*R, 0, h*.16), c*R, .07, (math.cos(p), 0, 0) and (0, math.cos(p), math.sin(p)), (0, -math.sin(p), math.cos(p))) for x, c, p in ((.19, .17, .95), (.45, .21, .62), (.72, .19, .44), (.88, .165, .36))]; X = TRS((0, 0, 0), (0, 0, 360/blades*i)); Q.add('blade', wing(st, 5), X); st2 = [st[-1], ((.965*R, 0, h*.16), .14*R, .07, (0, math.cos(.33), math.sin(.33)), (0, -math.sin(.33), math.cos(.33)))]; Q.add('tip', wing(st2, 5), X)
    return B, Q
def duct_lo(R, sd, accent):
    B = Bag(); h = R*.62; t = .13*R+.03; B.add('paint', lath([(R*.98, h*.42), (R+t*.5, h*.55), (R+t, h*.3), (R+t*.2, -h*.55)], 12)); B.add('trim', lath([(1e-3, h*.05), (R*.99, h*.0)], 12)); B.add('navg' if sd > 0 else 'navr', box((.05, .06, .05), (sd*(R+t), 0, 0), 0.0) if 0 else lath([(1e-3, -.06), (.06, 0), (1e-3, .06)], 4, TRS((sd*(R+t*1.05), 0, 0)))); return B
def arm(B, a, b, c0, c1, t=.16, mat='paint', sweep=0.):
    a, b = np.asarray(a, float), np.asarray(b, float); m = (a+b)/2; B.add(mat, wing([(a, c0, t), ((a*.72+b*.28)+[0, sweep*.4, 0], c0*.72+c1*.28, t*.92), ((a*.3+b*.7)+[0, sweep*.3, 0], c0*.25+c1*.75, t), (b, c1, t*1.15)], 10 if HI else 3))
    if HI: B.add('metal', cap(a*.1+b*.9, b+(b-a)*.06, .055)); B.add('metal2', lath([(.10, -.03), (.115, 0), (.10, .03)], 24, TRS(b, (0, 90, 0)) if 1 else None))
def skids(xs, y0, y1, z=.02):
    B = Bag()
    for x in xs:
        B.add('metal2', tub([(x, y0-.05, z+.06), (x, y0, z+.01), (x, y0+.15, z), (x, y1-.2, z), (x, y1, z+.05), (x, y1+.08, z+.13)], .032, 10)); B.add('trim', box((.05, (y1-y0)*.36, .012), (x, (y0+y1)/2, z-.03), .008))
        for y in (y0*.6+y1*.4-.1, y0*.35+y1*.65): B.add('metal2', cap((x, y, z), (x*.82, y, z+.42), .026)); B.add('metal', cap((x*.93, y+.12, z+.12), (x*.80, y+.05, z+.42), .014))
    return B
def floor(B, lf, z, y0, y1, mat='liner', inset=.05):
    g = np.linspace(y0, y1, 40); w, zc, a, b, n = lf.at(g); d = z-zc; x = np.maximum(w*np.maximum(1-(np.abs(d)/np.where(d > 0, a, b))**n, 1e-4)**(1/n)-inset, .01); P = np.r_[np.c_[-x, g, 0*g+z], np.c_[x, g, 0*g+z]]; i = np.arange(39); B.add(mat, (P, np.r_[np.c_[i, i+40, i+41], np.c_[i, i+41, i+1]], np.tile([0., 0, 1], (80, 1))))
def belly(B, b, src, y0, y1, hw, z0):
    """underside: battery trays, seams, a hatch, cooling slots, a beacon"""
    if not HI: return
    n = max(int((y1-y0)/.75), 2); h = (y1-y0)/n; f = top(lambda x, y: np.min([rrect(np.abs(x), y, hw*.5+.02, y0+(i+.5)*h, hw*.46, h*.46, .06) for i in range(n)], 0), -1, z0); b.carve(f, src=src, w=.007)
    P = np.vstack([m[0] for q, m in b.items() if q in src]); 
    def zb(x, y): d = (P[:, 0]-x)**2+(P[:, 1]-y)**2+1e3*(P[:, 2] > z0); return P[d.argmin(), 2]
    for e in (-1, 1): louvre(B, (e*hw*.5, y0+.5*h, zb(e*hw*.5, y0+.5*h)-.004), hw*.30, h*.28, 6, (180, 0, 0)); B.add('metal2', box((.05, .05, .012), (e*hw*.5, y1-.5*h, zb(e*hw*.5, y1-.5*h)), .01))
    z = zb(0, y1+.12); B.add('trim', ell((0, y1+.12, z), (.07, .10, .03))); B.add('navr', ell((0, y1+.12, z-.02), (.035, .05, .03)))
def finish(name, B, D, cruise, ex=None, sk=None):
    """B: body bag, D: [(R, x, y, z, accent)], cruise tilt in degrees"""
    if HI:
        out[name+'_paint'] = B.parts(only=('paint',)); out[name+'_rest'] = B.parts(skip=('paint',)); al = Bag(); al.join(B); name == 'bus' and [al.d.update({q: al.d[q][::2] if q == 'vc' else al.d[q][1::4]}) for q in ('vc', 'vcs')]
        if sk: out[name+'_skids'] = sk.parts(); al.join(sk)
        kinds = {}; meta[name] = dict(cruise=cruise, ducts=[])
        for R, x, y, z, ac in D:
            k = (R, x > 0); 
            if k not in kinds: kinds[k] = i = len(kinds); d, r = duct(R, 1 if x > 0 else -1, ac); out['%s_d%d' % (name, i)] = d.parts(); out['%s_r%d' % (name, i)] = r.parts(); kinds[k] = (i, d, r)
            i, d, r = kinds[k]; X = TRS((x, y, z), (-cruise, 0, 0)); al.join(d, X); al.add('disc', lath([(R*.2, R*.1), (R*.975, R*.1)], 28), X); al.add('tip', lath([(R*.935, R*.108), (R*.955, R*.108)], 28), X); meta[name]['ducts'].append([i, x, y, z, R])
        out[name+'_allp'] = al.parts(only=('paint',)); out[name+'_allr'] = al.parts(skip=('paint',))
    else:
        for R, x, y, z, ac in D: B.join(duct_lo(R, 1 if x > 0 else -1, ac), TRS((x, y, z), (-cruise, 0, 0)))
        lo = Bag(); ren = dict(glass='dglass', bus_glass='dglass', seam='trim', metal='trim', metal2='trim')
        for m, L in B.d.items():
            for x in L: lo.add(ren.get(m, m), x[:3])
        out[name+'_lo'] = lo.parts()
# ================================================================ the four
def two_volume(B, tub_, can, ny, nu, cy, cu, floor_z, yr):
    """open tub with a glass canopy standing in it. returns tub parts, canopy parts"""
    b = Body(paint=tub_.mesh(ny, nu)); b.drop(can.F); c = Body(glass=can.mesh(cy, cu)); c.drop(tub_.F, ['glass'])
    if HI:
        c.carve(lambda P: tub_.F(P)-.035, 'trim', ('glass',), w=0); l = push(tub_.mesh(ny, nu), -.05); l = cut(l, lambda P: can.F(P)-.0)[1]; l = cut(cut(l, lambda P: P[:, 1]-yr[1])[0], lambda P: P[:, 1]-yr[0])[1]; B.add('liner', cut(l, lambda P: P[:, 2]-floor_z)[1]); floor(B, tub_, floor_z, *yr)
    return b, c
def sport():
    B = Bag(); t = Loft([(-2.25, .50), (-1.9, .66), (-1., .86), (0, .92), (.9, .84), (1.8, .62), (2.5, .30)], [(-2.25, .62), (-1, .54), (.5, .46), (1.6, .40), (2.5, .34)], [(-2.25, .16), (-1.2, .34), (0, .36), (1, .30), (2, .19), (2.5, .10)], [(-2.25, .16), (-1.2, .42), (0, .45), (1.2, .38), (2, .24), (2.5, .10)], 2.7, (.7, 2.), (.35, 2.4))
    c = Loft([(-2.0, .16), (-1.3, .40), (-.5, .64), (.3, .69), (1.0, .56), (1.6, .30)], [(-2.0, .70), (1.6, .55)], [(-2.0, .20), (-1.2, .46), (-.4, .60), (.2, .62), (.9, .47), (1.6, .12)], [(-2, .3), (1.6, .3)], 2.25, (.7, 2.), (.5, 2.))
    b, k = two_volume(B, t, c, *((96, 112, 72, 72) if HI else (13, 12, 9, 8)), .16, (-1.0, 1.55)); roof = lambda P: np.minimum(np.abs(P[:, 0])-.035-.10*np.clip(-P[:, 1]-.1, 0, 1), P[:, 1]+.98-.35*(P[:, 2]-.8))
    k.carve(lambda P: roof(P)-.03, 'trim', ('glass',), w=0) if HI else None; k.carve(roof, 'paint', ('trim',) if HI else ('glass',), w=.004 if HI else 0)
    b.carve(lambda P: P[:, 2]-.30-.05*np.sin(P[:, 1]*1.2)-.07*np.abs(P[:, 1])*(P[:, 1] < -1), 'dark', w=.006); b.carve(ends(1, 1.72, .40, .030), 'lightw', ('paint', 'dark'), w=.012, seam='trim'); b.carve(ends(0, -1.95, .66, .032), 'lightr', w=.012, seam='trim')
    if HI:
        b.carve(side(lambda y, z: poly(y, z, [(-.75, .36), (-.80, 1.1), (.55, 1.1), (1.05, .75), (.95, .36)], .10))); b.carve(top(lambda x, y: poly(np.abs(x), y, [(-.1, 1.75), (.42, 1.6), (.36, 2.1), (-.1, 2.25)], .05), 1, .45)); b.carve(side(lambda y, z: rrect(y, z, -1.45, .62, .13, .06, .03)))
        for e in (-1, 1): louvre(B, (e*.30, -1.72, .885), .13, .17, 6, (-13, e*10, 0)); B.add('metal2', box((.012, .09, .012), (e*.905, .02, .60), .008)); seat(B, (e*.33, -.12, .42), .23, (.16, .12, .11), (.75, .25, .1))
        person(B, (-.33, -.12, .42), 1., (.10, .12, .16), skin=0, hair=(.10, .06, .03)); person(B, (.33, -.12, .42), .95, (.72, .68, .60), skin=2, turn=-18, long=1, lap=1); B.add('vcs', box((.58, .12, .13), (0, .78, .56), .06, (-20, 0, 0)), None, (.10, .10, .11)); B.add('screen', box((.42, .004, .05), (0, .70, .66), .003, (-25, 0, 0))); B.add('vcs', box((.06, .4, .06), (0, .1, .40), .03), None, (.12, .12, .13)); B.add('metal2', cap((-.33, .52, .52), (-.33, .38, .62), .014)); B.add('trim', cap((-.42, .36, .64), (-.24, .36, .64), .016))
        for e in (-1, 1): decal(B, 'n88', 'twhite', .30, (-1.22, .60), t, e)
    belly(B, b, ('dark',), -1.35, 1.35, .62, .28)
    b.to(B); k.to(B)
    for e in (-1, 1):
        B.add('paint', wing([((e*.45, -1.85, .85), .85, .10, (0, 1, 0), (1, 0, e*-.45)), ((e*.72, -2.25, 1.42), .42, .09, (0, 1, 0), (1, 0, e*-.45))], 9 if HI else 3)); arm(B, (e*.72, -1.05, .60), (e*1.02, -1.28, .70), 1.15, .42, .17); arm(B, (e*.55, 1.32, .44), (e*.86, 1.38, .46), .75, .30, .17)
        if HI: B.add('navw', ell((e*.725, -2.40, 1.42), (.02, .06, .025))); B.add('dark', wing([((e*.7, -1.72, .30), .5, .08), ((e*.95, -1.95, .34), .3, .08)], 8))
    finish('sport', B, [(.60, -1.72, -1.28, .72, 'paint2'), (.60, 1.72, -1.28, .72, 'paint2'), (.38, -1.32, 1.38, .46, 'paint2'), (.38, 1.32, 1.38, .46, 'paint2')], 64, sk=skids((-.55, .55), -1.1, 1.1, .03) if HI else None)
def family():
    B = Bag(); t = Loft([(-2.75, .62), (-2.2, .84), (-1.2, 1.02), (.3, 1.06), (1.6, .96), (2.4, .74), (2.95, .48)], [(-2.75, .72), (0, .60), (2.95, .52)], [(-2.75, .26), (-1.5, .42), (0, .40), (1.6, .34), (2.95, .16)], [(-2.75, .26), (-1.6, .54), (0, .58), (1.6, .50), (2.95, .18)], 3.0, (.75, 2.), (.5, 2.3))
    c = Loft([(-2.25, .58), (-1.5, .83), (-.3, .95), (.9, .93), (1.8, .72), (2.45, .42)], [(-2.25, .85), (2.45, .75)], [(-2.25, .50), (-1.5, .90), (-.4, 1.06), (.6, 1.03), (1.5, .72), (2.45, .14)], [(-2.25, .3), (2.45, .3)], 2.6, (.9, 2.), (.6, 2.))
    b, k = two_volume(B, t, c, *((108, 120, 96, 96) if HI else (13, 12, 10, 12)), .20, (-1.5, 2.3)); hoop = lambda P: np.minimum(np.minimum(np.abs(P[:, 1]+.42+.22*(P[:, 2]-1.2))-.055, P[:, 1]+1.62-.42*(P[:, 2]-1.)), np.maximum(np.abs(np.abs(P[:, 0])-.30)-.04, np.maximum(P[:, 1]-.0, .9-P[:, 2])))
    if HI: k.carve(lambda P: hoop(P)-.022, 'trim', ('glass',), w=0); k['paint'] = push(cut(c.mesh(96, 96), hoop)[0], .012); k.drop(t.F, ['paint'])
    else: k.carve(hoop, 'paint', ('glass',), w=0)
    b.carve(lambda P: P[:, 2]-.27-.04*np.abs(P[:, 1]), 'dark'); b.carve(ends(1, 2.12, .56, .034), 'lightw', w=.013, seam='trim'); b.carve(ends(0, -2.45, .76, .036), 'lightr', w=.013, seam='trim')
    if HI:
        b.carve(side(lambda y, z: poly(y, z, [(-.36, .30), (-.36, 1.3), (1.3, 1.3), (1.75, .9), (1.45, .30)], .12))); b.carve(side(lambda y, z: poly(y, z, [(-.42, .30), (-.42, 1.3), (-1.62, 1.3), (-1.55, .75), (-1.2, .30)], .12))); b.carve(top(lambda x, y: rrect(x, y, 0, 2.55, .42, .2, .12), 1, .56)); b.carve(side(lambda y, z: rrect(y, z, -1.95, .78, .13, .07, .03)));
        for e in (-1, 1): B.add('metal2', box((.012, .10, .013), (e*1.055, -.12, .73), .008)); B.add('metal2', box((.012, .10, .013), (e*1.045, -.62, .73), .008)); louvre(B, (e*.40, -2.38, 1.045), .16, .16, 6, (-14, e*8, 0)); decal(B, 'reg1', 'tdark', .11, (-1.98, .60), t, e); decal(B, 'nostep', 'tdark', .035, (2.0, .72), t, e)
        cr = (.62, .56, .48)
        for x in (-.44, .44): seat(B, (x, .72, .58), .26, cr, (.30, .22, .15))
        for x in (-.58, 0, .58): seat(B, (x, -.52, .62), .25, cr, (.30, .22, .15))
        person(B, (-.44, .72, .58), 1.02, (.22, .33, .42), skin=1, hair=(.05, .04, .04), turn=12); person(B, (.44, .72, .58), .97, (.86, .80, .70), skin=3, long=1, turn=-28, hair=(.16, .09, .05)); person(B, (-.58, -.52, .64), .74, (.82, .55, .16), skin=1, turn=-10, lap=1); person(B, (0, -.52, .64), .70, (.35, .55, .50), skin=3, long=1, turn=-50, hair=(.10, .06, .04)); person(B, (.58, -.52, .64), .78, (.78, .28, .18), skin=1, turn=-72, wave=1)
        B.add('vcs', box((.80, .16, .11), (0, 1.55, .72), .07, (-18, 0, 0)), None, (.70, .66, .60)); B.add('screen', box((.55, .004, .055), (0, 1.40, .84), .003, (-22, 0, 0))); B.add('trim', cap((-.56, 1.22, .86), (-.32, 1.22, .86), .016)); B.add('vcs', box((.10, .35, .10), (0, .80, .52), .04), None, (.70, .66, .60))
    belly(B, b, ('dark',), -1.6, 1.7, .72, .22)
    b.to(B); k.to(B)
    for e in (-1, 1):
        arm(B, (e*.80, 1.75, .56), (e*1.18, 1.92, .72), .85, .34, .18); arm(B, (e*.85, -1.85, .84), (e*1.22, -2.05, 1.06), 1.0, .40, .18); B.add('paint', wing([((e*.55, -2.35, .95), .75, .10, (0, 1, 0), (1, 0, -.3*e)), ((e*.70, -2.75, 1.60), .40, .09, (0, 1, 0), (1, 0, -.3*e))], 9 if HI else 3)); HI and B.add('navw', ell((e*.705, -2.90, 1.60), (.02, .06, .03)))
    finish('family', B, [(.60, -1.86, 1.92, .72, 'paint2'), (.60, 1.86, 1.92, .72, 'paint2'), (.72, -2.02, -2.05, 1.06, 'paint2'), (.72, 2.02, -2.05, 1.06, 'paint2')], 56, sk=skids((-.68, .68), -1.2, 1.3, .03) if HI else None)
def onebox(B, lf, ny, nu, wins, f0, f1, fz, yr, glass='glass', roofl='liner2'):
    b = Body(paint=lf.mesh(ny, nu))
    if HI:
        l = push(lf.mesh(ny, nu), -.06)
        for f in wins: l = cut(l, lambda P, f=f: f(P)+.01)[1]
        l = cut(cut(cut(l, lambda P: P[:, 2]-fz)[1], lambda P: P[:, 1]-yr[1])[0], lambda P: P[:, 1]-yr[0])[1]; B.add(roofl, l); floor(B, lf, fz, *yr); 
        w, zc, a, bb, n = lf.at(np.array([yr[0]])); r = lath([(1e-3, 0), (min(w[0], a[0])*.95, 0)], 4); B.add(roofl, box((w[0]*.93, .02, (zc[0]+a[0]-fz)*.47), (0, yr[0], (zc[0]+a[0]+fz)/2), .02))
    for f in wins:
        if HI: b.carve(lambda P, f=f: f(P)-.035, 'trim', ('paint',), w=0)
        b.carve(f, glass, ('trim',) if HI else ('paint',), w=0, inset=.004 if HI else 0)
    return b
def taxi():
    B = Bag(); t = Loft([(-3.05, .55), (-2.3, .88), (-1.2, 1.05), (.6, 1.08), (1.8, 1.0), (2.6, .80), (3.15, .55)], [(-3.05, 1.12), (-1.5, .98), (.5, .92), (2, .80), (3.15, .62)], [(-3.05, .45), (-2, .86), (-.8, 1.02), (.5, 1.03), (1.5, .92), (2.4, .56), (3.15, .20)], [(-3.05, .30), (-2, .72), (-.8, .92), (.8, .92), (2, .74), (3.15, .28)], 3.3, (.9, 2.), (.6, 2.3))
    vis = side(lambda y, z: poly(y, z, [(1.62, .98), (3.6, .74), (3.6, 2.6), (1.05, 2.6), (1.22, 1.62)], .06)); dw = side(lambda y, z: rrect(y, z, .16, 1.32, .60, .34, .10)); qw = side(lambda y, z: poly(y, z, [(-.66, .98), (-.66, 1.66), (-1.55, 1.60), (-1.95, 1.12), (-1.85, .98)], .10)); fw = side(lambda y, z: poly(y, z, [(1.02, .98), (1.46, .98), (1.12, 1.60), (1.02, 1.64)], .06)); wins = [vis, dw, qw, fw]
    b = onebox(B, t, *((120, 128) if HI else (14, 16)), wins if HI else [vis, side(lambda y, z: poly(y, z, [(-1.9, 1.), (-1.6, 1.62), (1.1, 1.62), (1.45, 1.)]))], 0, 0, .28, (-1.9, 2.55))
    b.carve(lambda P: P[:, 2]-.36-.05*P[:, 1]*(P[:, 1] < 0)*-1, 'yellow', w=.005); b.carve(ends(1, 2.35, .60, .036), 'lightw', ('paint', 'yellow'), w=.013, seam='trim'); b.carve(ends(0, -2.80, 1.18, .038), 'lightr', w=.013, seam='trim')
    if HI:
        b.carve(side(lambda y, z: rrect(y, z, .16, .95, .74, .80, .12)), src=('paint', 'yellow')); b.carve(lambda P: np.maximum(np.abs(P[:, 2]-.90)-.014, np.abs(P[:, 1]+1.55)-.80), 'metal2', w=.006); b.carve(side(lambda y, z: np.maximum(np.abs((y-z*.6) % .34-.17)-.085, np.maximum(np.abs(z-.74)-.055, np.abs(y+1.55)-.72))), 'black', w=0); b.carve(top(lambda x, y: rrect(x, y, 0, -1.55, .38, .42, .08), 1, 1.4)); b.carve(side(lambda y, z: rrect(y, z, -2.35, 1.35, .14, .09, .03)))
        for e in (-1, 1):
            decal(B, 'n417', 'tdark', .27, (1.40, .62), t, e); decal(B, 'taxi', 'tdark', .15, (-1.62, .56), t, e); decal(B, 'reg2', 'tdark', .07, (-2.35, .98), t, e); B.add('metal2', box((.014, .015, .13), (e*1.085, .76, .86), .008)); B.add('metal2', box((.02, .72, .014), (e*1.05, .16, .145), .01))
            for y in (-.2, -1.05): seat(B, (e*.46, y, .66), .26, (.22, .24, .27), (.95, .70, .08))
            seat(B, (e*.46, 1.05, .64), .25, (.22, .24, .27), (.95, .70, .08))
        person(B, (.46, 1.05, .64), 1., (.80, .80, .78), skin=4, turn=-15, lap=1); person(B, (-.46, -.2, .66), 1., (.14, .16, .22), skin=2, turn=20); person(B, (.46, -.2, .66), .94, (.55, .22, .18), skin=0, long=1, turn=-40, hair=(.30, .17, .08)); person(B, (-.46, -1.05, .66), .98, (.40, .46, .40), skin=3, lap=1); B.add('vcs', box((.78, .14, .12), (0, 1.92, .74), .07, (-18, 0, 0)), None, (.13, .14, .15)); B.add('screen', box((.5, .004, .06), (0, 1.79, .87), .003, (-22, 0, 0)))
        for y in np.linspace(-1.6, 1., 5): B.add('lamp', box((.22, .02, .006), (0, y, 1.835), .004))
        B.add('yellow', box((.42, .13, .085), (0, .72, 2.03), .04)); P, I = T['taxi_P'], T['taxi_I']
        for e in (-1, 1): Q = np.c_[-e*P[:, 0]*.095, 0*P[:, 0]+.72+e*.1325, 2.035+P[:, 1]*.095]; B.add('tdark', (Q, I if e < 0 else I[:, ::-1], np.tile([0., e, 0], (len(P), 1))))
        louvre(B, (0, -2.35, 1.90), .24, .20, 7, (-16, 0, 0))
    belly(B, b, ('yellow',), -1.8, 1.9, .74, .25); b.to(B); hz = 1.86
    B.add('paint', wing([((x, .05 if abs(x) < .5 else .0, hz+(.10 if abs(x) < .8 else .16)), c, tt) for x, c, tt in ((-1.46, .46, .20), (-1.2, .55, .19), (-.7, 1.05, .16), (0, 1.25, .15), (.7, 1.05, .16), (1.2, .55, .19), (1.46, .46, .20))], 10 if HI else 3))
    for e in (-1, 1):
        if HI: B.add('metal', cap((e*1.40, 0, hz+.16), (e*1.52, 0, hz+.16), .06))
        arm(B, (e*.55, -2.45, 1.30), (e*.90, -2.72, 1.44), .75, .34, .18); B.add('yellow' if HI else 'yellow', wing([((e*.35, -2.45, 1.55), .85, .10, (0, 1, 0), (1, 0, -.15*e)), ((e*.42, -2.95, 2.35), .45, .09, (0, 1, 0), (1, 0, -.15*e))], 9 if HI else 3)); HI and B.add('navw', ell((e*.425, -3.13, 2.35), (.022, .07, .03)))
    finish('taxi', B, [(.86, -2.42, 0, hz+.16, 'yellow'), (.86, 2.42, 0, hz+.16, 'yellow'), (.50, -1.46, -2.72, 1.44, 'yellow'), (.50, 1.46, -2.72, 1.44, 'yellow')], 52, sk=skids((-.72, .72), -1.4, 1.4, .02) if HI else None)
def bus():
    B = Bag(); t = Loft([(-7.0, .80), (-5.6, 1.25), (-3.5, 1.46), (3.5, 1.46), (5.4, 1.36), (6.5, 1.10), (7.1, .85)], [(-7.0, 1.75), (-5, 1.45), (-3, 1.36), (4, 1.36), (7.1, 1.05)], [(-7.0, .60), (-5.4, 1.16), (-3.5, 1.32), (4, 1.32), (5.6, 1.12), (6.6, .72), (7.1, .42)], [(-7.0, .40), (-5.2, 1.15), (-3.5, 1.32), (4.5, 1.32), (6, 1.02), (7.1, .52)], 3.7, (1.2, 2.1), (.9, 2.3), sm=.3)
    vis = side(lambda y, z: poly(y, z, [(5.55, 1.18), (7.6, .92), (7.6, 3.2), (4.75, 3.2), (4.95, 2.30)], .10)); yc = np.arange(9)*-1.06+3.55; row = side(lambda y, z: np.min([rrect(y, z, q, 1.72, .43, .42, .15) for q in yc], 0)); dw = side(lambda y, z: rrect(y, z, 4.52, 1.58, .27, .60, .12)); rf = top(lambda x, y: np.min([rrect(x, y, 0, q, .42, .62, .14) for q in (2.9, 1.1, -.7, -2.5)], 0), 1, 2.4)
    if HI: b = onebox(B, t, 230, 140, [vis, row, dw, rf], 0, 0, .55, (-5.5, 6.2), 'bus_glass')
    else: b = Body(paint=t.mesh(14, 16)); b.carve(vis, 'dglass', w=0); b.carve(side(lambda y, z: poly(y, z, [(-5.4, 1.3), (-5.4, 2.14), (4.6, 2.14), (5.1, 1.3)])), 'dglass', w=0)
    wave = lambda P: P[:, 2]-.78-.20*np.sin(P[:, 1]*.32+.5)-.03*np.maximum(-P[:, 1]-3, 0)**2; b.carve(wave, 'paint2'); b.carve(ends(1, 6.0, .84, .045), 'lightw', ('paint', 'paint2'), w=.02, seam='trim'); b.carve(ends(0, -6.65, 1.80, .045), 'lightr', w=.02, seam='trim')
    if HI:
        b.carve(lambda P: wave(P)+.10 if 1 else 0, 'dark', ('paint2',), w=.004); b.carve(side(lambda y, z: rrect(y, z, 4.52, 1.28, .37, 1.0, .12)), src=('paint', 'paint2', 'dark')); b.carve(lambda P: np.min(np.abs(P[:, 1, None]-np.array([5.35, 1.95, -1.23, -4.41, -5.75])), 1)-.0001, src=('paint', 'paint2', 'dark'), w=.005)
        b.carve(top(lambda x, y: np.min([rrect(np.abs(x), y, .85, q, .18, .30, .05) for q in (3.4, -.1, -3.6)], 0), 1, 2.1)); b.carve(side(lambda y, z: np.min([rrect(y, z, q, .52, .34, .16, .05) for q in (2.3, -.5, -1.4, -5.)], 0)), src=('paint2', 'dark'))
        for e in (-1, 1):
            decal(B, 'line', 'tdark', .26, (-5.75, 1.42), t, e, .55); decal(B, 'n88', 'twhite', .30, (5.25, .62), t, e); decal(B, 'exit', 'tdark', .07, (4.52, 2.33), t, e); decal(B, 'reg3', 'tdark', .10, (-6.0, 1.16), t, e); B.add('metal2', box((.018, .02, .18), (e*1.45, 4.22, 1.15), .01)); louvre(B, (e*.45, -5.2, 2.625), .28, .35, 9, (-4, e*3, 0))
            for y in yc+.05:
                for x in (.46, .98): seat(B, (e*x, y, .98), .22, (.16, .25, .28), (.90, .55, .15), 1)
            for z in (1.0,): B.add('lamp', box((.03, 4.6, .012), (e*.62, -.6, 2.52), .008))
        r = np.random.default_rng(4); sh = [(.7, .7, .68), (.16, .2, .3), (.5, .2, .16), (.25, .36, .3), (.75, .6, .3), (.1, .1, .12), (.4, .45, .55)]
        for i, y in enumerate(yc+.05):
            for x in (-.98, -.46, .46, .98):
                if r.random() < (.95 if abs(x) > .6 else .45): person(B, (x, y, .98), r.uniform(.9, 1.03), sh[r.integers(7)], skin=int(r.integers(5)), long=int(r.random() < .45), turn=-np.sign(x)*r.uniform(0, 65) if abs(x) > .6 else r.uniform(-25, 25), lap=int(r.random() < .5), hair=[(.06, .04, .03), (.2, .11, .05), (.5, .48, .45), (.1, .07, .05)][r.integers(4)])
        seat(B, (-.4, 5.1, .95), .25); person(B, (-.4, 5.1, .95), 1., (.12, .2, .3), skin=2); B.add('vcs', box((.95, .2, .16), (0, 5.95, 1.10), .08, (-15, 0, 0)), None, (.13, .14, .15)); B.add('screen', box((.6, .004, .08), (0, 5.76, 1.27), .003, (-20, 0, 0)))
    belly(B, b, ('dark',), -4.6, 4.9, 1.05, .4); b.to(B); D = []
    for y, R in ((3.9, .92), (-.45, .92), (-4.6, 1.0)):
        for e in (-1, 1): D.append((R, e*2.78, y, .72, 'paint2')); arm(B, (e*1.25, y, .66), (e*(1.70), y, .72), 1.7, .62, .17)
    for e in (-1, 1):
        B.add('paint2', wing([((e*.75, -5.7, 2.2), 1.7, .10, (0, 1, 0), (1, 0, -.35*e)), ((e*1.25, -6.7, 3.75), .85, .09, (0, 1, 0), (1, 0, -.35*e))], 9 if HI else 3)); HI and B.add('navw', ell((e*1.255, -7.1, 3.75), (.03, .1, .04)))
    finish('bus', B, D, 50, sk=skids((-1.0, 1.0), -3.4, 3.6, .02) if HI else None)
out, meta = {}, {}
for HI in (1, 0):
    for f in (sport, family, taxi, bus): f()
if __name__ == '__main__':
    save_asset(HERE+'/flyers.npz', out); json.dump(meta, open(HERE+'/meta.json', 'w')); print({k: sum(len(q['I']) for q in v) for k, v in out.items()}); print(sorted({q['mat'] for v in out.values() for q in v})); print('bad', [k for k, v in out.items() for q in v if not (np.isfinite(q['P']).all() and np.isfinite(q['N']).all())])
