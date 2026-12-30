"""python3 build.py [names]: everybody in the city. then: python3 decim.py [names]"""
from bake import *
FIG = {}
def fig(fn): FIG[fn.__name__] = fn; return fn
CREW = dict(cell=.012, shoes='boot', hat='helmet_w', detail=.35)
BOOT = dict(upper=(.30, .20, .12), sole=(.10, .10, .10)); BOOTK = dict(upper=(.10, .10, .105), sole=(.16, .16, .15))
R_, L_ = 'R', 'L'
# ------------------------------------------------------------------ site crew
@fig
def crew_tablet(n):
    B = f.Body(H=1.67, fem=.9, wt=.98, seed=1, face=dict(wide=1.03, nose=.8, eye=.8)); q = weightleg(B.stand(sp=A(9, 0, 0), hd=A(17, -3, 4)), B, 'L'); c = A(-.02, .34, 1.10)
    hand(q, 'L', (-.135, .255, 1.055), (.62, .62, .1), (.1, .2, 1), .22, .1, (-.5, -.7, -.7)); hand(q, 'R', (.165, .270, 1.195), (-.75, .52, -.22), (-.1, .2, -1), .55, .05, (.8, -.6, -.5), index=.8)
    gs = [trousers(B, 'work_graphite', ('shank', .97), ease=.020, cell=.019), shirt(B, 'knit_navy', ('farm', .97), ease=.020, hem=-.03, cell=.019, thick=.012), vest(B, 'hv_orange', ease=.030, hem=-.10, cell=.021, thick=.026)]
    make(n, B, gs, q, lambda B, c_: hivis(B, c_[2])+front(c_[2], B, 'hv_orange')+workpants(B, c_[0])+pockets(c_[2], B, 'hv_orange', z=B.J['pelvis'][2]-.06, h=.12)+[Collar(B, c_[1], 'rib', 'knit_navy')], tone='tan', hair='long', shoecol=BOOT, props=tablet(B, 'L', c, (.18, .86, .22), (-.05, -.35, 1), (.095, .135, .0045)), info=dict(tablet=c), **CREW)
@fig
def crew_point(n):
    B = f.Body(H=1.85, wt=1.07, seed=2, face=dict(wide=1.05, nosew=1.35, lips=1.3)); q = weightleg(B.stand(rp=A(0, 0, -14), sp=A(-2, -2, -12), hd=A(-6, 0, -14)), B, 'L'); q['uR'] = A(.01, .02, .025); S = A(.19, .04, 1.52); d = unit(A(.50, .86, .16)); hand(q, 'R', S+d*.545, d, (-.6, .1, -.8), .85, .02, (.4, -.2, -1), index=1.); hip(q, B, 'L')
    gs = [trousers(B, 'work_navy', ('shank', .97), ease=.024, cell=.02), shirt(B, 'hv_yellow', ('farm', .97), ease=.030, hem=-.12, cell=.02, thick=.022, stretch=(.05, .07))]
    make(n, B, gs, q, lambda B, c: hivis(B, c[1], sleeves=True)+front(c[1], B, 'hv_navy', .05)+workpants(B, c[0])+pockets(c[1], B, 'hv_yellow', z=B.J['pelvis'][2]-.09)+[Collar(B, c[1], 'stand', 'hv_navy', h=.045, gap=6)]+[limbband(c[1], B, 'farm'+s, .92, .035, 'hv_navy') for s in 'RL'], tone='deep', hair='crop', shoecol=BOOTK, info=dict(point=d), **{**CREW, 'hat': 'helmet_y'})
@fig
def crew_panel(n):
    B = f.Body(H=1.77, wt=1.10, belly=.55, seed=3, face=dict(nose=1.15, nosew=1.1)); q = B.stand(rp=A(4, 0, 0), sp=A(15, 0, 0), hd=A(8, 0, 9), root=B.J['pelvis']+A(0, -.05, -.025)); q['fR'] = B.J['footR']+A(.03, -.24, 0); q['fL'] = B.J['footL']+A(-.02, .10, 0); q['tR'] = A(-22., 0, 0); q['kR'] = A(.25, 1, 0)
    for s, m in (('R', 1), ('L', -1)): hand(q, s, (m*.27, .375, 1.085), (-m*.10, .86, -.10), (0, -.1, -1), .34, .06, (m*.8, -.6, -.6))
    gs = [trousers(B, 'work_brown', ('shank', .97), ease=.024, cell=.02), shirt(B, 'check_red', ('farm', .80), ease=.028, hem=-.05, cell=.02, thick=.012), vest(B, 'hv_yellow', ease=.034, hem=-.10, cell=.022, thick=.028, cutx=[openfront(B, .010, .045)])]
    make(n, B, gs, q, lambda B, c: hivis(B, c[2])+workpants(B, c[0])+[Collar(B, c[1], 'shirt', 'check_red', gap=9)]+front(c[1], B, 'check_red', .03, None)+[limbband(c[1], B, 'farm'+s, .76, .055, 'check_red', off=.005) for s in 'RL'], tone='fair', hair='short', haircol='grey', beard='grey', shoecol=BOOT, info=dict(edge=(0, .47, 1.05)), **CREW)
@fig
def crew_talk(n):
    B = f.Body(H=1.70, fem=1, wt=1.03, seed=4, face=dict(nose=1.1, lips=1.1)); q = weightleg(B.stand(hd=A(2, -4, 12), sp=A(0, 0, 6)), B, 'R'); hip(q, B, 'R'); hand(q, 'L', (-.27, .33, 1.13), (-.25, .85, .30), (.55, .1, .8), .22, .35, (-.5, -.8, -.6))
    gs = [trousers(B, 'work_sand', ('shank', .97), ease=.020, cell=.019), shirt(B, 'cotton_white', ('farm', .5), ease=.018, hem=-.02, cell=.02, thick=.010), shirt(B, 'hv_orange', ('farm', .95), ease=.032, hem=-.12, cell=.02, thick=.024, stretch=(.05, .07), cutx=[openfront(B, .03, .035)])]
    make(n, B, gs, q, lambda B, c: hivis(B, c[2], sleeves=True)+workpants(B, c[0])+pockets(c[2], B, 'hv_orange', z=B.J['pelvis'][2]-.09)+[Collar(B, c[2], 'stand', 'hv_navy', h=.04, gap=16), Collar(B, c[1], 'rib', 'cotton_white')], tone='olive', hair='long', shoecol=BOOTK, **CREW)
# ------------------------------------------------------------------ plaza
MID = dict(cell=.013, headcell=.0055, detail=.5)
@fig
def walk_woman(n):
    B = f.Body(H=1.71, fem=1, wt=.96, seed=5, face=dict(nosew=1.2, lips=1.25)); p, sp = walk(B, 26, 1.22, arm=19, look=4)
    gs = [trousers(B, 'cotton_ecru', ('shank', .93), ease=.030, cell=.021), shirt(B, 'knit_black', ('farm', .4), ease=.012, hem=-.0, cell=.021, thick=.008), frock(B, 'wool_camel', hem=-.10, flare=.235, waist=.150, ease=.026, sleeves=('farm', .97), cell=.021, thick=.022, stretch=(.03, .03), cutx=[openfront(B, .028, .075, hem=.05)], bend=6e-4)]
    make(n, B, gs, p, lambda B, c: [*lapels(c[2], B, 'wool_camel'), Collar(B, c[2], 'shirt', 'wool_camel', gap=22, h=.026, fall=.05), Collar(B, c[1], 'rib', 'knit_black', h=.05)]+pockets(c[2], B, 'wool_camel', h=.14), tone='dark', hair='afro', loop=26, speed=sp, wind=lambda P, s: np.tile(A(0, -sp, 0), (len(P), 1)), shoes='leather', shoecol=dict(upper=(.75, .72, .66), sole=(.80, .78, .73)), **MID)
def backpack(B, mat='pack'):
    J, k = B.J, B.k; c = J['chest']; y = -.185*k; Q = np.array([t.cone((-.085, y, c[2]-.05), (-.085, y, c[2]+.17), .058, .050, .03), t.cone((.085, y, c[2]-.05), (.085, y, c[2]+.17), .058, .050, .03), t.cone((-.06, y-.045, c[2]-.05), (.06, y-.045, c[2]-.05), .045, .045, .015), t.cone((-.06, y-.045, c[2]+.01), (.06, y-.045, c[2]+.01), .042, .042, .015)]); P, F = f.nets(Q, .012, relax=5); out = [dict(mat=mat, P=P, T=f.tris(P, F), bone='chest')]
    for m in (1, -1): pts = np.array([(m*.075, -.13, .20), (m*.080, -.075, .262), (m*.088, .0, .268), (m*.094, .085, .225), (m*.098, .128, .13), (m*.125, .100, .03), (m*.150, -.02, -.02), (m*.12, -.135, -.03)])*k+c; p, q, _ = tube(smooth(pts), .013, 8); v = p; out.append(dict(mat=mat, P=v, T=q, bone='chest'))
    return out
def smooth(p, n=6): from scipy.interpolate import CubicSpline; u = np.linspace(0, 1, len(p)); return CubicSpline(u, p)(np.linspace(0, 1, len(p)*n))
@fig
def walk_man(n):
    B = f.Body(H=1.78, wt=1.0, seed=6, face=dict(wide=1.04, nose=.85, eye=.75)); p, sp = walk(B, 26, 1.28, arm=20, look=-5)
    gs = [trousers(B, 'denim', ('shank', .96), ease=.019, cell=.02), shirt(B, 'nylon_teal', ('farm', .96), ease=.030, hem=-.07, cell=.02, thick=.02, stretch=(.06, .08))]
    make(n, B, gs, p, lambda B, c: front(c[1], B, 'nylon_teal', .03)+pockets(c[1], B, 'nylon_teal', h=.12, flap=False)+[Collar(B, c[1], 'hood', 'nylon_teal'), *[limbband(c[1], B, 'farm'+s, .92, .04, 'knit_black') for s in 'RL']], tone='tan', hair='short', loop=26, speed=sp, wind=lambda P, s: np.tile(A(0, -sp, 0), (len(P), 1)), shoecol=dict(upper=(.86, .85, .82), sole=(.93, .92, .90)), props=backpack(B), **MID)
@fig
def walk_elder(n):
    B = f.Body(H=1.62, fem=1, wt=1.06, seed=7, face=dict(nose=1.1)); p, sp = walk(B, 26, 1.02, arm=15, lean=5, look=8)
    gs = [frock(B, 'linen_red', hem=-.12, flare=.27, waist=.135, ease=.014, sleeves=('uarm', .8), cell=.020, stretch=(.06, .02)), shirt(B, 'knit_oat', ('farm', .93), ease=.028, hem=-.06, cell=.021, thick=.022, cutx=[openfront(B, .022, .05)])]
    make(n, B, gs, p, lambda B, c: [Collar(B, c[1], 'rib', 'knit_oat', h=.06, gap=20), *edge_band(c[1], lambda P: (np.abs(P[:, 0]) < .09) & (P[:, 1] > .02) & (P[:, 2] < B.J['neck'][2]-.03) & (P[:, 2] > B.J['pelvis'][2]-.055), .024, 'knit_oat', .005, lambda q: np.stack([np.sign(q[:, 0]), 0*q[:, 0], 0*q[:, 0]], 1))]+pockets(c[1], B, 'knit_oat', h=.11, flap=False), tone='pale', hair='bob', haircol='grey', loop=26, speed=sp, wind=lambda P, s: np.tile(A(0, -sp, 0), (len(P), 1)), shoes='leather', shoecol=dict(upper=(.28, .16, .10), sole=(.22, .15, .10)), **MID)
@fig
def talk_a(n):
    B = f.Body(H=1.83, wt=1.02, seed=8, face=dict(nosew=1.3, lips=1.3)); q = weightleg(B.stand(sp=A(3, 0, 5), hd=A(6, 3, 6)), B, 'L', .025); hand(q, 'R', (.25, .37, 1.20), (-.25, .80, .35), (-.6, .1, .75), .18, .4, (.6, -.8, -.6)); hand(q, 'L', (-.22, .33, 1.10), (.30, .85, .10), (.75, .1, .55), .25, .3, (-.6, -.8, -.6))
    gs = [trousers(B, 'cotton_olive', ('shank', .96), ease=.022, cell=.02), shirt(B, 'cotton_white', ('farm', .55), ease=.028, hem=-.085, cell=.019, thick=.018, stretch=(.05, .07))]
    make(n, B, gs, q, lambda B, c: front(c[1], B, 'cotton_white', .032, None)+[Collar(B, c[1], 'shirt', 'cotton_white', gap=8), *[limbband(c[1], B, 'farm'+s, .50, .05, 'cotton_white', off=.005) for s in 'RL']]+pockets(c[1], B, 'cotton_white', z=B.J['chest'][2]+.05, x=(.045, .13), h=.10)[:1], tone='deep', hair='short', beard='black', shoes='leather', shoecol=dict(upper=(.36, .22, .13), sole=(.75, .72, .66)), **MID)
def cup(B, c): p, q, _ = lathe(np.array([(.0001, 0), (.028, 0), (.036, .095), (.0375, .098), (.0375, .108), (.034, .112), (.0001, .112)]), 24)[:3]; return [dict(mat='cup', P=p, T=q, world=f.rigid(A(*c), np.eye(3)))]
@fig
def talk_b(n):
    B = f.Body(H=1.69, fem=1, wt=.97, seed=9, face=dict(nose=.95)); q = weightleg(B.stand(sp=A(1, 0, -5), hd=A(-7, -6, -6)), B, 'R'); hand(q, 'R', (.205, .285, 1.12), (-.45, .85, .05), (-.8, -.4, 0), .62, .0, (.6, -.8, -.7)); hand(q, 'L', (-.02, .205, 1.005), (.85, .30, .05), (0, -1, .1), .25, .05, (-.8, -.6, -.6))
    gs = [trousers(B, 'linen_navy', ('shank', .95), ease=.036, cell=.021, stretch=(.05, .05)), shirt(B, 'knit_yellow', ('farm', .93), ease=.032, hem=-.05, cell=.02, thick=.018, stretch=(.05, .09))]
    make(n, B, gs, q, lambda B, c: [Collar(B, c[1], 'rib', 'knit_yellow', h=.07), band(c[1], (0, 0, B.J['pelvis'][2]-.03), (0, 0, 1), (0, 1, 0), 0, 360, .035, 'knit_yellow', off=.004), *[limbband(c[1], B, 'farm'+s, .88, .045, 'knit_yellow', off=.004) for s in 'RL']], tone='olive', hair='long', haircol='brown', props=cup(B, (.135, .345, 1.065)), shoecol=dict(upper=(.88, .87, .85), sole=(.92, .91, .88)), **MID)
@fig
def talk_c(n):
    B = f.Body(H=1.74, wt=1.08, belly=.5, seed=10, face=dict(nose=1.1, eye=.8)); q = weightleg(B.stand(sp=A(-1, 0, 8), hd=A(3, 4, 10)), B, 'R', .02); side(q, B, 'L', .03, .06); hip(q, B, 'R')
    gs = [trousers(B, 'wool_grey', ('shank', .96), ease=.022, cell=.02), shirt(B, 'cotton_blue', ('farm', .97), ease=.016, hem=-.03, cell=.02, thick=.008), shirt(B, 'wool_ink', ('farm', .93), ease=.030, hem=-.12, cell=.019, thick=.022, stretch=(.03, .05), bend=8e-4, cutx=[openfront(B, .022, .075)])]
    make(n, B, gs, q, lambda B, c: [*lapels(c[2], B, 'wool_ink'), Collar(B, c[2], 'shirt', 'wool_ink', gap=26, h=.024, fall=.045), Collar(B, c[1], 'shirt', 'cotton_blue', gap=8, h=.036), *front(c[1], B, 'cotton_blue', .03, None)]+pockets(c[2], B, 'wool_ink', h=.12), tone='brown', hair='fringe', haircol='grey', beard='grey', shoes='leather', shoecol=dict(upper=(.14, .09, .07), sole=(.10, .08, .07)), **MID)
@fig
def bench_man(n):
    B = f.Body(H=1.79, wt=1.0, seed=11); q = sit(B, .45, lean=-10, reach=.50, spread=.20, sp=(24, 0, 0), hd=(-12, 0, -24), foot=.0); q['fL'] = q['fL']+A(0, -.13, 0)
    hand(q, 'R', (.115, .47, .66), (-.55, .62, -.40), (-.5, -.2, -.8), .45, .1, (.9, -.5, -.2)); hand(q, 'L', (-.10, .45, .66), (.60, .60, -.42), (.5, -.2, -.8), .40, .1, (-.9, -.5, -.2))
    gs = [trousers(B, 'cotton_sand', ('shank', .95), ease=.022, cell=.02), shirt(B, 'knit_rust', ('farm', .95), ease=.026, hem=-.04, cell=.019, thick=.018, stretch=(.05, .08))]
    make(n, B, gs, q, lambda B, c: [Collar(B, c[1], 'rib', 'knit_rust', h=.055), *[limbband(c[1], B, 'farm'+s, .90, .045, 'knit_rust', off=.004) for s in 'RL']], tone='fair', hair='short', haircol='red', beard='red', solid=seatpad(), info=dict(seat=(0, 0, .45)), shoecol=dict(upper=(.20, .30, .34), sole=(.92, .91, .88)), **MID)
@fig
def child(n):
    B = f.Body(H=1.16, child=1, fem=1, seed=12); q = B.stand(sp=A(-3, 4, -4), hd=A(-24, 5, -30)); q['uR'] = A(.0, 0, .025); hand(q, 'R', (.255, .06, 1.02), (.45, .05, .9), (.2, 1, 0), .35, .05, (.8, -.6, -.4)); side(q, B, 'L', .05, .09); q['fL'] = B.J['footL']+A(-.02, .07, 0); q['tL'] = A(14., 0, 0)
    gs = [shirt(B, 'stripe', ('farm', .5), ease=.018, hem=-.02, cell=.0165, thick=.007), frock(B, 'cord_teal', hem=-.02, flare=.255, waist=.142, ease=.016, cell=.0165, thick=.016, neck=.092, arm=.080, stretch=(.05, .02), bend=5e-4)]
    make(n, B, gs, q, lambda B, c: pockets(c[1], B, 'cord_teal', z=B.J['pelvis'][2]-.07, x=(.05, .17), h=.12, flap=False)+[Collar(B, c[0], 'rib', 'stripe', h=.05)], tone='brown', hair='bunches', eyesub=1, info=dict(hand=(.31, .07, 1.12)), shoecol=dict(upper=(.80, .25, .18), sole=(.92, .91, .88)), **{**MID, 'cell': .0115})
# ------------------------------------------------------------------ the colleague in the studio
@fig
def colleague(n):
    B = f.Body(H=1.75, fem=1, wt=.93, neck=1.05, seed=13, face=dict(nose=.95, nosew=1.22, lips=1.3, wide=.97, eye=1.0, slant=6, smile=.6)); q = weightleg(B.stand(rp=A(0, 0, 0), sp=A(3, 0, -4), hd=A(4, 3, -12)), B, 'R', .03)
    S = A(.17, .02, 1.42); d = unit(A(.20, .93, -.10)); hand(q, 'R', S+d*.475, d+A(-.05, 0, .10), (-.75, .05, -.65), .62, .05, (.75, -.25, -.9), index=.93)
    hand(q, 'L', (-.285, .285, 1.043), (.10, 1, -.16), (0, -.1, -1), .13, .35, (-.8, -.7, -.3))
    gs = [frock(B, 'silk_saffron', hem=-.20, flare=.285, waist=.112, ease=.0125, sleeves=('farm', .30), cell=.0105, neck=.074, stretch=(.065, .06), bend=1.2e-4, bulge=.95)]
    zt = B.J['lumbar'][2]+.065*B.k
    make(n, B, gs, q, lambda B, c: [band(c[0], (0, 0, zt), (0, 0, 1), (0, 1, 0), 0, 360, .040, 'silk_belt', off=.0045, n=180, k=5), *[limbband(c[0], B, 'farm'+s, .27, .020, 'silk_saffron', off=.002) for s in 'RL']], tone='deep', hair='studio', cell=.0052, headcell=.0018, near=True, shoecell=.0045, detail=1., sub=20, warm=(1.3, 1.7), shoes='flat', shoecol=dict(upper=(.50, .32, .18), sole=(.20, .13, .09)), earrings=True, eyesub=4, iris=(.12, .065, .035), info=dict(rail=(-.28, .38, 1.0), point=d))
# ------------------------------------------------------------------ the hospital wing: near figures that move
WARD = dict(near=True, cell=.0055, headcell=.0018, shoecell=.0055, eyesub=4, iris=(.13, .07, .04), sub=16)
T_BELL = 46.3; C0, C1 = 43.8, 47.8
sm = lambda a, b, x: (lambda u: u*u*(3-2*u))(min(max((x-a)/(b-a), 0.), 1.))
def breathe(q, t, T, a=1.): c = math.sin(2*math.pi*t/T); q['sp'] = q['sp']+A(-.9*a*c, 0, 0); q['root'] = q['root']+A(0, 0, .0015*c); return q
@fig
def bell_girl(n):
    B = f.Body(H=1.33, child=.55, fem=1, wt=.97, seed=21, face=dict(smile=1., open=1., nose=.9, nosew=1.12, lips=1.15)); gz = lambda t: 1.45-.105*sum(math.sin(math.pi*min(max((t-T_BELL-.46*i+.16)/.40, 0), 1))**2 for i in range(3)); G = lambda t: A(.115, .215, gz(t))
    def pose(t):
        j = sm(T_BELL-.1, T_BELL+.35, t); b = (1.45-gz(t))/.105; q = B.stand(rp=A(0, -2, 4), sp=A(-6+7*b, 5-3*b, 5+6*j), hd=A(-19+14*j, 4*b-2, -6+30*j)); up = .5+.5*(1-b)*1.
        for s in 'RL': q['f'+s] = q['f'+s]*A(.85, 1, 1); tiptoe(q, B, s, 24*up)
        q['root'] = q['root']+A(0, .012, .030*up-.012); q['uR'] = A(-.005, .01, .030); grip(q, B, 'R', G(t), (-.30, .74, .60), (-.95, -.25, -.1), .92, (1, -.35, -.7)); l = j; hand(q, 'L', A(-.255, .10, .74)*(1-l)+A(-.315, .13, 1.06+.03*b)*l, A(-.35, .35, -.55)*(1-l)+A(-.45, .25, .86)*l+1e-3, A(.5, .3, -.5)*(1-l)+A(.55, .75, .1)*l, .28, .45, (-.8, -.7, -.5)); return q
    gs = [frock(B, 'cotton_gown', hem=-.05, flare=.215, waist=.150, ease=.020, sleeves=('farm', .12), cell=.0135, neck=.082, thick=.007, stretch=(.05, .04), bulge=.8)]
    make(n, B, gs, pose, lambda B, c: [Collar(B, c[0], 'rib', 'cotton_trim', h=.018), *[limbband(c[0], B, 'farm'+s, .095, .016, 'cotton_trim', off=.002) for s in 'RL']], tone='brown', hair=None, haircol='black', cap='cap', clip=(C0, C1), handpath=G, shoes='sneaker', shoecol=dict(upper=(.80, .45, .34), sole=(.92, .90, .86)), **WARD)
@fig
def bell_mother(n):
    B = f.Body(H=1.70, fem=1, wt=.98, seed=22, face=dict(smile=1, open=.8, nosew=1.18, lips=1.2))
    def pose(t):
        j = sm(T_BELL-.05, T_BELL+.6, t); w_ = 2*math.pi*(t-C0)/2.4; q = B.stand(root=A(0, -.03, .475+.004*math.sin(w_)), rp=A(5, 0, 0), sp=A(7-9*j+math.sin(w_), 0, 0), hd=A(-9-3*j, 3*math.sin(w_*.5), 0)); q['fR'] = A(.105, .33, B.J['footR'][2]); q['kR'] = A(.15, 1, .6); q['tR'] = A(-6., 0, 0); q['fL'] = A(-.095, -.42, .115); q['tL'] = A(4., 62, 0); q['bL'] = A(52.); q['kL'] = A(-.1, .5, -1)
        for s, m in (('R', 1), ('L', -1)): hand(q, s, A(m*(.40+.10*j), .40-.05*j, .93+.15*j+.012*math.sin(w_+m)), (m*(.25+.2*j), .85, .30+.15*j), (-m*.75, .15, .55), .20, .45, (m*1, -.5, -.6))
        return q
    gs = [trousers(B, 'cotton_indigo', ('shank', .95), ease=.020, cell=.0165), shirt(B, 'knit_coral', ('farm', .90), ease=.026, hem=-.06, cell=.0155, thick=.015, stretch=(.05, .08))]
    make(n, B, gs, pose, lambda B, c: [Collar(B, c[1], 'rib', 'knit_coral', h=.045), band(c[1], (0, 0, B.J['pelvis'][2]-.045), (0, 0, 1), (0, 1, 0), 0, 360, .035, 'knit_coral', off=.004), *[limbband(c[1], B, 'farm'+s, .86, .045, 'knit_coral', off=.004) for s in 'RL']], tone='brown', hair='puff', earrings=True, clip=(C0, C1), step=2, floor=-.012, shoecol=dict(upper=(.86, .85, .82), sole=(.93, .92, .90)), **WARD)
@fig
def bell_father(n):
    B = f.Body(H=1.80, wt=1.03, seed=23, face=dict(smile=1., open=.9, nosew=1.3, lips=1.2)); N = 40
    def pose(t):
        T = N/FPS; c = 2*math.pi*t/T; q = weightleg(B.stand(sp=A(4, 0, 4), hd=A(6+1.5*math.cos(4*c), 4, 6+3*math.sin(c))), B, 'L', .02+.008*math.sin(c)); a = (.5-.5*math.cos(4*c))**.8*(.85+.15*math.sin(c)); z = 1.245+.01*math.sin(c)
        palmat(q, B, 'R', (.019+.095*a, .345-.01*a, z+.02*a), (-.30+.25*a, .62, .72), (-1, -.15, -.10), curl=.10, spread=.05, elbow=(.8, -.7, -.7)); palmat(q, B, 'L', (-.019-.075*a, .345-.01*a, z), (.30-.2*a, .80, .45), (1, -.15, .10), curl=.10, spread=.05, elbow=(-.8, -.7, -.7)); return q
    gs = [trousers(B, 'cotton_sand', ('shank', .96), ease=.020, cell=.0165), shirt(B, 'cotton_indigo', ('farm', .60), ease=.025, hem=-.085, cell=.0155, thick=.016, stretch=(.05, .07))]
    make(n, B, gs, pose, lambda B, c: front(c[1], B, 'cotton_indigo', .032, None)+[Collar(B, c[1], 'shirt', 'cotton_indigo', gap=8), *[limbband(c[1], B, 'farm'+s, .55, .05, 'cotton_indigo', off=.005) for s in 'RL']]+pockets(c[1], B, 'cotton_indigo', z=B.J['chest'][2]+.05, x=(.045, .13), h=.10)[:1], tone='dark', hair='short', beard='black', loop=N, shoes='leather', shoecol=dict(upper=(.36, .22, .13), sole=(.75, .72, .66)), **WARD)
def stetho(B, g):
    k = B.k; c = B.J['neck']; pts = np.array([(.072, .115, -.255), (.078, .10, -.16), (.080, .06, -.06), (.074, -.005, .030), (.045, -.060, .058), (0, -.078, .066), (-.045, -.060, .058), (-.074, -.005, .030), (-.080, .06, -.06), (-.070, .10, -.15), (-.050, .11, -.20)])*k+c; p = smooth(pts, 8); d = f.sdf(p, g.Qg); p = p+f.grad(p, g.Qg)*np.maximum(.017-d, 0)[:, None]; p = smooth(p[::6], 6); a, b, _ = tube(p, .0046, 8); out = [dict(mat='steth', P=a, T=b, bone='chest')]; q, r, _ = lathe(np.array([(.0001, .008), (.016, .008), (.021, .004), (.021, -.003), (.0001, -.004)]), 28)[:3]; o = p[0]+A(0, .004, -.012); out.append(dict(mat='steel', P=(q@rx(-90).T)+o, T=r, bone='chest')); return out
@fig
def doctor(n):
    B = f.Body(H=1.73, fem=1, wt=.97, seed=24, face=dict(smile=1., open=.75, nosew=1.2, lips=1.2)); N = 60
    def pose(t):
        T = N/FPS; c = 2*math.pi*t/T; q = weightleg(B.stand(sp=A(1, 0, 3), hd=A(3+1.5*math.sin(c), 7, 5+4*math.sin(c))), B, 'R', .02); breathe(q, t, T, 1.2); palmat(q, B, 'R', (-.030, .172+.003*math.sin(c), 1.285), (-.86, .06, .42), (0, -1, 0), curl=.10, spread=.12, elbow=(.75, -.35, -1)); side(q, B, 'L', .035, .065); return q
    coat = frock(B, 'cotton_coat', hem=.02, flare=.215, waist=.150, ease=.024, sleeves=('farm', .93), cell=.0155, thick=.017, stretch=(.035, .04), cutx=[openfront(B, .020, .070, hem=.03)], bend=5e-4)
    gs = [trousers(B, 'work_graphite', ('shank', .96), ease=.018, cell=.0165), shirt(B, 'cotton_plum', ('farm', .4), ease=.014, hem=-.02, cell=.0165, thick=.009), coat]; z = B.J['pelvis'][2]
    make(n, B, gs, pose, lambda B, c: [*lapels(c[2], B, 'cotton_coat'), Collar(B, c[2], 'shirt', 'cotton_coat', gap=24, h=.026, fall=.048), Collar(B, c[1], 'rib', 'cotton_plum', h=.022)]+pockets(c[2], B, 'cotton_coat', z=z-.09, x=(.055, .165), h=.15, flap=False)+[panel(c[2], -.130, -.050, B.J['chest'][2]+.035, B.J['chest'][2]+.125, 'cotton_coat'), panel(c[2], .062, .122, B.J['chest'][2]+.055, B.J['chest'][2]+.095, 'badge', off=.005)], tone='deep', hair='crop', earrings=True, loop=N, step=2, props=stetho(B, coat), shoes='leather', shoecol=dict(upper=(.86, .84, .80), sole=(.92, .90, .87)), **WARD)
@fig
def nurse(n):
    B = f.Body(H=1.77, wt=.99, seed=25, face=dict(smile=.95, open=.8, nose=.9, eye=.88, wide=1.03)); N = 60; TT = N/FPS
    def pose(t):
        c = 2*math.pi*t/TT; q = weightleg(B.stand(sp=A(3, 0, -4), hd=A(4+math.sin(c), -5, -16+5*math.sin(c))), B, 'L', .02); breathe(q, t, TT); hand(q, 'L', (-.155, .255+.002*math.sin(c), 1.10), (.62, .62, .1), (.1, .2, 1), .22, .1, (-.6, -.7, -.7)); side(q, B, 'R', .05, .07); return q
    v = ('front', -.006, .060, B.J['chest'][2]+.085, B.J['neck'][2]-.02, 0., B.J['pelvis'][2]-.1); gs = [trousers(B, 'scrub_teal', ('shank', .95), ease=.026, cell=.0165), shirt(B, 'scrub_teal', ('uarm', .80), ease=.034, hem=-.10, cell=.0155, neck=.076, thick=.016, stretch=(.05, .05), cutx=[v])]
    make(n, B, gs, pose, lambda B, c: [*edge_band(c[1], lambda P: (P[:, 2] > B.J['chest'][2]+.05) & (np.abs(P[:, 0]) < .12), .022, 'scrub_dark', .003, lambda q: unitn(np.stack([q[:, 0], 0*q[:, 0]+.0, 0*q[:, 0]-.02], 1))), panel(c[1], -.135, -.045, B.J['chest'][2]+.02, B.J['chest'][2]+.125, 'scrub_teal'), panel(c[1], .060, .118, B.J['chest'][2]+.055, B.J['chest'][2]+.093, 'badge', off=.005)]+pockets(c[1], B, 'scrub_teal', z=B.J['pelvis'][2]-.06, x=(.05, .16), h=.15, flap=False), tone='tan', hair='swept', loop=N, step=2, props=tablet(B, 'L', A(-.035, .345, 1.150), (.18, .86, .28), (-.05, -.42, 1), (.095, .135, .0045), held='handL'), shoecol=dict(upper=(.90, .89, .87), sole=(.94, .93, .91)), **WARD)
unitn = t.unitn
@fig
def patient_sit(n):
    B = f.Body(H=1.64, fem=1, wt=1.04, seed=26, face=dict(smile=1., open=.7, nose=1.05)); N = 60; TT = N/FPS
    def pose(t):
        c = 2*math.pi*t/TT; q = sit(B, .62, lean=2, reach=.43, spread=.05, sp=(3, 0, 0), hd=(-4+1.5*math.sin(c), 4, -10+3*math.sin(c)), foot=.20); breathe(q, t, TT, 1.2); q['tR'] = A(-6., 14, 0); q['tL'] = A(6., 16, 0); hand(q, 'R', (.235, .415, 1.02+.008*math.sin(c)), (.10, .96, .16), (-.55, 0, .8), .18, .2, (.8, -.6, -.7)); hand(q, 'L', (-.255, .13, .705), (.25, .92, -.22), (0, -.1, -1), .22, .2, (-.7, -.8, -.1)); return q
    gs = [frock(B, 'cotton_gownb', hem=-.10, flare=.25, waist=.150, ease=.018, sleeves=('uarm', .9), cell=.0155, thick=.008, stretch=(.05, .03)), shirt(B, 'knit_oat', ('farm', .88), ease=.026, hem=-.02, cell=.0155, thick=.016, cutx=[openfront(B, .022, .05)], stretch=(.05, .07))]
    make(n, B, gs, pose, lambda B, c: [Collar(B, c[1], 'rib', 'knit_oat', h=.045, gap=20), Collar(B, c[0], 'rib', 'cotton_trim', h=.018), *edge_band(c[1], lambda P: (np.abs(P[:, 0]) < .09) & (P[:, 1] > .02) & (P[:, 2] < B.J['neck'][2]-.03) & (P[:, 2] > B.J['pelvis'][2]-.015), .024, 'knit_oat', .005, lambda q: np.stack([np.sign(q[:, 0]), 0*q[:, 0], 0*q[:, 0]], 1)), *[limbband(c[1], B, 'farm'+s, .84, .045, 'knit_oat', off=.004) for s in 'RL']], tone='fair', hair='swept', haircol='grey', browk=.55, loop=N, step=2, solid=seatpad(.62), info=dict(seat=(0, 0, .62), hand=(.25, .50, 1.03)), shoecol=dict(upper=(.62, .66, .72), sole=(.92, .91, .88)), **{**WARD, 'iris': (.16, .22, .24)})
@fig
def patient_lie(n):
    B = f.Body(H=1.75, wt=1.0, seed=27, face=dict(smile=.7, nose=1.05, eye=.9)); q = B.stand(root=A(0, 0, .112), rp=A(-90, 0, 0), sp=A(4, 0, 0), hd=A(14, 0, -5)); lz = B.J['pelvis'][2]
    for s, m in (('R', 1), ('L', -1)): q['f'+s] = A(m*.10, lz-B.J['foot'+s][2]-.004, .085); q['k'+s] = A(m*.15, 0, 1); q['t'+s] = A(0, 0, 0)
    hand(q, 'R', (.105, -.115, .262), (-.92, .30, -.10), (0, 0, -1), .20, .1, (1, .1, -1.1)); hand(q, 'L', (-.125, -.04, .262), (.92, .28, -.10), (0, 0, -1), .20, .1, (-1, .1, -1.1))
    M = B.mats(q)
    def feet(s): return None
    def extra(B, M, cl):
        P, T, UV, N, lp = drape(B, q, (-.345, .345), (-.27, .985), .36, .014, 'linen_sheet'); o = [dict(mat='linen_sheet', P=P, T=T, UV=UV)]; k = hem(P[lp[0]], N[lp[0]], .0016, 6); m = len(lp[0]); r = np.arange(m*6).reshape(m, 6); a, b = r, np.roll(r, -1, 0); a1, b1 = np.roll(a, -1, 1), np.roll(b, -1, 1); o.append(dict(mat='linen_sheet', P=k, T=np.concatenate([np.stack([a, b, b1], -1).reshape(-1, 3), np.stack([a, b1, a1], -1).reshape(-1, 3)])))
        top = UV[:, 1] < -.27+.125; tt = T[top[T].all(1)]; u, i = np.unique(tt, return_inverse=True); s_ = (UV[u, 1]+.27)/.125; o.append(dict(mat='linen_sheet', P=P[u]+N[u]*(.0045+.007*np.sin(np.clip(s_, 0, 1)*math.pi)**.6)[:, None], T=i.reshape(-1, 3), UV=UV[u]))
        hc = M[BI['head']][:3, :3]@B.HC+M[BI['head']][:3, 3]; y = hc[1]; R = [t.cone((-.20, y, .050), (.20, y, .050), .050, .050, .02)]+[t.ell((0, y, .050), (.300, .185, .062), .05), t.ell((.17, y+.09, .045), (.13, .10, .045), .05), t.ell((-.17, y+.09, .045), (.13, .10, .045), .05), t.ell((.17, y-.09, .045), (.13, .10, .045), .05), t.ell((-.17, y-.09, .045), (.13, .10, .045), .05), t.ell(hc-A(0, 0, .004), (.092, .112, .112), .035, 1)]; Q = np.array(R); p, F = f.nets(Q, .010, relax=6); g = f.grad(p, Q); p = p+g*(fbm(p*A(7, 7, 4), 3)*.006+.0016*np.sin(fbm(p*5, 2)*16))[:, None]; p[:, 2] = np.maximum(p[:, 2], .0); o.append(dict(mat='cotton_pillow', P=p, T=f.tris(p, F))); return o
    gs = [shirt(B, 'cotton_gownb', ('uarm', .90), ease=.018, hem=.05, cell=.0135, thick=.007, neck=.074)]
    make(n, B, gs, q, lambda B, c: [Collar(B, c[0], 'rib', 'cotton_trim', h=.018)], tone='tan', hair='crop', haircol='salt', browk=.45, shoes=None, floor=.0, seat=1, extra=extra, info=dict(head=(0, -.72, .15)), **WARD)
# ------------------------------------------------------------------ passengers. origin = where the seat cushion meets the hips. feet on a floor .30 lower
CAR = dict(cell=.016, headcell=.0072, detail=.35, levels=0, shoecell=.011, seat=1, sub=12)
def ride(B, **k): q = sit(B, 0., lean=20, reach=.60, spread=.12, sp=(6, 0, 0), hd=(14, 0, 0), foot=-.30); q.update({a: np.asarray(b, float) for a, b in k.items()}); return q
@fig
def ride_man(n):
    B = f.Body(H=1.77, wt=1.02, seed=14, face=dict(nosew=1.2, lips=1.2)); q = ride(B, hd=(12, 0, 28)); hand(q, 'R', (.17, .24, .17), (-.3, .9, -.15), (0, 0, -1), .25, .1, (.9, -.5, 0)); hand(q, 'L', (-.18, .22, .17), (.3, .9, -.15), (0, 0, -1), .25, .1, (-.9, -.5, 0))
    make(n, B, [trousers(B, 'wool_grey', ('shank', .95), cell=.021), shirt(B, 'cotton_blue', ('farm', .95), cell=.019, thick=.018)], q, lambda B, c: [Collar(B, c[1], 'shirt', 'cotton_blue', gap=8)]+front(c[1], B, 'cotton_blue', .03, None), tone='dark', hair='crop', solid=seatpad(0.), shoes='leather', shoecol=dict(upper=(.14, .09, .07), sole=(.1, .08, .07)), **CAR)
@fig
def ride_woman(n):
    B = f.Body(H=1.66, fem=1, wt=.98, seed=15, face=dict(eye=.8, nose=.85)); q = ride(B, hd=(30, 0, -4)); hand(q, 'L', (-.115, .265, .30), (.55, .80, .2), (.1, .1, 1), .25, .1, (-.8, -.6, -.4)); hand(q, 'R', (.15, .285, .40), (-.75, .5, -.2), (0, .2, -1), .5, .05, (.9, -.5, -.5), index=.8)
    make(n, B, [trousers(B, 'cotton_ecru', ('shank', .93), cell=.021), shirt(B, 'knit_rust', ('farm', .93), cell=.019, thick=.018)], q, lambda B, c: [Collar(B, c[1], 'rib', 'knit_rust', h=.055)], tone='olive', hair='bob', solid=seatpad(0.), props=tablet(B, 'L', (-.005, .355, .335), (.1, .85, .35), (0, -.45, 1), (.085, .12, .0045)), shoecol=dict(upper=(.86, .85, .82), sole=(.9, .9, .88)), **CAR)
@fig
def ride_elder(n):
    B = f.Body(H=1.70, wt=1.06, belly=.4, seed=16, face=dict(nose=1.15)); q = ride(B, hd=(13, 3, -32), sp=(6, 0, -6)); hand(q, 'R', (.10, .20, .19), (-.8, .5, -.1), (0, -.2, -1), .3, .1, (.9, -.5, 0)); hand(q, 'L', (-.05, .235, .215), (.8, .45, -.1), (0, -.2, -1), .3, .1, (-.9, -.5, 0))
    make(n, B, [trousers(B, 'cotton_olive', ('shank', .95), cell=.021), shirt(B, 'knit_oat', ('farm', .95), cell=.019, thick=.02)], q, lambda B, c: [Collar(B, c[1], 'shirt', 'knit_oat', gap=9)], tone='pale', hair='fringe', haircol='white', beard='white', solid=seatpad(0.), shoes='leather', shoecol=dict(upper=(.3, .2, .13), sole=(.2, .15, .1)), **CAR)
if __name__ == '__main__':
    for n in (sys.argv[1:] or list(FIG)): FIG[n](n)
