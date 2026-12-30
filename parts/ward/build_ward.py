"""all still meshes of the hospital wing -> ward.npz (hall frame, see geo.py). python3 build_ward.py"""
import os; from geo import *; HERE = os.path.dirname(os.path.abspath(__file__)); Z = np.load(HERE+'/text.npz'); r = np.random.default_rng(11); OBJ = {}
def done(name, b): OBJ[name] = b.merged(); print('%-10s %7d' % (name, sum(len(q['I']) for q in OBJ[name])))
UP = lambda x, y, z, yaw=0: TRS((x, y, z), (90, 0, yaw))          # text stands up and faces -y (towards the camera that comes)
# ================================================================ the hall
b = Out(); P, I, uv = grid(28, 74, (-6.5, 6.5), (0, LEN)); b.add('floor', (P, I, np.tile([0, 0, 1.], (len(P), 1))), UV=P[:, :2]/4.)
belly = [(-6.75, .0), (-6.9, -.12), (-6.9, -.42), (-5.2, -1.05), (-2., -1.32), (2., -1.32), (5.2, -1.05), (6.9, -.42), (6.9, -.12), (6.75, 0.)]; b.add('white', extr(belly, 0, LEN)); 
for y in np.arange(1.5, LEN, 3.0): b.add('dark', extr([(p[0]*1.001, p[1]*1.001-(.002 if p[1] < -.2 else 0)) for p in belly], y-.012, y+.012))
b.box('lampw', (0, LEN/2, -1.33), (.10, LEN/2-1.5, .02), .01)
for s in (-1, 1): b.box('white', (s*6.38, LEN/2, .06), (.17, LEN/2, .07), .02); b.box('steel', (s*6.90, LEN/2, -.27), (.012, LEN/2, .03), .004)
P2, N2 = full()
for y in RIBS: Q = sweep(P2, N2, .13, -.17, .13, y); b.add('wood', Q[:3], UV=Q[3])
for y in RIBS:
    for s in (-1, 1): b.box('steel', (s*6.35, y, .16), (.175, .078, .04), .008); [b.cyl('steel', (s*6.35-s*.09*k, y-.085, .16), (s*6.35-s*.09*k, y+.085, .16), .013, 8) for k in (-1, 1)]
G2, GN = rib_path(.165); k = 12      # glass from the floor over the shoulder to x 3.3
for i in range(12):
    y0, y1 = RIBS[i]-(.3 if i == 0 else 0), RIBS[i+1]+(.3 if i == 11 else 0); ym = (RIBS[i]+RIBS[i+1])/2
    for s in (-1, 1): q, n = G2[:k+1]*[s, 1], GN[:k+1]*[s, 1]; b.add('glass', sheet(q, n, y0, y1)); Q = sweep(q, n, .035, -.05, .02, ym, .006); b.add('graph', Q[:3])
for s in (-1, 1):
    b.box('graph', (s*6.50, LEN/2, 2.62), (.03, LEN/2, .018), .006); b.box('white', (s*3.28, LEN/2, 5.03), (.10, LEN/2, .13), .03); b.tube('steel', [(s*6.02, .7, .98), (s*6.02, LEN-.7, .98)], .02, 10); [b.tube('steel', [(s*6.02, y, .98), (s*6.10, y, .93), (s*6.2, y, .93)], .011, 8) for y in RIBS]
# roof and ceiling
b.add('white', extr([(-3.3, 4.96), (3.3, 4.96), (3.25, 5.22), (-3.25, 5.22)], 0, LEN))
for i in range(12):
    y0, y1 = RIBS[i]+.09, RIBS[i+1]-.09; ym, hy = (y0+y1)/2, (y1-y0)/2; b.box('cream', (0, ym, 4.925), (3.12, hy, .03), .008)
    for s in (-1, 1):
        x = s*1.62; b.box('white', (x, ym, 4.885), (.80, 1.12, .022), .012); b.box('lamp', (x, ym, 4.868), (.72, 1.04, .012), .008)
    b.box('steel', (0, ym, 4.885), (.035, hy, .012), .004)
    for j in (-.7, .7): b.lat('white', [(0, 4.80), (.045, 4.80), (.055, 4.815), (.055, 4.88), (0, 4.88)][::1], TRS((0, ym+j, 0)), 20); b.lat('dark', [(0, 4.797), (.02, 4.797), (.02, 4.80)], TRS((0, ym+j, 0)), 12)
    for j in range(7): b.box('dark', (0, ym-.16+j*.045, 4.893), (.17, .010, .006), 0)
# planted roof with solar strip
b.box('soil', (0, LEN/2, 5.25), (3.05, LEN/2-1.6, .05), .02)
for y in np.arange(4.2, LEN-2, 2.15): b.box('solar', (0, y, 5.52), (1.05, .98, .02), .006, (0, 14, 0)); [b.box('steel', (x, y, 5.38), (.03, .03, .14+.05*(-x)), .005) for x in (-.8, .8)]
# end frames: white portals round the hall
for y in (.02, LEN-.02): Q = sweep(P2, N2, .62, -.22, .30, y, .05); b.add('white', Q[:3]); Q = sweep(P2, N2, .06, -.235, .31, y, .01); b.add('dark', Q[:3])
# air curtain frame, entrance
for y, xl in ((.12, -2.75), (LEN-.12, -1.22)):
    for x in (xl, 2.75): b.box('steel', (x, y, 1.75), (.055, .16, 1.75), .015)
    b.box('white', ((xl+2.75)/2, y, 3.62), ((2.75-xl)/2+.06, .20, .15), .04); b.box('dark', ((xl+2.75)/2, y, 3.468), ((2.75-xl)/2-.1, .05, .004), 0); b.box('teal_l', ((xl+2.75)/2, y-.202, 3.56), ((2.75-xl)/2-.15, .004, .008), 0)
    b.box('glass', ((xl+2.75)/2, y, 4.2), ((2.75-xl)/2, .008, .42), 0)
    for x0, x1 in ((2.80, 6.1),)+(((-6.1, -2.80),) if xl < -2 else ()): b.box('glass', ((x0+x1)/2, y, 2.35), ((x1-x0)/2, .008, 2.3), 0); b.box('steel', ((x0+x1)/2, y, .05), ((x1-x0)/2, .03, .05), .01); b.box('graph', ((x0+x1)/2, y, 2.62), ((x1-x0)/2, .025, .018), .005)
b.box('rubber', (0, 1.35, .004), (2.4, .95, .005), .004)
# the sign over the entrance
b.box('green', (.86, -.42, 5.92), (4.75, .10, .80), .05); b.box('white', (.86, -.40, 5.92), (4.80, .09, .85), .05); b.text('letter', Z, 'hospital', 1.02, UP(.92, -.60, 5.92)); print('hospital width', np.ptp(Z['hospital_P'][:, 0])*1.02)
b.box('white', (-4.95, -.40, 5.92), (.92, .13, .92), .10); b.box('green', (-4.95, -.44, 5.92), (.86, .13, .86), .08); [b.box('letter', (-4.95, -.60, 5.92), h, .02) for h in ((.56, .05, .19), (.19, .05, .56))]
for x in (-5.3, -4.6, -2.8, -.6, 1.6, 3.8, 5.2): b.box('graph', (x, -.27, 5.35), (.03, .03, .55), .006); b.tube('graph', [(x, -.27, 5.8), (x, .7, 5.2)], .02, 8)
# the end wall on the left with the big sign
b.box('cream', (-3.72, LEN-.42, 2.35), (2.42, .10, 2.32), .02); b.box('white', (-1.29, LEN-.42, 2.35), (.03, .13, 2.34), .012)
for x in np.arange(-6.05, -1.36, .115): b.box('woodb', (x, LEN-.545, .60), (.040, .030, .52), .008)
b.box('woodb', (-3.72, LEN-.56, 1.14), (2.40, .05, .022), .008); b.box('teal_l', (-3.30, LEN-.522, 3.63), (1.95, .004, .012), 0)
b.text('ink', Z, 'last', .325, UP(-3.30, LEN-.54, 3.96)); print('last width', np.ptp(Z['last_P'][:, 0])*.325)
done('hall', b)
b = Out(); b.text('cured', Z, 'cured', .86, UP(-3.28, LEN-.56, 2.94)); print('cured width', np.ptp(Z['cured_P'][:, 0])*.86); done('cured', b)
# ================================================================ below the hall and the bridge
b = Out(); GZ = L.GROUND-L.WARD['a'][2]
for y in (8.5, 28.5):
    top = np.array([0, y, -15.]); b.lat('white', [(0, GZ), (1.9, GZ), (1.75, GZ+1.2), (.95, -30), (.80, -15.6), (.62, -14.6), (0, -14.5)], TRS((0, y, 0)), 36)
    for sx in (-1, 1):
        for sy in (-1, 1): e = np.array([sx*4.4, y+sy*5.2, -1.05]); t = np.linspace(0, 1, 9)[:, None]; q = top*(1-t)+e*t; b.tube('white', q, .30-.10*np.abs(t[:, 0]*2-1), 16); b.lat('steel', [(0, -.35), (.34, -.35), (.36, -.30), (.36, 0), (0, 0)], TRS(tuple(e)), 20)
    for z in np.arange(-56, -16, 6.): b.lat('dark', [(1.0+.018*(-z-18), z), (1.0+.018*(-z-18), z+.05)], TRS((0, y, 0)), 36)
BR = L.Lane([(-27.1, 30.8, 0), (-24.2, 28.2, 0), (-18., 25.6, 0), (-11., 25.0, 0), (-6.4, 25.0, 0)], 'bridge')
def rb(mat, prof, **k): Q = kit.ribbon(BR, prof, ds=.6, **k); b.add(mat, Q[:3])
rb('white', [(-1.62, -.40), (-1.75, -.12), (-1.62, .0), (1.62, .0), (1.75, -.12), (1.62, -.40)][::-1]); rb('cream', [(-1.45, .012), (1.45, .012)], closed=False); rb('white', [(-1.62, 2.95), (-1.5, 3.12), (1.5, 3.12), (1.62, 2.95), (1.4, 2.88), (-1.4, 2.88)]); rb('lamp', [(.12, 2.87), (-.12, 2.87)], closed=False)
for s in (-1, 1): rb('glass', [(s*1.6, 0), (s*1.6, 2.95)], closed=False); rb('steel', [(s*1.45-.02, .98), (s*1.45+.02, .98), (s*1.45+.02, 1.02), (s*1.45-.02, 1.02)])
for sbr in np.linspace(.2, BR.len-.2, 9):
    M = BR.mats(sbr)[0]; b.M = M
    for s in (-1, 1): b.box('graph', (s*1.60, 0, 1.47), (.04, .035, 1.46), .008)
b.M = None; b.box('white', (-6.55, 25., 1.55), (.12, 1.85, 1.62), .03); b.box('glass', (-6.42, 25., 1.45), (.012, 1.5, 1.4), 0)
done('below', b)
# ================================================================ scanner table, ring
b = Out(); b.M = SCAN
def pad(b, mat, x, y0, y1, z, t, cr=.02):      # soft pad with raised sides
    P, I, _ = grid(17, 41, (-1, 1), (0, 1)); u, v = P[:, 0].copy(), P[:, 1].copy(); e = np.minimum(1, np.minimum(v, 1-v)*(y1-y0)/.03); P = np.stack([u*x, y0+v*(y1-y0), z-t+(t+cr*np.abs(u)**4)*np.sqrt(np.clip(1-(1-np.minimum(1, (1-np.abs(u))/.09))**2, 0, 1))*np.sqrt(np.clip(1-(1-e)**2, 0, 1))], 1); b.sm(mat, P, I)
b.box('white', (0, .1, TAB_Z-.075), (.37, 1.28, .035), .03, seg=2); pad(b, 'pad', .345, -1.15, 1.32, TAB_Z, .05); b.box('steel', (0, .1, TAB_Z-.125), (.10, 1.20, .02), .008); b.box('teal', (0, .1, TAB_Z-.052), (.373, 1.283, .005), .004)
b.box('white', (0, -.62, .42), (.20, .30, .40), .07, seg=3); b.box('graph', (0, -.62, .03), (.25, .36, .03), .02); b.box('white', (0, 1.16, .42), (.13, .12, .40), .05, seg=2); b.box('graph', (0, 1.16, .03), (.20, .18, .03), .02)
for s in (-1, 1): b.box('steel', (s*.52, .42, .022), (.03, .80, .018), .006); b.box('dark', (s*.52, .42, .004), (.09, .86, .004), .003); b.tube('steel', [(s*.395, -.55, TAB_Z-.08), (s*.42, -.52, TAB_Z-.08), (s*.42, .0, TAB_Z-.08), (s*.395, .03, TAB_Z-.08)], .010, 8)
b.M = None; done('table', b)
b = Out(); R0, R1, Wd = .62, .85, .135; ax = TRS((0, 0, 1.14), (-90, 0, 0))      # the ring's axis is +y
pr = [(R0, -Wd+.03), (R0+.008, -Wd+.01), (R0+.03, -Wd), (R1-.09, -Wd), (R1-.03, -Wd+.02), (R1-.004, -Wd+.06), (R1, 0), (R1-.004, Wd-.06), (R1-.03, Wd-.02), (R1-.09, Wd), (R0+.03, Wd), (R0+.008, Wd-.01), (R0, Wd-.03)]; b.lat('white', pr, ax, 128, smooth=True); b.lat('gloss', [(R0+.002, Wd-.03), (R0-.004, Wd-.035), (R0-.004, -Wd+.035), (R0+.002, -Wd+.03)], ax, 128)
for s in (-1, 1): b.lat('ringl', [(R0+.050, s*(Wd+.002)), (R0+.066, s*(Wd+.002))][::s], ax, 128); b.lat('graph', [(R1-.095, s*(Wd+.0015)), (R1-.089, s*(Wd+.0015))][::s], ax, 128); b.lat('ringl', [(R0-.006, s*.012), (R0-.006, s*.002)][::-s], ax, 128)
for a in np.arange(0, 360, 45.): q = math.radians(a+22.5); b.box('graph', (math.sin(q)*(R0+R1)/2+0, 0, 1.14+math.cos(q)*(R0+R1)/2), (.0025, Wd+.0012, .105), 0, (0, math.degrees(q), 0))
b.text('ink', Z, 'scan', .042, TRS((0, -Wd-.0005, 1.14+.735), (90, 0, 0))); b.box('white', (0, 0, .23), (.34, .15, .21), .05, seg=3); b.box('graph', (0, 0, .055), (.60, .17, .03), .02); [b.box('graph', (s*.52, 0, .09), (.06, .13, .035), .02) for s in (-1, 1)]
for s in (-1, 1): M = TRS((s*.50, -.02, 1.14+.70), (0, s*36, 0)); b.lat('graph', [(0, 0), (.062, 0), (.066, .006), (.066, .045), (.05, .06), (0, .06)], M, 24); b.lat('white', [(0, .06), (.05, .06), (.052, .10), (.035, .13), (0, .135)], M, 24, smooth=False)
done('ring', b)
# arm links along +z, length 1st .46, 2nd .42; tool .17
def link(l, r0, r1):
    b = Out(); t = np.linspace(0, 1, 9); b.lat('white', [(0, .035)]+[(r0+(r1-r0)*q-.10*r0*math.sin(q*math.pi), .035+(l-.07)*q) for q in t]+[(0, l-.035)], None, 24, smooth=True)
    for z, q in ((0, r0), (l, r1)): b.cyl('graph', (0, -q*1.25, z), (0, q*1.25, z), q*1.12, 24, .005); b.cyl('steel', (0, -q*1.29, z), (0, q*1.29, z), q*.55, 16, .002)
    b.box('teal', (0, 0, l*.5), (r0*.98, .004, .05), .002); return b
done('link1', link(.46, .040, .032)); done('link2', link(.42, .031, .024)); b = Out(); b.lat('graph', [(0, 0), (.022, 0), (.024, .02), (.020, .05), (0, .052)], None, 20); b.lat('white', [(.0, .05), (.017, .05), (.017, .10), (.009, .115), (0, .115)], None, 20); b.lat('steel', [(0, .115), (.0045, .115), (.0028, .165), (.0008, .185), (0, .186)], None, 12); b.lat('ringl', [(.0175, .07), (.0175, .076)], None, 20); done('tool', b)
# ================================================================ the big screen
b = Out(); w, h = SCR; b.M = SCREEN; b.box('gloss', (0, .04, 0), (w/2+.045, .035, h/2+.045), .02, seg=2); b.box('white', (0, .085, 0), (w/2-.10, .03, h/2-.10), .02)
for s in (-1, 1): b.box('steel', (s*1.2, .085, h/2+.28), (.02, .02, .30), .004)
done('screen', b); OBJ['scrface'] = [dict(P=np.array([(-w/2, .003, -h/2), (w/2, .003, -h/2), (w/2, .003, h/2), (-w/2, .003, h/2)], np.float32) @ SCREEN[:3, :3].T.astype(np.float32)+SCREEN[:3, 3].astype(np.float32), I=np.array([[0, 1, 2], [0, 2, 3]], np.uint32), UV=np.array([(0, 0), (1, 0), (1, 1), (0, 1)], np.float32), mat='screen')]
# ================================================================ the bed: frame where the patient's origin is, her +y = where she looks. bed along x
b = Out(); b.M = PSIT @ TRS((.35, -.36, 0)); L2, W2 = 1.03, .46
P, I, _ = grid(61, 31, (-1, 1), (-1, 1)); u, v = P[:, 0].copy(), P[:, 1].copy(); f = lambda q, e: np.sqrt(np.clip(1-(1-np.minimum(1, (1-np.abs(q))/e))**2, 0, 1)); sx, sy = u*L2, v*W2; dent = .035*np.exp(-(((sx+.35)/.24)**2+((sy-.22)/.22)**2)); b.sm('linenw', np.stack([sx, sy, .47+.155*f(u, .05)*f(v, .11)+.006*lume.fbm(np.stack([sx*3, sy*5, 0*sx], -1), 4)-dent], 1), I)
P, I, _ = grid(41, 41, (-1, 1), (-1, 1)); u, v = P[:, 0].copy(), P[:, 1].copy(); y = np.clip(v*1.35, -1.04, 1.04)*W2; dr = np.clip(np.abs(v*1.35)-1.04, 0, 1)*W2; sx = .60+u*.36; z = .638+.02*(np.abs(u) > .93)-dr*1.0+.010*lume.fbm(np.stack([sx*4, y*4, dr*3], -1), 4); y = y+np.sign(v)*(.012+.018*np.sin(sx*24+v)*np.clip(dr/.15, 0, 1)); b.sm('blanket', np.stack([sx, y, z], 1), I)      # folded blanket at the foot
def pillow(b, M, a=.27, c=.19, t=.075):
    P, I = lume.icosphere(4); P = P.astype(float); q = np.sign(P)*np.abs(P)**np.array([.55, .55, .9]); P = q*[a, c, t]; P[:, 2] *= .55+.45*(1-np.abs(q[:, 0])**4)*(1-np.abs(q[:, 1])**4)+.05; P += .006*lume.fbm(P*9, 4)[:, None]; b.sm('linenw', P, I, M)
pillow(b, TRS((-.76, -.05, .70), (8, -22, 88)))
b.box('white', (0, 0, .43), (L2+.01, W2-.01, .035), .02); b.box('graph', (0, 0, .30), (.60, .26, .05), .02); b.box('graph', (0, 0, .15), (L2-.12, .30, .03), .02)
for s in (-1, 1): b.box('graph', (s*.45, 0, .27), (.05, .22, .13), .02)
for sx in (-1, 1):
    b.box('woodb', (sx*(L2+.045), 0, .72 if sx < 0 else .60), (.018, W2+.01, .33 if sx < 0 else .20), .016, seg=2); b.box('white', (sx*(L2+.045), 0, (1.06 if sx < 0 else .81)), (.022, W2+.02, .018), .014, seg=2)
    for sy in (-1, 1): x, y = sx*(L2-.14), sy*.34; b.cyl('steel', (x, y, .08), (x, y, .16), .014); b.cyl('rubber', (x-.02, y-.014, .055), (x-.02, y+.014, .055), .055, 20); b.cyl('steel', (x-.02, y-.017, .055), (x-.02, y+.017, .055), .022, 12)
for x0, x1, sy in ((-.92, -.2, -1), (.0, .75, -1)): b.tube('steel', [(x0, sy*(W2+.03), .46), (x0, sy*(W2+.03), .80), (x0+.05, sy*(W2+.03), .85), (x1-.05, sy*(W2+.03), .85), (x1, sy*(W2+.03), .80), (x1, sy*(W2+.03), .46)], .013, 8); b.tube('steel', [(x0, sy*(W2+.03), .66), (x1, sy*(W2+.03), .66)], .008, 6)
b.M = None; b.M = PSIT @ TRS((-1.02, -.55, 0)); b.box('white', (0, 0, .36), (.22, .22, .32), .025); [b.box('woodb', (0, .222, z), (.195, .010, .09), .008) for z in (.22, .43, .60)]; [b.box('steel', (0, .238, z), (.06, .006, .006), .003) for z in (.27, .48, .64)]; b.box('woodb', (0, 0, .69), (.235, .235, .013), .010); b.lat('waterg', [(0, .705), (.028, .705), (.032, .71), (.034, .82), (.032, .82), (.030, .715), (0, .715)], TRS((.12, .10, 0)), 20, smooth=True)
b.M = None; done('bed', b)
# IV stand and monitor trolley (own origin)
b = Out(); [b.tube('steel', [(0, 0, .12), (.27*math.cos(a), .27*math.sin(a), .07)], .012, 8) for a in np.arange(5)*1.2566]; [b.cyl('rubber', (.27*math.cos(a), .27*math.sin(a)-.01, .03), (.27*math.cos(a), .27*math.sin(a)+.01, .03), .03, 14) for a in np.arange(5)*1.2566]; b.tube('steel', [(0, 0, .1), (0, 0, 1.98)], .012, 12); b.tube('steel', [(-.14, 0, 2.03), (-.12, 0, 1.98), (.12, 0, 1.98), (.14, 0, 2.03)], .006, 8)
for s in (-1, 1): P, I, _ = grid(9, 15, (-1, 1), (-1, 1)); q = P.copy(); e = np.clip(1-np.maximum(np.abs(P[:, 0])**4, np.abs(P[:, 1])**6), 0, 1)**.5; [b.sm('bag', np.stack([q[:, 0]*.06, k*.026*e, 1.80+q[:, 1]*.105], 1), I if k < 0 else I[:, ::-1], TRS((s*.12, 0, 0))) for k in (-1, 1)]; b.tube('tubing', [(s*.12, 0, 1.69), (s*.11, .0, 1.5), (s*.05, -.03, 1.36)], .0035, 6)
b.box('white', (0, -.05, 1.24), (.065, .05, .10), .015); b.box('teal_l', (0, -.102, 1.27), (.04, .002, .025), 0); done('iv', b)
b = Out(); b.box('white', (0, 0, .12), (.24, .24, .035), .03, seg=2); [b.cyl('rubber', (x*.2-.012, y*.2, .04), (x*.2+.012, y*.2, .04), .04, 16) for x in (-1, 1) for y in (-1, 1)]; b.box('white', (0, .03, .62), (.045, .035, .50), .02); b.box('white', (0, 0, .74), (.24, .20, .013), .012); b.box('white', (0, -.02, 1.27), (.27, .035, .185), .025, seg=2); b.box('woodb', (0, 0, .42), (.22, .18, .11), .012); b.tube('tubing', [(.20, .0, 1.15), (.30, .02, .95), (.27, .03, .70), (.15, .02, .66)], .007, 8)
done('mon', b); OBJ['monface'] = [dict(P=np.array([(-.245, -.0565, 1.107), (.245, -.0565, 1.107), (.245, -.0565, 1.433), (-.245, -.0565, 1.433)], np.float32), I=np.array([[0, 1, 2], [0, 2, 3]], np.uint32), UV=np.array([(0, 1), (1, 1), (1, 0), (0, 0)], np.float32), mat='vitals')]
# ================================================================ bell: board, bracket; bell and cord move
b = Out(); bx, by, bz = BELL; yb = by+.62; x0 = bx-.18; b.box('cream', (x0, yb, 1.20), (.50, .025, 1.03), .02, seg=2)
for s in (-1, 1): b.box('woodb', (x0+s*.52, yb, 1.13), (.03, .04, 1.13), .012)
b.box('woodb', (x0, yb, 2.255), (.55, .04, .03), .012); b.box('steel', (x0, yb, .02), (.60, .24, .018), .010); b.box('teal', (x0, yb-.027, 1.02), (.46, .004, .018), .003); b.text('ink', Z, 'bell', .042, UP(x0, yb-.029, 1.94))
b.box('brass', (bx, yb-.03, bz+.055), (.045, .010, .085), .006); b.tube('brass', [(bx, yb-.03, bz+.10)]+[(bx, yb-.05-(yb-.05-by)*q, bz+.10+.05*math.sin(q*math.pi)) for q in np.linspace(.1, 1, 12)]+[(bx, by, bz+.07), (bx, by, bz+.03)], .011, 12); b.tube('brass', [(bx, yb-.03, bz+.01), (bx, yb-.25, bz+.07), (bx, yb-.38, bz+.142)], .007, 10); [b.cyl('steel', (bx+k*.028, yb-.045, bz+.055+j*.06), (bx+k*.028, yb-.03, bz+.055+j*.06), .007, 10) for k in (-1, 1) for j in (-1, 1)]; b.cyl('brass', (bx-.022, by, bz), (bx+.022, by, bz), .010, 12); b.box('brass', (bx, by, bz+.022), (.02, .012, .018), .005)
done('board', b)
b = Out(); b.lat('brass', [(0, -.012), (.016, -.014), (.022, -.022), (.020, -.034), (.034, -.040), (.052, -.052), (.062, -.072), (.067, -.105), (.074, -.140), (.088, -.172), (.108, -.196), (.115, -.206), (.112, -.212), (.104, -.206), (.083, -.170), (.068, -.138), (.060, -.10), (.052, -.07), (0, -.055)], None, 64, smooth=True); b.lat('brass', [(.0885, -.170), (.0915, -.173), (.0905, -.177)], None, 64, smooth=True); b.tube('brass', [(0, 0, -.05), (0, 0, -.18)], .005, 8); P, I = lume.icosphere(3); b.add('brass', (P*.019, I, P), TRS((0, 0, -.19))); done('bell', b)
b = Out(); n = 40; t = np.linspace(0, 1, n); s = np.linspace(0, 2*np.pi, 9); b.tube('cord', np.c_[np.zeros(n), np.zeros(n), -t], .0062, 8); done('cord', b); b = Out(); P, I = lume.icosphere(3); b.add('woodb', (P*[.017, .017, .024], I, P/np.linalg.norm(P, axis=1, keepdims=True)), None); b.tube('cord', [(0, 0, -.02), (0, 0, -.09)], [.004, .010], 8); done('knob', b)
# ================================================================ plants, flowers, curtains, benches
def tree(seed, h=2.3, n=210):
    r = np.random.default_rng(seed); b = Out(); t = np.linspace(0, 1, 14); tr = np.c_[.05*np.sin(t*3+seed), .05*np.sin(t*2.3+1), t*h*.78]; b.tube('bark', tr, .022-.012*t, 10); ends = []
    for i in range(13):
        q = .42+.55*i/12; p = np.array([np.interp(q, t, tr[:, j]) for j in range(3)]); a = i*2.4+r.uniform(-.3, .3); l = r.uniform(.30, .52)*(1.25-q*.6); d = np.array([math.cos(a), math.sin(a), r.uniform(.6, 1.1)]); d /= np.linalg.norm(d); k = np.linspace(0, 1, 6)[:, None]; c = p+d*l*k+np.array([0, 0, .10])*k**2; b.tube('bark', c, .008-.004*k[:, 0], 6); ends.append(c)
    for i in range(n): c = ends[i % 13]; k = r.uniform(.25, 1.); p = c[0]*(1-k)+c[-1]*k; a = r.uniform(0, 360); l = r.uniform(.12, .22); P, I = leaf(l, l*r.uniform(.5, .62), r.uniform(.3, .9), .18); g = r.uniform(.75, 1.15); b.sm('leaf', P, I, TRS(tuple(p), (r.uniform(-20, 45), r.uniform(-25, 25), a)), C=np.clip(np.array([.21, .36, .15])*g+[r.uniform(0, .05), 0, 0], 0, 1))
    return b
def bush(seed, n=60, l0=.75, w=.035, col=(.25, .42, .17)):
    r = np.random.default_rng(seed); b = Out()
    for i in range(n): a = r.uniform(0, 360); l = l0*r.uniform(.6, 1.1); P, I = leaf(l, w*r.uniform(.8, 1.4), r.uniform(.5, 1.5), .3, 8); b.sm('leaf', P, I, TRS((r.normal(0, .05), r.normal(0, .05), 0), (r.uniform(48, 84), 0, a)), C=np.clip(np.array(col)*r.uniform(.75, 1.2), 0, 1))
    return b
def planter(b, w, d, h): b.box('woodb', (0, 0, h/2+.02), (w/2, d/2, h/2-.02), .015, seg=2); b.box('dark', (0, 0, .02), (w/2-.03, d/2-.03, .02), 0); b.box('soil', (0, 0, h-.01), (w/2-.03, d/2-.03, .02), .01); b.box('white', (0, 0, h), (w/2+.006, d/2+.006, .008), .006)
def merge(b, o, M):
    for m, L_ in o.d.items():
        for P, I, N, C, UV in L_: b.add(m, (P, I, N), M, C)
for k in range(2):
    b = Out(); planter(b, .55, 2.3, .48); merge(b, tree(3+k), TRS((0, -.55, .46))); merge(b, tree(8+k, 1.9, 150), TRS((.03, .55, .46), (0, 0, 70)))
    for i in range(7): merge(b, bush(20+i+k*9, 34, .42, .03, (.30, .46, .18) if i % 2 else (.20, .36, .20)), TRS((r.uniform(-.12, .12), -1.0+i*.33, .47)))
    done('plant%d' % k, b)
b = Out()
for i in range(16): P, I = leaf(r.uniform(.25, .45), .035, .8, .3, 5); b.sm('leaf', P, I, TRS((r.normal(0, .1), r.normal(0, .1), 0), (r.uniform(20, 75), 0, r.uniform(0, 360))), C=np.array([.30, .42, .17])*r.uniform(.8, 1.2))
done('tuft', b)
def flowers(seed, n=15, cols=((.98, .72, .16), (.96, .40, .30), (.98, .93, .88), (.93, .55, .62))):
    r = np.random.default_rng(seed); b = Out(); b.lat('vase', [(0, 0), (.050, 0), (.062, .02), (.070, .08), (.056, .16), (.050, .19), (.046, .19), (.052, .155), (.064, .08), (0, .02)], None, 36, smooth=True)
    for i in range(n):
        a = i*2.4; q = .02+.17*math.sqrt(i/n); top = np.array([q*math.cos(a), q*math.sin(a), .42+r.uniform(-.05, .07)-q*.45]); k = np.linspace(0, 1, 7)[:, None]; b.tube('stem', np.array([.02*math.cos(a), .02*math.sin(a), .10])*(1-k)+top*k+np.array([0, 0, .03])*k*(1-k), .0028, 6); c = np.array(cols[r.integers(len(cols))]); tl = math.degrees(math.atan2(q, .30)); M = TRS(tuple(top), (0, tl, math.degrees(a)))
        for ring, (np_, l, el) in enumerate(((11, .046, 14), (9, .038, 36), (7, .028, 58))):
            for j in range(np_): P, I = leaf(l, l*.52, -.5, .15, 5); b.sm('petal', P, I, M @ TRS((0, 0, .002*ring), (el+r.uniform(-6, 6), 0, 360*j/np_+ring*17)), C=np.clip(c*r.uniform(.88, 1.06), 0, 1))
        P, I = lume.icosphere(2); b.add('petal', (P*[.009, .009, .006], I, P), M @ TRS((0, 0, .006)), C=np.array([.55, .36, .10]))
        if i % 2: P, I = leaf(.10, .035, .6, .2); b.sm('leaf', P, I, TRS(tuple(top*.6+[0, 0, .07]), (30, 0, r.uniform(0, 360))), C=np.array([.30, .47, .20]))
    return b
done('flowers', flowers(2)); 
def curtain(w, h, folds, seed): P, I, _ = grid(folds*8, 24, (-w/2, w/2), (0, h)); x, z = P[:, 0].copy(), P[:, 1].copy(); ph = x/w*folds*2*np.pi; am = .055+.02*np.sin(x*3+seed); y = am*np.sin(ph+.5*np.sin(z*.8+seed))*(.65+.35*(1-z/h))+.012*np.sin(3*ph+z); return np.stack([y, x+.02*np.sin(z*1.4+x*2), z], 1), I
for k, (w, f) in enumerate(((.75, 8), (1.15, 11))): b = Out(); P, I = curtain(w, 3.32, f, k); b.sm('curtain', P, I); b.tube('steel', [(0, -w/2-.05, 3.36), (0, w/2+.05, 3.36)], .012, 8); done('curtain%d' % k, b)
b = Out(); b.box('woodb', (0, 0, .43), (.24, 1.1, .025), .015, seg=2); b.box('padt', (0, 0, .475), (.225, 1.08, .03), .025, seg=2); [b.box('graph', (0, y, .20), (.20, .025, .20), .01) for y in (-.85, .85)]; done('bench', b)
b = Out(); b.box('cream', (0, 0, 1.0), (1.30, .035, .97), .02, seg=2); b.box('woodb', (0, 0, 1.985), (1.33, .05, .022), .012); [b.box('steel', (x, 0, .02), (.03, .22, .018), .008) for x in (-1.1, 1.1)]; b.box('white', (0, -.055, 1.12), (1.22, .022, .075), .015)
for i in range(6): x = -.95+i*.34; b.lat('graph' if i % 2 else 'teal', [(0, 0), (.028, 0), (.030, .004), (.030, .012), (.018, .014), (0, .014)], TRS((x, -.077, 1.12), (90, 0, 0)), 20)
done('panel', b)
lume.save_asset(HERE+'/ward.npz', OBJ); print('total', sum(len(q['I']) for o in OBJ.values() for q in o))
