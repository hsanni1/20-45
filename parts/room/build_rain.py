"""Simulates the rain on the pane from -26 s to 14.0 s (then time stops), writes rain.npz. q python3 build_rain.py [--plot]
static drops: x z R kind-of-water birth death seed. runners: tracks at 60 Hz. then the flight of every bead into the hole, 16.9 .. 21.7 s"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, time, math, numpy as np, numba as nb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [ROOT+'/lume', ROOT, HERE]
Z0, Z1 = .1085, 1.404; LIGHTS = np.array([[-1.104, -.643], [-.597, .597], [.643, 1.104]]); CELL = .013; NX, NZ = 190, 112; CAP = 200000
SESS, BEAD, FILM = 0, 1, 2
@nb.njit(cache=True)
def _cell(x, z): return min(max(int((x+1.2)/CELL), 0), NX-1), min(max(int(z/CELL), 0), NZ-1)
@nb.njit(cache=True)
def _add(S, head, nxt, n, x, z, R, kind, t0, L):
    i = n[0]
    if i >= CAP: return -1
    S[i, 0] = x; S[i, 1] = z; S[i, 2] = R; S[i, 3] = kind; S[i, 4] = t0; S[i, 5] = 1e9; S[i, 6] = np.random.random(); S[i, 7] = L; cx, cz = _cell(x, z); nxt[i] = head[cx, cz]; head[cx, cz] = i; n[0] += 1; return i
@nb.njit(cache=True)
def _del(S, head, nxt, i, t):
    S[i, 5] = t; cx, cz = _cell(S[i, 0], S[i, 1]); j = head[cx, cz]
    if j == i: head[cx, cz] = nxt[i]; return
    while j >= 0:
        if nxt[j] == i: nxt[j] = nxt[i]; return
        j = nxt[j]
@nb.njit(cache=True)
def _near(S, head, nxt, x, z, R, gap):
    """index of a drop that touches a disc at x,z"""
    cx, cz = _cell(x, z); best = -1; bd = 1e9
    for a in range(max(cx-1, 0), min(cx+2, NX)):
        for b in range(max(cz-1, 0), min(cz+2, NZ)):
            j = head[a, b]
            while j >= 0:
                h = S[j, 7]*.5 if S[j, 3] == 2 else 0.; dz = max(abs(S[j, 1]-z)-h, 0.); d = math.hypot(S[j, 0]-x, dz)-S[j, 2]-R-gap
                if d < 0 and d < bd: bd = d; best = j
                j = nxt[j]
    return best
@nb.njit(cache=True)
def dens(x, z):
    """how much rain this bit of glass gets in our count: less where only the bent light will ever show it"""
    a = 1. if abs(x) < .9 else .45
    return a*(1. if z < .82 else max(.22, 1-(z-.82)*3.2))
@nb.njit(cache=True)
def simulate(seed, lights, T0, T1, dt, nrun_max, rate_imp, rate_start, forced, cover, KEEP):
    np.random.seed(seed); S = np.zeros((CAP, 8)); head = -np.ones((NX, NZ), np.int64); nxt = -np.ones(CAP, np.int64); n = np.zeros(1, np.int64)
    A = 0.
    for k in range(3): A += (lights[k, 1]-lights[k, 0])*(Z1-Z0)
    # what fell before: big ones first
    for q in range(cover.shape[0]):
        r0, r1, per = cover[q]; want = int(per*A)
        for k in range(want):
            l = np.random.random()*(lights[2, 1]-lights[0, 0])+lights[0, 0]; z = Z0+np.random.random()*(Z1-Z0); ok = False
            for m in range(3): ok |= (l > lights[m, 0]) and (l < lights[m, 1])
            if not ok or np.random.random() > dens(l, z): continue
            R = r0*(r1/r0)**np.random.random()
            if z-R < Z0+.001: continue
            bad = False
            for m in range(3): bad |= (abs(l-lights[m, 0]) < R+.0008) or (abs(l-lights[m, 1]) < R+.0008)
            if bad or _near(S, head, nxt, l, z, R, .0003+.10*R) >= 0: continue
            _add(S, head, nxt, n, l, z, R, 0, -1e9, 0.)
    # runners
    ns = int(round((T1-T0)/dt)); Q = np.zeros((nrun_max, 14)); live = np.zeros(nrun_max, np.bool_); nr = 0; tr = np.zeros((nrun_max, KEEP, 6), np.float32); born = np.zeros(nrun_max); dead = np.full(nrun_max, 1e9); fi = 0; every = int(round(1/60./dt))
    for s in range(ns+1):
        t = T0+s*dt
        # new rain
        want = rate_imp*A*dt; k = int(want)+(1 if np.random.random() < want-int(want) else 0); starts = np.zeros(8, np.int64)-1; nst = 0; stv = np.zeros(8)
        for q in range(k):
            x = np.random.random()*(lights[2, 1]-lights[0, 0])+lights[0, 0]; z = Z0+.002+np.random.random()*(Z1-Z0-.004); R = .0007*(3.2)**(np.random.random()**1.4); ok = False
            for m in range(3): ok |= (x > lights[m, 0]+R) and (x < lights[m, 1]-R)
            if not ok or np.random.random() > dens(x, z): continue
            j = _near(S, head, nxt, x, z, R, 0.)
            if j < 0: _add(S, head, nxt, n, x, z, R, 0, t, 0.)
            else:
                if S[j, 3] == 2: continue
                R2 = (S[j, 2]**3+R**3)**(1/3.); w = R**3/R2**3; nx, nz, sd, kd = S[j, 0]*(1-w)+x*w, S[j, 1]*(1-w)+z*w, S[j, 6], S[j, 3]; _del(S, head, nxt, j, t); i = _add(S, head, nxt, n, nx, nz, R2, 0, t, 0.)
                if i >= 0:
                    S[i, 6] = sd
                    if R2 > .0058+.0016*sd and nst < 8: starts[nst] = i; nst += 1
        # a big one loses its grip
        if np.random.random() < rate_start*dt and nst < 8:
            bj = -1; br = 0.
            for q in range(26):
                i = int(np.random.random()*n[0])
                if S[i, 5] > t and S[i, 3] == 0 and S[i, 1] > .18 and S[i, 2]*(1. if (abs(S[i, 0]) < .95 and S[i, 1] < .95) else .55) > br and S[i, 2] > .0022: br = S[i, 2]*(1. if (abs(S[i, 0]) < .95 and S[i, 1] < .95) else .55); bj = i
            if bj >= 0: starts[nst] = bj; nst += 1
        while fi < forced.shape[0] and t >= forced[fi, 0]:
            if nst < 8:
                x, z, R = forced[fi, 1], forced[fi, 2], forced[fi, 3]
                for g in range(6):
                    j = _near(S, head, nxt, x, z, R, .0002)
                    if j < 0: break
                    _del(S, head, nxt, j, t)
                i = _add(S, head, nxt, n, x, z, R, 0, t, 0.); starts[nst] = i; stv[nst] = forced[fi, 4]; nst += 1
            fi += 1
        for q in range(nst):
            i = starts[q]
            if nr >= nrun_max or i < 0 or S[i, 5] < 1e8: continue
            _del(S, head, nxt, i, t); u = Q[nr]; u[0] = S[i, 0]; u[1] = S[i, 1]; u[2] = S[i, 2]; u[3] = 0.; u[4] = u[0]; u[5] = 0; u[6] = 0.; u[7] = .003; u[8] = 0; u[9] = stv[q]; u[10] = S[i, 6]; u[11] = t; u[12] = 0; live[nr] = True; born[nr] = t; nr += 1
        # move them
        for r in range(nr):
            if not live[r]: continue
            u = Q[r]; R = u[2]; fc = u[9] > 0
            if u[5] > 0: # stuck for a while
                if np.random.random() < 1.25*dt*(1+4*(R > .0060)): u[5] = 0
            elif not fc and np.random.random() < dt*(1.9 if R < .0058 else .8): u[5] = 1
            slip = math.exp(.8*math.sin(u[1]*210+u[10]*40)+.55*math.sin(u[1]*540+u[10]*90)); vt = max(.045*((R/.0043)**2.2-.55), .006)*slip
            if fc: vt = u[9]*(.62+.38*slip)
            if u[5] > 0: vt = 0.
            u[3] += (vt-u[3])*min(dt/(.055 if vt > u[3] else .035), 1.); dz = u[3]*dt; u[1] -= dz; u[6] += dz
            u[8] += (-u[8]*dz/.03)+.42*math.sqrt(max(dz, 0)/.03)*(np.random.random()-.5)*.55; u[4] += u[8]*dz; u[0] += (u[4]-u[0])*min(dt/.045, 1.); u[12] += (min(u[3]/.045, 1.6)*3.6-u[12])*min(dt/.12, 1.)
            # swallow what lies in the way
            cx, cz = _cell(u[0], u[1])
            for a in range(max(cx-2, 0), min(cx+3, NX)):
                for b in range(max(cz-2, 0), min(cz+2, NZ)):
                    j = head[a, b]
                    while j >= 0:
                        jn = nxt[j]; Rs = S[j, 2]; h = S[j, 7]*.5 if S[j, 3] == 2 else 0.; ddz = S[j, 1]-u[1]; ddx = abs(S[j, 0]-u[0])
                        if ddx < R*.93+Rs*.6 and ddz+h > -(R*.96+Rs*.55) and ddz-h < R*.5 and (ddz/R)**2*.8+(ddx/(R+Rs*.6))**2 < 1.45:
                            _del(S, head, nxt, j, t); m = Rs**3*(1. if h == 0 else .5); R2 = min((R**3+m)**(1/3.), +.0068); w = m/(R**3+m); u[4] += (S[j, 0]-u[0])*math.sqrt(w)*.8; R = R2; u[2] = R; u[3] = max(u[3], .03)*(1+1.6*w)
                            if w > .04: u[5] = 0
                        j = jn
            for m in range(3):
                if u[4] > lights[m, 0]-.02 and u[4] < lights[m, 1]+.02: u[4] = min(max(u[4], lights[m, 0]+R), lights[m, 1]-R)
            # what stays behind
            if u[6] > u[7]:
                g = u[6]; u[6] = 0.; back = u[1]+R*(1.35+u[12])+g*.5
                if u[3] > .075 and np.random.random() < .45: L = .006+.014*np.random.random(); w = .0009+.0008*np.random.random(); _add(S, head, nxt, n, u[0], back+L*.5, w, 2, t+.02, L); u[7] = L+.003; R = max(R**3-.6*w*w*L, 1e-9)**(1/3.)
                else:
                    Rb = .0006+.0013*np.random.random()**2.2; u[7] = .0035+.010*np.random.random()+Rb; bx = u[0]+(np.random.random()-.5)*R*.35
                    if _near(S, head, nxt, bx, back, Rb, .0001) < 0: _add(S, head, nxt, n, bx, back, Rb, 1, t+.02, 0.)
                    R = max(R**3-1.15*Rb**3, 1e-9)**(1/3.)
                u[2] = R
            if u[1]-R < Z0-.001: live[r] = False; dead[r] = t
            elif R < .0032 and not fc: live[r] = False; dead[r] = t; i = _add(S, head, nxt, n, u[0], u[1], R, 0, t, 0.); S[i, 6] = u[10]
        if t >= -1e-9 and s % every == 0:
            f = int(round(t*60))
            if f < KEEP:
                for r in range(nr):
                    if live[r]: u = Q[r]; tr[r, f, 0] = u[0]; tr[r, f, 1] = u[1]; tr[r, f, 2] = u[2]; tr[r, f, 3] = u[3]; tr[r, f, 4] = u[12]; tr[r, f, 5] = u[8]
    return S[:n[0]], tr[:nr], born[:nr], dead[:nr], Q[:nr], live[:nr]
def plot(path, S, tr, t, x=(-1.0, 1.0), z=(.1, .8), k=1000):
    import cv2; w, h = int((x[1]-x[0])*k), int((z[1]-z[0])*k); im = np.full((h, w, 3), 30, np.uint8); a = (S[:, 4] <= t) & (S[:, 5] > t); sh = lambda X, Z: (int((X-x[0])*k*16), int((z[1]-Z)*k*16))
    for q in S[a]:
        if q[3] == 2: cv2.ellipse(im, (sh(q[0], q[1]), (int(q[2]*k*2), int(q[7]*k)), 0), (150, 190, 120), -1) if False else cv2.line(im, tuple(v//16 for v in sh(q[0], q[1]-q[7]/2)), tuple(v//16 for v in sh(q[0], q[1]+q[7]/2)), (150, 190, 120), max(1, int(q[2]*2*k)))
        else: cv2.circle(im, sh(q[0], q[1]), int(q[2]*k*16), (210, 200, 170) if q[3] == 0 else (120, 200, 230), -1, cv2.LINE_AA, 4)
    f = min(int(t*60), tr.shape[1]-1)
    for q in tr[:, f]:
        if q[2] > 0: cv2.circle(im, sh(q[0], q[1]), int(q[2]*k*16), (60, 60, 255), -1, cv2.LINE_AA, 4); cv2.line(im, tuple(v//16 for v in sh(q[0], q[1])), tuple(v//16 for v in sh(q[0], q[1]+q[2]*(1.35+q[4]))), (60, 60, 255), 2)
    cv2.imwrite(path, im)
def rain(seed=5):
    # time, x, z, R, speed: runners that have to be at a certain place: in the strip over the clock when time stops, and in the wide view
    F = np.array([[7.9, -.115, .60, .0056, .085], [8.9, .245, .74, .0058, .10], [9.5, -.41, .70, .0060, .12], [10.35, .055, .66, .0058, .11], [12.45, -.255, .245, .0058, .062], [12.95, -.485, .215, .0058, .058], [13.15, -.395, .262, .0060, .118], [13.30, -.150, .185, .0058, .055], [13.45, -.555, .20, .0056, .085]])
    cover = np.array([[.0046, .0066, 260.], [.0030, .0046, 1050.], [.0017, .0030, 2100.], [.0009, .0017, 2300.]])
    return simulate(seed, LIGHTS, -26., 14.0, 1/240., 900, 42., 2.4, F, cover, 842)
if __name__ == '__main__':
    t0 = time.time(); S, tr, born, dead, Q, live = rain(); print('simulated %.1fs: %d waters, %d runners, %d alive at the end' % (time.time()-t0, len(S), len(tr), live.sum()))
    k = (S[:, 5] > 0); S = S[k]; keep = dead > 0; tr = tr[keep]; born = born[keep]; dead = dead[keep]
    for t in (0, 9.6, 13.99): a = (S[:, 4] <= t) & (S[:, 5] > t); vis = a & (abs(S[:, 0]) < .97) & (S[:, 1] < .77); print('t', t, 'alive', a.sum(), 'in the wide view', vis.sum(), 'coverage %.3f' % ((np.pi*S[vis, 2]**2).sum()/(1.84*.66)), 'runners', (tr[:, min(int(t*60), 841), 2] > 0).sum(), 'moving', ((tr[:, min(int(t*60), 841), 3] > .01) & (tr[:, min(int(t*60), 841), 2] > 0)).sum())
    out = ROOT+'/out/room'
    if '--plot' in sys.argv:
        for t in (9.6, 13.99): plot('%s/pane_%05.2f.png' % (out, t), S, tr, t)
    np.savez(HERE+'/rain_sim.npz', S=S.astype(np.float64), tr=tr.astype(np.float32), born=born, dead=dead); print('done %.1fs' % (time.time()-t0))
