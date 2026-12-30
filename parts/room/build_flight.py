"""Flight of the water from the pane into the hole. reads rain_sim.npz, writes rain.npz (everything room.py needs). q python3 build_flight.py"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
import sys, os, time, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [ROOT+'/lume', ROOT, HERE]
from film import layout as L
from lume import fbm
from scipy.spatial import cKDTree
HZ = 60.; TA, TB = 16.8, 21.7; YG = .5706
def main():
    t0 = time.time(); z = np.load(HERE+'/rain_sim.npz'); S, tr = z['S'], z['tr']; r = np.random.default_rng(11)
    S = S[S[:, 5] > 6.]                                   # the window is not in the picture before 7 s
    end = (S[:, 5] > 14.) & (S[:, 4] <= 14.); f = tr[:, 840]; ru = np.flatnonzero(f[:, 2] > 0)
    # bodies that will fly: static drops, then runners
    X = np.vstack([np.c_[S[end, 0], S[end, 1], S[end, 2], S[end, 3]], np.c_[f[ru, 0], f[ru, 1], f[ru, 2], np.full(len(ru), 3)]]); src = np.r_[np.flatnonzero(end), -1-ru]; big = (X[:, 2] > .0014) & (X[:, 0] > -.95) & (X[:, 0] < 1.0) & ((X[:, 1] < .80) | ((X[:, 2] > .0036) & (X[:, 1] < 1.1)))
    n = len(X); P = np.stack([X[:, 0], np.full(n, YG), X[:, 1]], 1); hc0 = L.hole(18.6)[0]; d = np.linalg.norm(P-hc0, axis=1); rel = np.minimum(17.0+2.7*(d-.55)+r.random(n)**1.3*1.15, 20.7); rad = X[:, 2]*.60*1.38*np.where(X[:, 3] == 2, 1.5, 1.); rad *= 1+1.5*r.random(n)**9; way = np.where(r.random(n) < .33, r.uniform(20, 48, n), 0); ns = int(round((TB-TA)*HZ))+1
    # the vanguard: leaves first, unseen, and hangs round the hole on our side of it, until the pull takes everything
    q = np.flatnonzero(big & (X[:, 1] < .75)); van = r.choice(q, 480, replace=False); hero = np.zeros(n, bool); hero[van] = True; rel[van] = 16.95+.5*r.random(480); rad[van] = np.exp(r.normal(np.log(.0029), .42, 480)).clip(.0014, .0078)/1.35; a = r.uniform(0, 2*np.pi, 480); q = .25+.42*r.random(480)**.8; wp = np.zeros((n, 3)); wp[van] = np.stack([.085+1.05*q*np.cos(a), .02+.62*q*np.sin(a)-.06, .27+r.normal(0, .13, 480)], 1); wp[van, 2] = wp[van, 2].clip(.05, .62); wp[van, 1] = wp[van, 1].clip(-.42, .45)
    idx = np.flatnonzero(big); m = len(idx); p = P[idx].copy(); v = np.zeros((m, 3)); R = rad[idx].copy(); re = rel[idx]; al = np.ones(m, bool); own = r.uniform(.6, 1.5, m); lift = r.normal(0, .5, (m, 3)); pos = np.zeros((ns, m, 3), np.float32); rr = np.zeros((ns, m), np.float32); hit = np.full((ns, m), -9., np.float32); lh = np.full(m, -9.); merges = 0
    for s in range(ns):
        t = TA+s/HZ; pos[s] = p; rr[s] = np.where(al, R, 0); hit[s] = lh; hc, rs = L.hole(t); a = np.array([.10, -.16, 1.]); a /= np.linalg.norm(a)
        g = al & (t > re); i = np.flatnonzero(g)
        if len(i) == 0: continue
        e = p[i]-hc; D = np.linalg.norm(e, axis=1); er = e/D[:, None]; tq = np.cross(a, er); tq /= np.maximum(np.linalg.norm(tq, axis=1, keepdims=True), 1e-6)
        U = (.085+.10*float(L.sm(17.2, 18.8, t))+1.15*float(L.sm(18.7, 20.7, t))**1.6)*own[i]*(.55/np.maximum(D, .10))**(.35+.6*float(L.sm(18.8, 20.5, t))); k = np.clip(1.15-(D-rs*1.2)/.62, 0, 1); psi = np.radians(way[idx][i]*(1-float(L.sm(19.9, 20.8, t)))+12+62*k*(1-.55*float(L.sm(19.6, 20.9, t))))
        flat = -a*((er @ a)*(.42*np.clip(1-D/.55, 0, 1)))[:, None]     # near the hole they settle towards the plane of the disc
        nq = p[i]*3.2+[0, 0, .15*t]; w = np.stack([fbm(nq+o, 2, seed=k2+3) for k2, o in enumerate((0, 11.3, 27.1))], 1)
        u = U[:, None]*(-er*np.cos(psi)[:, None]+tq*np.sin(psi)[:, None]+flat+w*.7+lift[i]*.22*np.clip(D/.5, 0, 1)[:, None]); hh = hero[idx[i]]; kk = float(1-L.sm(18.5, 19.7, t)); u = np.where(hh[:, None], u*(1-kk)+kk*((wp[idx[i]]-p[i])/max(18.7-t, .55)+.05*w+.10*tq), u); tau = .42-.25*float(L.sm(18.8, 20.4, t)); v[i] += (u-v[i])*(1-math.exp(-1/HZ/tau)); p[i] += v[i]/HZ
        dead = i[np.linalg.norm(p[i]-hc, axis=1) < rs*1.35]; al[dead] = False
        # touch and join
        i = np.flatnonzero(al & (t > re+.25))
        if len(i) > 1:
            q = cKDTree(p[i]).query_pairs(2*np.max(R[i]), output_type='ndarray')
            for j, k in q:
                j, k = i[j], i[k]
                if al[j] and al[k] and np.sum((p[j]-p[k])**2) < (.92*(R[j]+R[k]))**2:
                    if R[j] < R[k]: j, k = k, j
                    V0, V1 = R[j]**3, R[k]**3; w1 = V1/(V0+V1); p[j] = p[j]*(1-w1)+p[k]*w1; v[j] = v[j]*(1-w1)+v[k]*w1; R[j] = min((V0+V1)**(1/3), .011); al[k] = False; merges += 1
                    if w1 > .06: lh[j] = t
    np.savez(HERE+'/rain.npz', S=S.astype(np.float32), tr=tr[(tr[:, :, 2] > 0).any(1)], X=X.astype(np.float32), src=src, rel=rel.astype(np.float32), rad=rad.astype(np.float32), idx=idx, pos=pos, rr=rr, hit=hit, runs=np.flatnonzero((tr[:, :, 2] > 0).any(1)), seed=r.random(n).astype(np.float32))
    print('%d waters at 14 s, %d fly, %d merges, %.1fs' % (n, m, merges, time.time()-t0))
    for t in (17.6, 18.6, 19.4, 20.1, 20.6, 21.2):
        s = int((t-TA)*HZ); D = np.linalg.norm(pos[s]-L.hole(t)[0], axis=1); a = rr[s] > 0; fl = a & (re < t); print(t, 'alive', a.sum(), 'flying', fl.sum(), 'dist pct', np.round(np.percentile(D[fl], [5, 25, 50, 75, 95]), 2) if fl.any() else '', 'y<0:', (pos[s][fl, 1] < 0).sum(), 'Rmax %.4f' % rr[s].max())
main()
