"""lets every sheet sink on to what lies below it: thin plate + gravity + its own folds and curls, never through another sheet. -> pile.npz"""
import numpy as np, math, os, numba as nb
from scipy.ndimage import maximum_filter
HERE = os.path.dirname(os.path.abspath(__file__)); q = math.radians
#  name, w, h, x, y, yaw, fold strength, curl
IT = [('water', .21, .297, -.165, -.030, 13, .16, .8), ('loan', .21, .297, -.150, -.055, -12, .10, .6), ('envelope', .22, .110, -.100, -.055, -5, 0, .25), ('kiteline', .21, .297, -.185, -.050, 4, .14, .8), ('final', .21, .297, -.190, -.030, 19, .15, 1.), ('parking', .21, .297, -.150, -.070, -4, .12, .9),
      ('clinic', .21, .297, -.175, -.050, -17, .16, 1.), ('council', .21, .297, -.170, -.055, 8, .12, .9), ('rc2', .06, .130, -.050, -.085, 24, 0, 5.), ('dental', .21, .297, -.150, -.040, -3, .16, 1.), ('rent', .21, .297, -.205, -.045, 13, .20, 1.2), ('energy', .21, .297, -.150, -.062, -6, .20, 1.3),
      ('rc1', .06, .170, -.262, -.075, 31, 0, 6.), ('note_rent', .076, .076, -.268, .030, 14, 0, 2.6), ('note_sleep', .076, .076, -.105, -.165, -13, 0, 2.6), ('note_mum', .076, .076, -.176, -.008, 7, 0, 3.0)]
def rect(cx, cy, w, h, yaw): c, s = math.cos(q(yaw)), math.sin(q(yaw)); p = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])/2; return p @ np.array([[c, s], [-s, c]])+[cx, cy]
OB = [rect(-.005, -.205, .080, .160, 20), rect(-.36, .17, .22, .09, 14), rect(-.300, -.160, .150, .012, 62), rect(.012, .057, .080, .068, 0), rect(.10, -.02, .15, .15, 0), rect(-.21, .22, .06, .06, 0)]
def inside(P, poly): e = np.roll(poly, -1, 0)-poly; return np.all([(e[i, 0]*(P[:, 1]-poly[i, 1])-e[i, 1]*(P[:, 0]-poly[i, 0])) > 0 for i in range(4)], 0)
def clear(w, h, x, y, yaw):
    u = np.linspace(-.5, .5, 41); g = np.stack(np.meshgrid(u*w, u*h), -1).reshape(-1, 2)
    for _ in range(400):
        c, s = math.cos(q(yaw)), math.sin(q(yaw)); P = g @ np.array([[c, s], [-s, c]])+[x, y]; push = np.zeros(2)
        for o in OB:
            k = inside(P, o)
            if k.any(): d = np.array([x, y])-P[k].mean(0); push += d/np.linalg.norm(d)
        if not push.any(): break
        x, y = np.array([x, y])+push*.0015
    return x, y
@nb.njit(cache=True)
def relax(z, lo, kx, ky, K, G, n):
    H, W = z.shape
    for it in range(n):
        for i in range(H):
            for j in range(W):
                g = 0.; d = 0.
                for a, c in ((-1, 1.), (0, -2.), (1, 1.)):
                    m = j-a
                    if 0 < m < W-1: r = z[i, m-1]-2*z[i, m]+z[i, m+1]-kx[i, m]; g += c*r; d += c*c
                    m = i-a
                    if 0 < m < H-1: r = z[m-1, j]-2*z[m, j]+z[m+1, j]-ky[m, j]; g += c*r; d += c*c
                for a in (0, 1):
                    for b in (0, 1):
                        p, r_ = i-a, j-b
                        if 0 <= p < H-1 and 0 <= r_ < W-1: t = z[p, r_]-z[p+1, r_]-z[p, r_+1]+z[p+1, r_+1]; g += 2*t*(1 if a == b else -1); d += 2
                v = z[i, j]-1.55*(K*g+G)/(K*d); z[i, j] = v if v > lo[i, j] else lo[i, j]
def main():
    X0, Y0, D = -.45, -.35, .0015; HM = np.zeros((440, 460)); gy, gx = np.mgrid[:440, :460]; dr = inside(np.c_[X0+gx.ravel()*D, Y0+gy.ravel()*D], rect(-.115, -.025, .299, .212, -9)).reshape(440, 460); HM[dr] = .0016; out = {}; r = np.random.default_rng(4)
    for i, (nm, w, h, x, y, yaw, fo, cu) in enumerate(IT):
        x, y = clear(w, h, x, y, yaw); st = .005 if w > .1 else .003; nx, ny = int(round(w/st))+1, int(round(h/st))+1; hx, hy = w/(nx-1), h/(ny-1); lx = np.linspace(-w/2, w/2, nx); ly = np.linspace(h/2, -h/2, ny); A, B = np.meshgrid(lx, ly); c, s = math.cos(q(yaw)), math.sin(q(yaw)); wx, wy = x+A*c-B*s, y+A*s+B*c
        Hm = maximum_filter(HM, 7); a, b = (wx-X0)/D, (wy-Y0)/D; ia, ib = a.astype(int), b.astype(int); lo = np.maximum.reduce([Hm[ib+m, ia+n] for m in (0, 1) for n in (0, 1)])+.00030; kx = np.full(A.shape, cu*r.uniform(-.5, .9)*hx*hx); ky = np.full(A.shape, cu*r.uniform(.2, 1.)*hy*hy)
        if fo:
            sg = r.choice([-1, 1])
            for f in (.099, .198): ky[int(round(f/hy))] += sg*fo*r.uniform(.7, 1.2)*hy
        cor = [(1, 1), (1, -1), (-1, 1), (-1, -1)]; cs = r.uniform(0, 1, 4)**2*(1.4 if w > .1 else .4)
        if nm == 'energy': cs = [.2, 1.6, .3, 1.5]
        for (sx, sy), k in zip(cor, cs): dd = np.hypot(A-sx*w/2, B-sy*h/2); t = np.exp(-(dd/.045)**2)*k*9; kx += t*hx*hx; ky += t*hy*hy
        z = lo.copy()+.002; load = 1+.35*(len(IT)-1-i) if w > .1 else 1; relax(z, lo, kx, ky, 4e-4/(hx*hx), .785*hx*hx*load*.8, 9000); f = np.linspace(0, 1, 700); fa, fb = np.meshgrid(f*(nx-1), f*(ny-1)); from scipy.ndimage import map_coordinates as mc; e = lambda Q: mc(Q, [fb.ravel(), fa.ravel()], order=1); ix = np.round((e(wx)-X0)/D).astype(int); iy = np.round((e(wy)-Y0)/D).astype(int); np.maximum.at(HM, (iy, ix), e(z)+.0001)
        out[nm+'_z'] = z.astype(np.float32); out[nm+'_m'] = np.array([w, h, x, y, yaw]); print('%-10s x %.3f y %.3f  z max %.1f mm mean %.1f' % (nm, x, y, z.max()*1e3, z.mean()*1e3))
    np.savez(HERE+'/pile.npz', names=np.array([i[0] for i in IT]), **out)
if __name__ == '__main__': main()
