"""Shapes of water on glass. Local axes: x across, y = away from the glass (bulge, towards the street), z up. The flat back lies in y = 0. Size 1 = footprint radius.
sessile(): drops that sit. solved from the linear Young-Laplace equation with gravity on an irregular contact line, then bent to a true contact angle.
runner(): head with a tail that thins out upwards. film(): long thin strip of water.
Every shape shares its topology with a sphere of the same volume, so morph(k) walks from drop to floating bead."""
import numpy as np
def _solve(R, th, B, K=9):
    """phi with lap(phi) = -(1+B*(-z)), phi = 0 on the contact line r = R(th). least squares with harmonic functions"""
    m = 160; t = np.linspace(0, 2*np.pi, m, endpoint=False); r = np.interp(t, th, R, period=2*np.pi); x, z = r*np.cos(t), r*np.sin(t)
    part = lambda x, z: -(x*x+z*z)/4-B*(-z)*(x*x+z*z)/8
    def basis(x, z):
        c = x+1j*z; out = [np.ones_like(x)]
        for k in range(1, K+1): q = c**k; out += [q.real, q.imag]
        return np.stack(out, -1)
    co = np.linalg.lstsq(basis(x, z), -part(x, z), rcond=None)[0]; return lambda x, z: part(x, z)+basis(x, z) @ co
def _rings(nr, nt):
    """disc topology: centre + nr rings of nt points (front), then the back: its own copy of the rim + centre"""
    i = lambda r, a: 1+(r-1)*nt+a % nt; T = []
    for a in range(nt): T.append([0, i(1, a+1), i(1, a)])
    for r in range(1, nr):
        for a in range(nt): T += [[i(r, a), i(r, a+1), i(r+1, a+1)], [i(r, a), i(r+1, a+1), i(r+1, a)]]
    nf = 1+nr*nt; bi = lambda r, a: nf+(r-1)*nt+a % nt; c = nf+2*nt
    for a in range(nt): T += [[bi(1, a), bi(1, a+1), bi(2, a+1)], [bi(1, a), bi(2, a+1), bi(2, a)], [bi(2, a), bi(2, a+1), c]]
    return np.array(T, np.uint32), nf
def _normals(P, T, weld=None):
    n = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); N = np.zeros_like(P)
    for k in range(3):
        for a in range(3): N[:, a] += np.bincount(T[:, k], n[:, a], len(P))
    if weld is not None: s = N[weld[0]]+N[weld[1]]; N[weld[0]] = s; N[weld[1]] = s
    return N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
def _volume(P, T): return abs(np.einsum('ij,ij->i', P[T[:, 0]], np.cross(P[T[:, 1]], P[T[:, 2]])).sum())/6
def _finish(F, nr, nt, morphs):
    """F: front points (1+nr*nt, 3). returns list of (P, N) for each morph value, T, and the radius of the sphere of equal volume"""
    T, nf = _rings(nr, nt); rim = F[1+(nr-1)*nt:]; c = rim.mean(0); P0 = np.vstack([F, rim, c+(rim-c)*.55, c[None]]).astype(float); P0[nf:, 1] = 0
    # orient outwards
    if np.einsum('ij,ij->i', P0[T[:, 0]]-P0.mean(0), np.cross(P0[T[:, 1]]-P0[T[:, 0]], P0[T[:, 2]]-P0[T[:, 0]])).sum() < 0: T = T[:, ::-1].copy()
    V = _volume(P0-P0.mean(0), T); rs = (3*V/(4*np.pi))**(1/3); th = np.arctan2(rim[:, 2]-c[2], rim[:, 0]-c[0]); th = np.linspace(th[0], th[0]+2*np.pi*(1 if ((th[1]-th[0]+np.pi) % (2*np.pi)-np.pi) > 0 else -1), nt, endpoint=False)
    # sphere with the same topology: front rings cover polar angle 0..pe seen from +y, the back the rest
    pe = 2.05; ring = [np.array([[0, 1., 0]])]
    for r in range(1, nr+1): p = pe*(r/nr); ring.append(np.stack([np.sin(p)*np.cos(th), np.full(nt, np.cos(p)), np.sin(p)*np.sin(th)], 1))
    ring.append(ring[-1].copy()); p = (pe+np.pi)/2+.12; ring.append(np.stack([np.sin(p)*np.cos(th), np.full(nt, np.cos(p)), np.sin(p)*np.sin(th)], 1)); ring.append(np.array([[0, -1., 0]])); S = np.vstack(ring)
    ctr = np.array([P0[:nf, 0].mean(), 0, P0[:nf, 2].mean()]); weld = (np.arange(1+(nr-1)*nt, nf), np.arange(nf, nf+nt)); out = []
    for m in morphs:
        # the free drop hangs a little off the glass towards the room (-y)
        C = ctr*(1-m)+np.array([0, 0, 0])*m; Q = S*rs+C; P = P0*(1-m)+Q*m
        if m < .02: N = _normals(P, T)
        else: N = _normals(P, T, weld)
        if m > .98: N = S.copy()
        v = _volume(P-P.mean(0), T); P = (P-C)*(V/max(v, 1e-12))**(1/3)+C if m > .02 else P; out.append((P.astype(np.float32), N.astype(np.float32)))
    return out, T, rs
def sessile(seed, irr=.12, elong=1.12, angle=58., B=.7, nr=6, nt=26, morphs=(0,)):
    """irr: roughness of the contact line, elong: taller than wide, angle: contact angle at the rim, B: sag"""
    r = np.random.default_rng(seed); th = np.linspace(0, 2*np.pi, 240, endpoint=False); lr = np.zeros(240)
    for k in range(2, 9): lr += irr*r.normal()/k**1.15*np.cos(k*th+r.uniform(0, 6.28))
    R = np.exp(lr); x, z = R*np.cos(th)/np.sqrt(elong), R*np.sin(th)*np.sqrt(elong); x *= 1+.10*B*np.clip(-z, -1, 1); R = np.hypot(x, z); a = np.unwrap(np.arctan2(z, x)); o = np.argsort(a % (2*np.pi)); R = np.interp(th, (a % (2*np.pi))[o], R[o], period=2*np.pi); R /= np.sqrt((R*R).mean())
    f = _solve(R, th, B); tt = np.linspace(0, 2*np.pi, nt, endpoint=False); Rt = np.interp(tt, th, R, period=2*np.pi); rho = np.sin(np.pi/2*np.linspace(0, 1, nr+1)**.92); X = [[0., 0.]]
    for q in rho[1:]: X += list(np.stack([q*Rt*np.cos(tt), q*Rt*np.sin(tt)], 1))
    X = np.array(X); g = np.stack(np.meshgrid(np.linspace(-1.6, 1.6, 90), np.linspace(-1.6, 1.6, 90)), -1).reshape(-1, 2); ins = np.hypot(g[:, 0], g[:, 1]) < np.interp(np.arctan2(g[:, 1], g[:, 0]), th, R, period=2*np.pi); pm = f(g[ins, 0], g[ins, 1]).max(); ph = np.clip(f(X[:, 0], X[:, 1])/pm, 0, 1); ph[-nt:] = 0
    Rc = 1/np.sin(np.radians(min(angle, 89))); h = np.sqrt(Rc*Rc-(1-ph))-np.sqrt(Rc*Rc-1); return _finish(np.stack([X[:, 0], h, X[:, 1]], 1), nr, nt, morphs)
def strip(seed, w, H, z, wob=0., nx=9, morphs=(0,)):
    """loft along z: half width w(z), height H(z), rows z from bottom to top. closed round ends come from w -> 0"""
    r = np.random.default_rng(seed); n = len(z); u = np.linspace(-1, 1, nx); cx = np.zeros(n)
    if wob:
        for k in (1, 2, 3): cx += wob*r.normal()/k*np.sin(k*np.pi*(z-z[0])/(z[-1]-z[0])*1.3+r.uniform(0, 6.28))
        cx -= np.interp(0, z, cx)
    P = np.stack([cx[:, None]+w[:, None]*u, H[:, None]*np.sqrt(np.clip(1-u*u, 0, 1))**1.0*np.ones((n, 1)), np.repeat(z[:, None], nx, 1)], -1); i = np.arange(n*nx).reshape(n, nx); a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    F = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]); Pf = P.reshape(-1, 3); Pb = Pf.copy(); Pb[:, 1] = 0; T = np.vstack([F, F[:, ::-1]+len(Pf)]).astype(np.uint32); Pa = np.vstack([Pf, Pb]); N = np.vstack([_normals(Pf, F.astype(np.uint32)), np.tile([0, -1., 0], (len(Pb), 1))])
    keep = np.linalg.norm(np.cross(Pa[T[:, 1]]-Pa[T[:, 0]], Pa[T[:, 2]]-Pa[T[:, 0]]), axis=1) > 1e-9; T = T[keep]
    n1 = np.cross(Pa[T[:, 1]]-Pa[T[:, 0]], Pa[T[:, 2]]-Pa[T[:, 0]]); fl = np.einsum('ij,ij->i', n1, N[T].mean(1));
    if (fl < 0).mean() > .5: T = T[:, ::-1].copy()
    V = _volume(Pa-Pa.mean(0), T); return [(Pa.astype(np.float32), N.astype(np.float32))], T, (3*V/(4*np.pi))**(1/3)
def runner(seed, tail, nz=34, nx=11):
    """running drop: round heavy head (radius 1), tail `tail` head radii long"""
    r = np.random.default_rng(seed); s = np.r_[np.linspace(0, 1, 13)[:-1]**1.0*1.35, 1.35+np.linspace(0, 1, nz-12)**1.15*(tail+.02)]; z = s-1.0; hd = np.sqrt(np.clip(1-np.clip(z, -1, 1)**2, 0, 1)); wt = .20+.07*np.sin(z*2.1+r.uniform(0, 6))+.05*np.sin(z*4.7+r.uniform(0, 6)); top = 1.35+tail-1.0+.02
    k = np.clip((z+.05)/1.35, 0, 1); k = k*k*(3-2*k); w = np.where(z < 0, hd, (1-k)*1.0+k*wt); e = np.clip((top-z)/.5, 0, 1); w = w*np.sqrt(np.clip(1-(1-e)**2, 0, 1)); H = np.where(z < 0, .74*hd**.9, 0)+np.where(z >= 0, .74*w*(1-.45*k), 0); w[0] = H[0] = 1e-3; w[-1] = H[-1] = 1e-3; return strip(seed, w, H, z, .10*min(tail/4, 1), nx)
def film(seed, L=8., h=.35, nz=22, nx=7):
    """strip of water, half width about 1, length L, bulges where it wants to bead up"""
    r = np.random.default_rng(seed); z = (np.linspace(-1, 1, nz)); z = np.sign(z)*(1-(1-abs(z))**1.25)*L/2; w = 1+.22*np.sin(z*1.7+r.uniform(0, 6))+.16*np.sin(z*3.3+r.uniform(0, 6)); e = np.clip((L/2-abs(z))/.9, 0, 1); w = w*np.sqrt(np.clip(1-(1-e)**2, 0, 1)); w[[0, -1]] = 1e-3; H = h*w*(1+.25*np.sin(z*1.7+1)); H[[0, -1]] = 1e-3; return strip(seed, w, H, z, .5, nx)
def bead(sub=2):
    from lume import icosphere
    P, T = icosphere(sub); return P, P.copy(), T
if __name__ == '__main__':
    for k in range(4): o, T, rs = sessile(k, morphs=(0, .3, 1)); print('sessile', len(T), 'rs %.3f' % rs, 'h %.2f' % o[0][0][:, 1].max(), [round(float(_volume(p-p.mean(0), T)), 3) for p, _ in o])
    o, T, rs = runner(1, 5); print('runner', len(T), rs); o, T, rs = film(1); print('film', len(T), rs)
