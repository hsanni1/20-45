"""Shapes of the clock, in millimetres (local frame: x right, y back, z up). Shared by the build scripts and the part."""
import numpy as np, math
ZC, YC, W, H, GAP, TH = 58., -5.5, 67., 32., .6, .36      # hinge height, card plane, card width, half height, gap, thickness
CX = 36.                                                  # card centres at +-CX
TW, THH = 72., 65.2                                       # what one card picture covers, mm
def rrect(hw, hz, zc, r, crown=0., nc=20, nx=24, nz=14):
    """rounded rectangle in the xz plane, counter-clockwise seen from the front (-y). (n,2), first point repeated at the end"""
    r = max(r, .05); L = []; q = np.linspace(0, np.pi/2, nc, endpoint=False)
    def side(a, b, n, ax):
        s = np.linspace(0, 1, n, endpoint=False)[:, None]; p = np.array(a)*(1-s)+np.array(b)*s; return p
    c = [(hw-r, -(hz-r)), (hw-r, hz-r), (-(hw-r), hz-r), (-(hw-r), -(hz-r))]
    for k in range(4):
        a = -np.pi/2+k*np.pi/2+q; L.append(np.c_[c[k][0]+r*np.cos(a), c[k][1]+r*np.sin(a)]); e = -np.pi/2+(k+1)*np.pi/2; n = c[(k+1) % 4]
        L.append(side((c[k][0]+r*math.cos(e), c[k][1]+r*math.sin(e)), (n[0]+r*math.cos(e), n[1]+r*math.sin(e)), nz if k % 2 == 0 else nx, k))
    P = np.vstack(L)
    if crown: P = P*np.c_[1+crown/hw*(1-np.clip(P[:, 1]/hz, -1, 1)**2), 1+crown/hz*(1-np.clip(P[:, 0]/hw, -1, 1)**2)]
    P[:, 1] += zc; return np.vstack([P, P[:1]])
def loft(R, flip=False):
    """R (m,n,3) rings -> P,I,UV with uv = arc length 0..1"""
    R = np.asarray(R, float); m, n = R.shape[:2]; mid = R[m//2]; u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]; u /= u[-1]; pr = R[:, n//8]; v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]; v /= v[-1]
    i = np.arange(m*n).reshape(m, n); a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; T = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    if flip: T = T[:, ::-1]
    return R.reshape(-1, 3), T, np.stack([np.tile(u, m), np.repeat(v, n)], 1)
def weldN(P, T, dec=4):
    """smooth normals that do not see UV seams"""
    P = np.asarray(P, float); _, inv = np.unique(np.round(P, dec), axis=0, return_inverse=True); inv = inv.reshape(-1); f = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); N = np.zeros((inv.max()+1, 3))
    for k in range(3): np.add.at(N, inv[T[:, k]], f)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20); return N[inv]
def ring(xz, y): return np.c_[xz[:, 0], np.broadcast_to(y, len(xz)), xz[:, 1]]
def box(c, h, b=.0):
    """box with chamfered edges. centre, half sizes"""
    c = np.asarray(c, float); h = np.asarray(h, float); P, T, N = [], [], []; k = 0
    def poly(V):
        nonlocal k
        V = np.asarray(V); n = np.cross(V[1]-V[0], V[2]-V[0]); n /= np.linalg.norm(n)+1e-12
        if np.dot(n, V.mean(0)) < 0: V = V[::-1]; n = -n
        P.append(V); N.append(np.tile(n, (len(V), 1))); T.extend([[k, k+i, k+i+1] for i in range(1, len(V)-1)]); k += len(V)
    e = h-b
    for a in range(3):
        u, v = (a+1) % 3, (a+2) % 3
        for s in (-1, 1):
            V = np.zeros((4, 3)); V[:, a] = s*h[a]; V[:, u] = np.array([-1, 1, 1, -1])*e[u]; V[:, v] = np.array([-1, -1, 1, 1])*e[v]; poly(V)
            if b > 0:
                for s2 in (-1, 1): V = np.zeros((4, 3)); V[:2, a] = s*h[a]; V[:2, u] = s2*e[u]; V[2:, a] = s*e[a]; V[2:, u] = s2*h[u]; V[[0, 3], v] = -e[v]; V[[1, 2], v] = e[v]; poly(V)
    if b > 0:
        for s in np.ndindex(2, 2, 2): q = np.array(s)*2-1; poly([[q[0]*h[0], q[1]*e[1], q[2]*e[2]], [q[0]*e[0], q[1]*h[1], q[2]*e[2]], [q[0]*e[0], q[1]*e[1], q[2]*h[2]]])
    return np.vstack(P)+c, np.array(T), np.vstack(N)
def join(L):
    P, T, N = [], [], []; k = 0
    for m in L: P.append(m[0]); T.append(np.asarray(m[1])+k); N.append(m[2]); k += len(m[0])
    return np.vstack(P), np.vstack(T), np.vstack(N)
# ------------------------------------------------------------ one flap. local (x, y, s): s = distance from the hinge, y = through the thickness (front -)
def leaf(nx=13, warp=.10, seed=0):
    b = .07; r = 1.6; hw = W/2; top = H; s = np.r_[GAP/2, 1.35, 1.36, 5.6, 5.61, np.linspace(8, top-r, 9), top-r+r*np.sin(np.linspace(0, np.pi/2, 9)[1:-1]), top]
    def half(q): return np.where(q < 1.355, hw+.9, np.where(q < 5.605, hw-1.7, np.where(q < top-r, hw, hw-r+np.sqrt(np.maximum(r*r-(q-(top-r))**2, 0)))))
    w = half(s); u = np.linspace(-1, 1, nx); m = len(s)
    def rows(ins): ss = np.clip(s, s[0]+ins, top-ins); ww = w-ins; return np.stack([ww[:, None]*u, np.zeros((m, nx)), np.repeat(ss[:, None], nx, 1)], -1)
    G = rows(b); i = np.arange(m*nx).reshape(m, nx); a, bb, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; Tq = np.concatenate([np.stack([a, bb, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    def side(y, sg):
        P = G.reshape(-1, 3).copy(); P[:, 1] = y; N = np.zeros_like(P); N[:, 1] = sg; UV = np.c_[(P[:, 0]+TW/2)/TW, (THH/2-sg*P[:, 2])/THH]; return P, (Tq if sg < 0 else Tq[:, ::-1]), N, UV
    loop = np.r_[i[0], i[1:, -1], i[-1, ::-1][1:], i[::-1, 0][1:]]; O = rows(0.).reshape(-1, 3)[loop]; In = G.reshape(-1, 3)[loop]; t = np.gradient(O, axis=0); t[0] = t[-1] = O[1]-O[-2]; n = np.c_[t[:, 2], 0*t[:, 0], -t[:, 0]]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    R = []; Nn = []
    for Q, y, nn in ((In, -TH/2, n*.25+[0, -1, 0]), (O, -TH/2+b, n), (O, TH/2-b, n), (In, TH/2, n*.25+[0, 1, 0])): q = Q.copy(); q[:, 1] = y; R.append(q); Nn.append(nn/np.linalg.norm(nn, axis=1, keepdims=True))
    P, T, _ = loft(R, flip=True); return dict(front=side(-TH/2, -1), back=side(TH/2, 1), rim=(P, T, np.vstack(Nn), np.zeros((len(P), 2))))
def bend(P, N, theta, phi, y0=0., z0=0., bow=0.):
    """turn a flap about its hinge: theta degrees (0 up, 180 hanging down), phi degrees the free end lags behind. bow: sideways bulge mm"""
    ss = np.linspace(0, H+.5, 49); a = np.radians(theta-phi*(ss/H)**1.3); yy = -np.r_[0, np.cumsum(.5*(np.sin(a[1:])+np.sin(a[:-1]))*np.diff(ss))]; zz = np.r_[0, np.cumsum(.5*(np.cos(a[1:])+np.cos(a[:-1]))*np.diff(ss))]
    s = P[:, 2]; A = np.interp(s, ss, a); ca, sa = np.cos(A), np.sin(A); d = P[:, 1]+(bow*(1-(P[:, 0]/(W/2))**2)*np.clip(s/H, 0, 1) if bow else 0)
    # normal of the sheet: local +y -> (0, cos a, sin a)
    Q = np.c_[P[:, 0], np.interp(s, ss, yy)+d*ca+y0, np.interp(s, ss, zz)+d*sa+z0]
    M = np.c_[N[:, 0], N[:, 1]*ca-N[:, 2]*sa, N[:, 1]*sa+N[:, 2]*ca]; return Q, M
