"""Clear air: Rayleigh + Mie + ozone with multiple scattering (after Bruneton 2008, Hillaire 2020). km units. Everything is relative to a sun of irradiance 1 above the air."""
import numpy as np, numba as nb, math
RG, RT = 6360., 6460.
BR = np.array([5.802e-3, 13.558e-3, 33.1e-3]); BMS = 3.996e-3; BMA = .44e-3; BO = np.array([.650e-3, 1.881e-3, .085e-3]); HR, HM = 8., 1.2; G = .80
SUN0 = np.array([1.474, 1.8504, 1.91198])/1.8504          # colour of sunlight above the air
@nb.njit(fastmath=True, cache=True)
def dens(h, turb):
    h = max(h, 0.); return math.exp(-h/HR), turb*math.exp(-h/HM), max(0., 1-abs(h-25)/15)
@nb.njit(fastmath=True, cache=True)
def tau_to_top(h, mu, turb, n=60):
    r = RG+h; b = r*mu; D = b*b-r*r+RT*RT
    if b < 0 and b*b-r*r+RG*RG > 0: return 1e3, 1e3, 1e3
    L = -b+math.sqrt(max(D, 0.)); t0 = t1 = t2 = 0.; p = 0.
    for i in range(n):
        x1 = ((i+1)/n)**2*L; ds = x1-p; s = p+.5*ds; p = x1; hh = math.sqrt(r*r+s*s+2*s*b)-RG; a, m, o = dens(hh, turb)
        t0 += ds*(BR[0]*a+(BMS+BMA)*m+BO[0]*o); t1 += ds*(BR[1]*a+(BMS+BMA)*m+BO[1]*o); t2 += ds*(BR[2]*a+(BMS+BMA)*m+BO[2]*o)
    return t0, t1, t2
@nb.njit(fastmath=True, cache=True)
def lut_T(turb, nh=64, nm=256):
    T = np.zeros((nh, nm, 3))
    for i in range(nh):
        h = (i/(nh-1))**2*99.9
        for j in range(nm):
            u = j/(nm-1)*2-1; mu = math.copysign(u*u, u); a, b, c = tau_to_top(h, mu, turb); T[i, j, 0] = math.exp(-a); T[i, j, 1] = math.exp(-b); T[i, j, 2] = math.exp(-c)
    return T
@nb.njit(fastmath=True, cache=True)
def getT(T, h, mu, out):
    nh, nm, _ = T.shape; y = math.sqrt(min(max(h, 0.)/99.9, 1.))*(nh-1); u = math.copysign(math.sqrt(abs(mu)), mu); x = (u+1)*.5*(nm-1); i = min(int(y), nh-2); j = min(int(x), nm-2); fy = y-i; fx = x-j
    for k in range(3): out[k] = (T[i, j, k]*(1-fx)+T[i, j+1, k]*fx)*(1-fy)+(T[i+1, j, k]*(1-fx)+T[i+1, j+1, k]*fx)*fy
@nb.njit(fastmath=True, cache=True)
def pR(c): return 3/(16*math.pi)*(1+c*c)
@nb.njit(fastmath=True, cache=True)
def pM(c, g=G): return 3/(8*math.pi)*(1-g*g)*(1+c*c)/((2+g*g)*max(1+g*g-2*g*c, 1e-6)**1.5)
@nb.njit(fastmath=True, cache=True)
def lut_ms(T, turb, alb, n=32):
    M = np.zeros((n, n, 3)); ts = np.zeros(3); tg = np.zeros(3)
    for i in range(n):
        h = .02+(i/(n-1))**2*99.
        for j in range(n):
            mus = j/(n-1)*2-1; L2 = np.zeros(3); F = np.zeros(3); r = RG+h; ss = math.sqrt(max(0, 1-mus*mus)); nd = 0
            for a in range(8):
                for b in range(8):
                    ct = 1-2*(a+.5)/8; st = math.sqrt(1-ct*ct); ph = 2*math.pi*(b+.5)/8; dx, dz = st*math.cos(ph), ct; nd += 1; bb = r*dz; gd = bb*bb-r*r+RG*RG; hit = bb < 0 and gd > 0; Lm = (-bb-math.sqrt(gd)) if hit else (-bb+math.sqrt(bb*bb-r*r+RT*RT)); tr = np.ones(3); N = 24; p = 0.
                    for k in range(N):
                        x1 = ((k+1)/N)**2*Lm; ds = x1-p; s = p+.5*ds; p = x1; rr = math.sqrt(r*r+s*s+2*s*bb); hh = rr-RG; m_s = (r*mus+s*(dx*ss+dz*mus))/rr; A, B, O = dens(hh, turb); getT(T, hh, m_s, ts)
                        for q in range(3):
                            sc = BR[q]*A+BMS*B; ex = sc+BMA*B+BO[q]*O; e = math.exp(-ex*ds); w = tr[q]*(1-e)/max(ex, 1e-12); L2[q] += w*sc*ts[q]/(4*math.pi); F[q] += w*sc; tr[q] *= e
                    if hit:
                        rr = RG; m_s = (r*mus+Lm*(dx*ss+dz*mus))/rr
                        if m_s > 0:
                            getT(T, 0., m_s, tg)
                            for q in range(3): L2[q] += tr[q]*tg[q]*m_s*alb/math.pi
            for q in range(3): M[i, j, q] = L2[q]/nd/(1-F[q]/nd)
    return M
@nb.njit(fastmath=True, cache=True)
def getM(M, h, mus, out):
    n = M.shape[0]; y = math.sqrt(min(max(h-.02, 0.)/99., 1.))*(n-1); x = (mus+1)*.5*(n-1); i = min(int(y), n-2); j = min(int(x), n-2); fy = y-i; fx = x-j
    for k in range(3): out[k] = (M[i, j, k]*(1-fx)+M[i, j+1, k]*fx)*(1-fy)+(M[i+1, j, k]*(1-fx)+M[i+1, j+1, k]*fx)*fy
@nb.njit(fastmath=True, cache=True)
def march(T, M, turb, h0, d, sun, dist, N, L, Tr, gm, forward):
    """radiance scattered in along dist km from height h0 in direction d. L, Tr filled at the end"""
    r = RG+h0; bb = r*d[2]; ts = np.zeros(3); ms = np.zeros(3); c = d[0]*sun[0]+d[1]*sun[1]+d[2]*sun[2]; a_, b_ = pR(c), pM(c, gm); p = 0.
    for q in range(3): L[q] = 0; Tr[q] = 1
    for k in range(N):
        x1 = ((k+1)/N)**2*dist; ds = x1-p; s = p+.5*ds; p = x1; rr = math.sqrt(r*r+s*s+2*s*bb); hh = rr-RG; m_s = (r*sun[2]+s*c)/rr; A, B, O = dens(hh, turb); getT(T, hh, m_s, ts); getM(M, hh, m_s, ms)
        for q in range(3):
            sc = BR[q]*A+BMS*B; ex = sc+BMA*B+BO[q]*O; e = math.exp(-ex*ds); w = Tr[q]*(1-e)/max(ex, 1e-12); L[q] += w*(ts[q]*(BR[q]*A*a_+BMS*B*b_*forward)+ms[q]*sc); Tr[q] *= e
@nb.njit(fastmath=True, cache=True)
def sky(T, M, turb, h0, sun, W, H, gm, forward, N=56):
    """whole clear sky as an equirect picture (lume's column convention), and the transparency of the air to space"""
    S = np.zeros((H, W, 3)); X = np.zeros((H, W, 3)); d = np.zeros(3); L = np.zeros(3); Tr = np.zeros(3); r = RG+h0
    for y in range(H):
        th = (y+.5)/H*math.pi; dz = math.cos(th); st = math.sin(th); dz_ = max(dz, .0008); b = r*dz_; far = -b+math.sqrt(b*b-r*r+RT*RT)
        for x in range(W):
            ph = ((x+.5)/W-.5)*2*math.pi; d[0] = st*math.cos(ph); d[1] = st*math.sin(ph); d[2] = dz_; march(T, M, turb, h0, d, sun, far, N, L, Tr, gm, forward)
            for q in range(3): S[y, x, q] = L[q]; X[y, x, q] = Tr[q]
    return S, X
@nb.njit(fastmath=True, cache=True)
def aerial(T, M, turb, h0, sun, sunaz, na, ne, nd, dmax, gm, forward):
    """air between us and a cloud: (azimuth from the sun 0..180, elevation 0..90 squared, distance squared) -> in-scatter, transparency"""
    A = np.zeros((na, ne, nd, 3), np.float32); X = np.zeros((na, ne, nd, 3), np.float32); d = np.zeros(3); L = np.zeros(3); Tr = np.zeros(3)
    for i in range(na):
        az = sunaz+(i/(na-1))**1.5*math.pi
        for j in range(ne):
            el = (j/(ne-1))**2*.5*math.pi; el = max(el, .0008); d[0] = math.sin(az)*math.cos(el); d[1] = math.cos(az)*math.cos(el); d[2] = math.sin(el)
            for k in range(nd):
                s = (k/(nd-1))**2*dmax
                if s <= 0:
                    for q in range(3): X[i, j, k, q] = 1
                    continue
                march(T, M, turb, h0, d, sun, s, 24, L, Tr, gm, forward)
                for q in range(3): A[i, j, k, q] = L[q]; X[i, j, k, q] = Tr[q]
    return A, X
def make(turb, sun, alb=.25): T = lut_T(turb); return T, lut_ms(T, turb, alb)
