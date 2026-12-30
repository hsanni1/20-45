"""Small DSP kit for the sound of 20:45. numpy + scipy + numba, nothing sampled, nothing downloaded."""
import os, math, wave, numpy as np
from numba import njit
from scipy import signal as sg
from scipy.signal import oaconvolve, sosfilt
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import minimum_filter1d, maximum_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = HERE+'/cache'; os.makedirs(CACHE, exist_ok=True)
SR = 48000; DUR = 48.0; N = int(SR*DUR); PI2 = 2*np.pi
_N = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11}
def hz(s): return s if not isinstance(s, str) else 440.*2**((_N[s[:-1]]+12*(int(s[-1])+1)-69)/12)
def dB(x): return 10.**(np.asarray(x, float)/20.)
def rg(s): return np.random.default_rng(s if isinstance(s, tuple) else abs(int(s)))
def bus(n=N): return np.zeros((n, 2), np.float32)
def ns(t): return int(round(t*SR))
def cv(t, pts, kind='pchip'):
    """automation curve through (time, value) points"""
    p = np.array(pts, float); t = np.asarray(t, float)
    if kind == 'lin' or len(p) < 3: return np.interp(t, p[:, 0], p[:, 1])
    return PchipInterpolator(p[:, 0], p[:, 1])(np.clip(t, p[0, 0], p[-1, 0]))
def cvs(pts, n=N, t0=0., kind='pchip', step=48):
    """the same, for n samples from t0, computed coarsely and interpolated"""
    c = np.arange(0, n+step, step); return np.interp(np.arange(n), c, cv(t0+c/SR, pts, kind)).astype(np.float32)
def wob(n, rate, seed, step=48):
    """smooth random control signal, about -1..1, changing `rate` times a second"""
    r = rg(seed); m = int(n/SR*rate)+6; x = (np.arange(m)-2)/rate; y = np.clip(r.standard_normal(m)*.55, -1.3, 1.3); c = np.arange(0, n+step, step); return np.interp(np.arange(n), c, PchipInterpolator(x, y)(c/SR)).astype(np.float32)
def put(b, x, t, g=1., pan=0.):
    """add mono or stereo x to the bus so that its first sample lands on t"""
    i = ns(t); x = np.asarray(x)
    if x.ndim == 1: a = (np.clip(pan, -1, 1)+1)*np.pi/4; x = np.stack([x*math.cos(a), x*math.sin(a)], 1)*1.0
    elif pan: a = (np.clip(pan, -1, 1)+1)*np.pi/4; x = x*np.array([math.cos(a), math.sin(a)])*1.4142
    s = max(0, -i); e = min(len(x), len(b)-i)
    if e > s: b[i+s:i+e] += (x[s:e]*g).astype(b.dtype)
def panned(x, pan, g=1.):
    """mono x with moving pan (array) -> stereo"""
    a = (np.clip(pan, -1, 1)+1)*np.pi/4; return np.stack([x*np.cos(a)*g, x*np.sin(a)*g], 1).astype(np.float32)
def fade(x, a=0., b=0.):
    x = np.array(x, copy=True); n = len(x); na = min(ns(a), n); nb = min(ns(b), n)
    if na: w = .5-.5*np.cos(np.pi*np.arange(na)/na); x[:na] = (x[:na].T*w).T
    if nb: w = .5+.5*np.cos(np.pi*(np.arange(nb)+1)/nb); x[n-nb:] = (x[n-nb:].T*w).T
    return x
# ------------------------------------------------------------------ filters
def biq(k, f, q=.707, g=0.):
    A = 10**(g/40); w = PI2*min(f, SR*.49)/SR; c = math.cos(w); al = math.sin(w)/(2*q); sA = 2*math.sqrt(A)*al
    if k == 'hp': b = [(1+c)/2, -(1+c), (1+c)/2]; a = [1+al, -2*c, 1-al]
    elif k == 'lp': b = [(1-c)/2, 1-c, (1-c)/2]; a = [1+al, -2*c, 1-al]
    elif k == 'bp': b = [al, 0, -al]; a = [1+al, -2*c, 1-al]
    elif k == 'pk': b = [1+al*A, -2*c, 1-al*A]; a = [1+al/A, -2*c, 1-al/A]
    elif k == 'ls': b = [A*((A+1)-(A-1)*c+sA), 2*A*((A-1)-(A+1)*c), A*((A+1)-(A-1)*c-sA)]; a = [(A+1)+(A-1)*c+sA, -2*((A-1)+(A+1)*c), (A+1)+(A-1)*c-sA]
    elif k == 'hs': b = [A*((A+1)+(A-1)*c+sA), -2*A*((A-1)+(A+1)*c), A*((A+1)+(A-1)*c-sA)]; a = [(A+1)-(A-1)*c+sA, 2*((A-1)-(A+1)*c), (A+1)-(A-1)*c-sA]
    b = np.array(b)/a[0]; a = np.array(a)/a[0]; return np.r_[b, a]
def eq(x, *bands): return sosfilt(np.array([biq(*b) for b in bands]), x, axis=0).astype(np.float32)
def lp(x, f, o=2): return sosfilt(sg.butter(o, min(f, SR*.49), 'lp', fs=SR, output='sos'), x, axis=0)
def hp(x, f, o=2): return sosfilt(sg.butter(o, f, 'hp', fs=SR, output='sos'), x, axis=0)
def bp(x, a, b, o=2): return sosfilt(sg.butter(o, (a, min(b, SR*.49)), 'bp', fs=SR, output='sos'), x, axis=0)
@njit(cache=True, fastmath=True)
def _svf(x, fc, q, sr, mode):
    y = np.empty_like(x); a = 0.; b = 0.
    for i in range(len(x)):
        g = math.tan(math.pi*min(max(fc[i], 10.), .45*sr)/sr); k = 1./q[i]; a1 = 1./(1+g*(g+k)); a2 = g*a1; a3 = g*a2; v3 = x[i]-b; v1 = a1*a+a2*v3; v2 = b+a2*a+a3*v3; a = 2*v1-a; b = 2*v2-b
        y[i] = v2 if mode == 0 else k*v1 if mode == 1 else x[i]-k*v1-v2
    return y
def svf(x, fc, q=.8, mode='lp'):
    """filter with moving cutoff"""
    n = len(x); f = np.broadcast_to(np.asarray(fc, np.float64), (n,)).copy(); q = np.broadcast_to(np.asarray(q, np.float64), (n,)).copy(); m = {'lp': 0, 'bp': 1, 'hp': 2}[mode]; x = np.asarray(x, np.float64)
    return _svf(x, f, q, SR, m) if x.ndim == 1 else np.stack([_svf(x[:, c].copy(), f, q, SR, m) for c in range(x.shape[1])], 1)
# ------------------------------------------------------------------ noise
def white(n, seed, ch=1): x = rg(seed).standard_normal((n, ch) if ch > 1 else n).astype(np.float32); return x
def colored(n, pts, seed, ch=1):
    """gaussian noise whose spectrum follows (Hz, dB) points, rms 1"""
    m = sg.fft_next_fast_len(n) if hasattr(sg, 'fft_next_fast_len') else __import__('scipy.fft').fft.next_fast_len(n, True); f = np.fft.rfftfreq(m, 1/SR); p = np.array(pts, float); g = dB(np.interp(np.log2(np.maximum(f, 1)), np.log2(p[:, 0]), p[:, 1])).astype(np.float32); out = []
    for c in range(ch): x = rg((seed, c)).standard_normal(m).astype(np.float32); y = np.fft.irfft(np.fft.rfft(x)*g, m)[:n]; out.append((y/np.sqrt(np.mean(y*y))).astype(np.float32))
    return out[0] if ch == 1 else np.stack(out, 1)
# ------------------------------------------------------------------ modal synthesis: sums of ringing modes
@njit(cache=True, fastmath=True)
def _modal(L, R, f, al, ar, d, ph, sr):
    n = L.shape[0]
    for k in range(f.shape[0]):
        a = max(abs(al[k]), abs(ar[k]))
        if f[k] >= .46*sr or f[k] <= 0 or a < 1e-7: continue
        w = 2*np.pi*f[k]/sr; r = np.exp(-d[k]/sr); c = r*np.cos(w); s = r*np.sin(w); m = min(n, int(max(np.log(a/1e-6), 0.)/d[k]*sr)); x = np.cos(ph[k]); y = np.sin(ph[k])
        for i in range(m): L[i] += al[k]*y; R[i] += ar[k]*y; t = x*c-y*s; y = x*s+y*c; x = t
def modal(f, a, t60, n=None, contact=0., spread=0., seed=0, ph=None):
    """struck object: mode frequencies, amplitudes, decay times to -60 dB. contact = length of the blow (s): longer is softer. -> stereo"""
    f = np.atleast_1d(np.asarray(f, float)); K = len(f); a = np.broadcast_to(np.asarray(a, float), (K,)); t60 = np.broadcast_to(np.asarray(t60, float), (K,)); r = rg(seed)
    if n is None: n = ns(min(float(t60.max())*1.25+.01, 12.))
    g = spread*r.standard_normal(K); L = np.zeros(n); R = np.zeros(n); _modal(L, R, f, a*dB(g)*.7071, a*dB(-g)*.7071, 6.9078/t60, np.zeros(K) if ph is None else np.asarray(ph, float), SR); x = np.stack([L, R], 1)
    if contact > 0: m = max(int(contact*SR), 3); h = np.hanning(m+2)[1:-1]; x = oaconvolve(x, (h/h.sum())[:, None], axes=0)[:n]
    k = min(n//4, 240); x[n-k:] *= np.linspace(1, 0, k)[:, None]; return x
@njit(cache=True, fastmath=True)
def _grains(out, bank, idx, pos, gl, gr):
    m = bank.shape[1]; n = out.shape[0]
    for k in range(len(idx)):
        p = pos[k]; b = bank[idx[k]]
        if p < 0 or p >= n: continue
        for i in range(min(m, n-p)): out[p+i, 0] += b[i]*gl[k]; out[p+i, 1] += b[i]*gr[k]
def grains(out, bank, idx, t, g, pan):
    a = (np.clip(pan, -1, 1)+1)*np.pi/4; _grains(out, bank.astype(np.float32), np.asarray(idx, np.int64), np.round(np.asarray(t)*SR).astype(np.int64), (g*np.cos(a)).astype(np.float32), (g*np.sin(a)).astype(np.float32))
def poisson(rate, t0, t1, seed, step=.002):
    """event times with a rate (function of t, per second)"""
    r = rg(seed); t = np.arange(t0, t1, step); lam = np.broadcast_to(np.maximum(rate(t), 0)*step, t.shape); k = r.poisson(lam); return np.sort(np.repeat(t, k)+r.random(int(k.sum()))*step)
@njit(cache=True, fastmath=True)
def _bubbles(out, pos, f0, rise, d, gl, gr, sr):
    n = out.shape[0]
    for k in range(len(pos)):
        p = pos[k]; ph = 0.; m = int(min(7./d[k], .5)*sr); e = 1.; q = np.exp(-d[k]/sr); at = min(24., .25*sr/f0[k])
        for i in range(m):
            if p+i >= n: break
            ph += 2*np.pi*f0[k]*(1+rise[k]*i/sr)/sr; v = np.sin(ph)*e*min(1., i/at); e *= q
            if p+i >= 0: out[p+i, 0] += v*gl[k]; out[p+i, 1] += v*gr[k]
def bubbles(out, t, f, g, pan, seed=0, rise=.12, slow=1.):
    """air bubbles in water (van den Doel): each one a short sine that rises as it nears the surface"""
    r = rg(seed); f = np.asarray(f, float); d = (.0433*f+.0014*f**1.5)*slow; a = (np.clip(pan, -1, 1)+1)*np.pi/4; _bubbles(out, np.round(np.asarray(t)*SR).astype(np.int64), f, r.random(len(f))*rise*d*2, d, (g*np.cos(a)).astype(np.float64), (g*np.sin(a)).astype(np.float64), SR)
@njit(cache=True, fastmath=True)
def _read(x, pos):
    y = np.zeros((len(pos), 2), np.float32); n = x.shape[0]
    for i in range(len(pos)):
        p = pos[i]; j = int(p); u = p-j
        if 1 <= j < n-2:
            for c in range(2): a, b, d, e = x[j-1, c], x[j, c], x[j+1, c], x[j+2, c]; y[i, c] = b+.5*u*(d-a+u*(2*a-5*b+4*d-e+u*(3*(b-d)+e-a)))
    return y
def vari(x, speed):
    """tape: read stereo x with a changing speed (array)"""
    return _read(np.asarray(x, np.float32), np.cumsum(speed.astype(np.float64)))
# ------------------------------------------------------------------ rooms
def _bandsplit(n, edges, seed, corr):
    """noise in log-spaced bands with raised cosine borders. corr: how alike left and right are per band"""
    m = 2*n; f = np.maximum(np.fft.rfftfreq(m, 1/SR), 1.); lf = np.log2(f); X = [np.fft.rfft(rg((seed, c)).standard_normal(m)) for c in range(3)]; out = []
    for i in range(len(edges)+1):
        lo = np.ones_like(f) if i == 0 else np.clip((lf-np.log2(edges[i-1]))/.5+.5, 0, 1); hi = np.ones_like(f) if i == len(edges) else np.clip((np.log2(edges[i])-lf)/.5+.5, 0, 1); w = np.sin(lo*np.pi/2)*np.sin(hi*np.pi/2); k = corr[i]
        out.append(np.stack([np.fft.irfft((X[c]*math.sqrt(1-k)+X[2]*math.sqrt(k))*w, m)[:n] for c in (0, 1)], 1))
    return out
def reverb_ir(T, dur, pre=.02, build=.03, tilt=None, seed=1, er=None):
    """T: 9 decay times for octave bands (<90 .. >11k Hz). build: soft onset. er: list of (time, gain dB, pan, lowpass) early reflections"""
    n = ns(dur); t = np.arange(n)/SR; ed = [90, 180, 355, 710, 1400, 2800, 5600, 11200]; B = _bandsplit(n, ed, seed, [.75, .5, .25, .1, .03, 0, 0, 0, 0]); tilt = tilt or [0]*9; y = np.zeros((n, 2))
    for b, T6, g in zip(B, T, tilt): b = b/np.sqrt(np.mean(b*b)); bw = 1.; y += b*(np.exp(-6.9078*t/T6)*dB(g)/math.sqrt(T6))[:, None]*bw
    y *= ((1-np.exp(-t/build))**2)[:, None]; y /= np.sqrt((y**2).sum(0).mean())
    p = ns(pre); out = np.zeros((n+p, 2)); out[p:] = y
    for (te, g, pan, fc) in er or []: h = np.zeros((600, 2)); h[0] = math.cos((pan+1)*np.pi/4), math.sin((pan+1)*np.pi/4); put(out, lp(h, fc, 1), te, float(dB(g)))
    out[-ns(.05):] *= np.linspace(1, 0, ns(.05))[:, None]; return out.astype(np.float32)
_ir = {}
def ir(name):
    if name in _ir: return _ir[name]
    r = rg(77)
    if name == 'room':     # rented room 3.6 x 3.1 x 2.5 m, bed, books, damp wall: short and dull
        er = [(.0031+.0009*i+.0022*r.random()*i, -11-1.1*i, r.uniform(-.9, .9), 6500-330*i) for i in range(14)]; x = reverb_ir([.55, .46, .38, .33, .30, .27, .22, .16, .1], .7, .008, .004, [2, 1, 0, 0, -1, -3, -6, -10, -16], 3, er)
    elif name == 'hall':   # huge soft hall without walls
        er = [(.021+.013*i+.012*r.random(), -15-.9*i, (-1)**i*r.uniform(.3, .95), 4200-240*i) for i in range(12)]; x = reverb_ir([3.2, 3.8, 4.1, 4.1, 3.7, 2.9, 1.9, 1.1, .6], 5.5, .032, .055, [-6, -2.5, -.5, 0, 0, -1, -3.5, -7, -13], 5, er)
    elif name == 'chamber': x = reverb_ir([1.5, 1.6, 1.6, 1.5, 1.4, 1.1, .8, .5, .3], 2.2, .012, .02, [-4, -1, 0, 0, -1, -3, -7, -12, -18], 7, [(.011+.007*i, -14-i, (-1)**i*.6, 4000) for i in range(8)])
    elif name == 'city':   # street canyons, far away, through rain
        er = [(.09+.11*i+.05*r.random(), -9-1.7*i, r.uniform(-.8, .8), 1500-90*i) for i in range(9)]; x = reverb_ir([2.4, 2.6, 2.4, 2.0, 1.5, .9, .5, .3, .2], 3., .05, .12, [0, 0, 0, -1, -4, -10, -18, -30, -40], 9, er)
    elif name == 'valley': # outdoors after: few soft echoes, short tail
        er = [(.12+.17*i+.06*r.random(), -13-2.2*i, r.uniform(-.9, .9), 2600-200*i) for i in range(8)]; x = reverb_ir([1.6, 1.8, 2., 1.9, 1.7, 1.3, .8, .4, .2], 2.6, .03, .09, [-6, -3, 0, 0, -1, -4, -9, -16, -24], 11, er)
    _ir[name] = x; return x
def rev(x, name, g=1.):
    x = np.asarray(x); x = np.stack([x, x], 1)*.7071 if x.ndim == 1 else x; y = oaconvolve(x, ir(name), axes=0); return ((y[:len(x)] if len(x) >= N else y)*g).astype(np.float32)
# ------------------------------------------------------------------ measuring and mastering
_K1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285, 1., -1.69065929318241, .73248077421585]); _K2 = np.array([1., -2., 1., 1., -1.99004745483398, .99007225036621])
def loud(x, win=.4, hop=.1):
    """K-weighted loudness of blocks (BS.1770-4) -> times, LUFS"""
    y = sosfilt(np.stack([_K1, _K2]), np.asarray(x, float), axis=0); c = np.r_[0, np.cumsum((y**2).sum(1))]; w = ns(win); i = np.arange(0, len(x)-w+1, ns(hop)); p = (c[i+w]-c[i])/w; return (i+w/2)/SR, -.691+10*np.log10(np.maximum(p, 1e-12))
def integrated(x):
    _, l = loud(x); l = l[l > -70]
    if not len(l): return -99.
    m = lambda v: 10*np.log10(np.mean(10**(v/10))); return float(m(l[l > m(l)-10]))
def lra(x): _, l = loud(x, 3., .1); l = l[l > -70]; g = 10*np.log10(np.mean(10**(l/10)))-20; l = l[l > g]; return float(np.percentile(l, 95)-np.percentile(l, 10))
def tpeak(x): return float(20*np.log10(max(np.abs(sg.resample_poly(np.asarray(x, np.float32), 4, 1, axis=0)).max(), 1e-9)))
def limit_gain(x, ceil=-1.3, look=.005, rel=.16):
    """gain curve of a look-ahead true peak limiter"""
    u = np.abs(sg.resample_poly(np.asarray(x, np.float32), 4, 1, axis=0)).max(1); u = maximum_filter1d(u, 9)[:4*len(x)].reshape(-1, 4).max(1); g = np.minimum(1, dB(ceil)/np.maximum(u, 1e-9)); k = ns(look); g = minimum_filter1d(g, 2*k+1); g = _release(g, math.exp(-1/(rel*SR))); h = np.hanning(2*k+3)[1:-1]; h /= h.sum(); return np.convolve(np.pad(g, k, mode='edge'), h, 'valid')
@njit(cache=True)
def _release(g, c):
    y = np.empty_like(g); s = 1.
    for i in range(len(g)): s = min(g[i], 1-(1-s)*c); y[i] = s
    return y
def write(path, x):
    """24 bit wav with dither"""
    r = rg(1); x = np.asarray(x, np.float64); q = np.round(x*8388607+(r.random(x.shape)-r.random(x.shape))*.5*(np.abs(x) > 0)); q = np.clip(q, -8388608, 8388607).astype('<i4'); b = q.reshape(-1, 1).view(np.uint8)[:, :3].tobytes()
    with wave.open(path, 'wb') as w: w.setnchannels(x.shape[1]); w.setsampwidth(3); w.setframerate(SR); w.writeframes(b)
def read(path):
    with wave.open(path) as w: n, c = w.getnframes(), w.getnchannels(); b = np.frombuffer(w.readframes(n), np.uint8).reshape(-1, 3)
    a = np.zeros((len(b), 4), np.uint8); a[:, 1:] = b; return (a.view('<i4').reshape(-1, c)/2147483648.).astype(np.float64)
