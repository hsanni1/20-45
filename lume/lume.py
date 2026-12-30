"""lume: the film's own path tracer (Embree + ISPC + OIDN). Units: metres, +z up, colours linear, radiance arbitrary (exposure in post).
See GUIDE.md for the full manual."""
import ctypes as C, numpy as np, os, json, math, time
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
_L = C.CDLL(os.path.join(HERE, 'build', 'liblume.so'))
F = C.c_float; I = C.c_int
class CMat(C.Structure):
    _fields_ = [('base', F*3), ('rough', F), ('metal', F), ('spec', F), ('coat', F), ('coatRough', F), ('trans', F), ('glass', F), ('ior', F), ('thin', I),
        ('emit', F*3), ('light', I), ('absorb', F*3), ('flags', I), ('tBase', I), ('tRough', I), ('tBump', I), ('tEmit', I), ('tAlpha', I), ('tNormal', I), ('tTrans', I), ('tMetal', I),
        ('bumpAmt', F), ('uvSx', F), ('uvSy', F), ('uvOx', F), ('uvOy', F), ('proj', I), ('projS', F), ('sheen', F), ('nScale', F), ('nAmt', F), ('nbScale', F), ('nbAmt', F),
        ('hueVar', F), ('valVar', F), ('satVar', F), ('roughVar', F), ('irid', F), ('iridScale', F), ('kind', I), ('uvRot', F), ('p', F*16)]
class CLight(C.Structure):
    _fields_ = [('type', I), ('c', F*3), ('u', F*3), ('r', F), ('v', F*3), ('area', F), ('n', F*3), ('two', I), ('L', F*3), ('spot', F)]
class CCam(C.Structure):
    _fields_ = [(k, F*3) for k in ('o0','x0','y0','z0','o1','x1','y1','z1','po','px','py','pz')] + [('aperture', F), ('focus0', F), ('focus1', F), ('blades', I), ('bladeRot', F), ('pano', I), ('shutter', F), ('squeeze', F)]
class CHole(C.Structure):
    _fields_ = [('c', F*3), ('rs', F), ('ax', F*3), ('rin', F), ('ex', F*3), ('rout', F), ('reach', F), ('gain', F), ('phase', F), ('opac', F), ('hot', F*3), ('thick', F), ('warm', F*3), ('swirl', F), ('cool', F*3), ('dopp', F), ('grain', F), ('ringGain', F), ('turb', F), ('seed', F)]
assert [_L.lm_sizes(i) for i in range(4)] == [C.sizeof(x) for x in (CMat, CLight, CCam, CHole)]
_L.lm_new.restype = C.c_void_p
def _p(a, t=F): return None if a is None else a.ctypes.data_as(C.POINTER(t))
def _f(a, shape=None):
    if a is None: return None
    a = np.ascontiguousarray(a, np.float32); return a.reshape(shape) if shape else a
def _v3(x): return (F*3)(*[float(i) for i in (x if np.ndim(x) else (x, x, x))])
CAM, SEC, SHADOW = 1, 2, 4   # visibility bits: camera rays, bounce rays, shadow rays
def m34(M):
    M = np.asarray(M, np.float32); 
    if M.shape[-2:] == (4, 4): M = M[..., :3, :]
    return np.ascontiguousarray(M.reshape(-1, 12))
def srgb(h):
    """'#rrggbb' or 0..1 sRGB triple -> linear rgb"""
    if isinstance(h, str): h = h.lstrip('#'); h = [int(h[i:i+2], 16)/255 for i in (0, 2, 4)]
    h = np.asarray(h, float); return tuple(np.where(h <= .04045, h/12.92, ((h+.055)/1.055)**2.4))
class Scene:
    def __init__(self, threads=2):
        self.c = C.c_void_p(_L.lm_new(threads)); self._tex = {}; self._mats = {}; self._md = {}; self.shutter = .5; self.fps = 24; self._cam = None; self._sig = None
        self._o = dict(max_diff=2, max_iter=14, clamp=12., clamp_direct=60., ambient=(0, 0, 0), mask=0., drop_in=0, time=0., min_rough=.05, cut=0, env_nee=0); self._buf = {}; self.nproto = 0; self.partinfo = []; self._texsize = {}
    # ---- textures ----
    def tex(self, src, srgb=True):
        """image path or HxWx(3|4) uint8 array in RGB order. srgb=False for heights, roughness, normals."""
        if isinstance(src, int): return src
        key = (src, srgb) if isinstance(src, str) else None
        if key and key in self._tex: return self._tex[key]
        a = self._img(src); i = _L.lm_tex(self.c, a.ctypes.data_as(C.c_void_p), a.shape[1], a.shape[0], int(srgb)); self._texsize[i] = a.shape
        if key: self._tex[key] = i
        return i
    @staticmethod
    def _img(src):
        if isinstance(src, str):
            a = cv2.imread(src, cv2.IMREAD_UNCHANGED)
            if a is None: raise FileNotFoundError(src)
            if a.dtype == np.uint16: a = (a >> 8).astype(np.uint8)
            if a.ndim == 2: a = np.repeat(a[..., None], 3, 2)
            a = a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]
        else: a = np.asarray(src)
        if a.dtype != np.uint8: a = np.clip(a*255+.5, 0, 255).astype(np.uint8)
        if a.ndim == 2: a = np.repeat(a[..., None], 3, 2)
        if a.shape[2] == 3: a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
        return np.ascontiguousarray(a)
    def tex_update(self, i, src): a = self._img(src); assert a.shape == self._texsize[i]; _L.lm_tex_update(self.c, i, a.ctypes.data_as(C.c_void_p))
    # ---- materials ----
    _MD = dict(base=(.8, .8, .8), rough=.5, metal=0., spec=.5, coat=0., coat_rough=.05, trans=0., glass=0, ior=1.5, thin=0, emit=(0, 0, 0), light=-1, absorb=(0, 0, 0), base_tex=None, rough_tex=None, bump_tex=None, emit_tex=None, alpha_tex=None, normal_tex=None, trans_tex=None, metal_tex=None,
        bump=.001, uv=(1, 1), uv_off=(0, 0), uv_rot=0., proj='uv', tile=1., sheen=0., noise_scale=5., noise=0., nbump_scale=50., nbump=0., hue_var=0., val_var=0., sat_var=0., rough_var=0., irid=0., irid_scale=3., kind='uber', p=(), vcol=False, vcol_emit=False, drop=False, cam_emit=False, flat=False, one_sided=False)
    def _cmat(self, d):
        m = CMat(); bad = set(d) - set(self._MD)
        if bad: raise KeyError('unknown material keys %s; known: %s' % (sorted(bad), sorted(self._MD)))
        d = {**self._MD, **d}; base = d['base']; t = lambda k, s: -1 if d[k] is None else self.tex(d[k], s)
        if isinstance(base, str) and not base.startswith('#'): d['base_tex'] = base; base = (1, 1, 1)
        if isinstance(base, str): base = srgb(base)
        em = d['emit']; em = srgb(em) if isinstance(em, str) else em
        m.base = _v3(base); m.rough = d['rough']; m.metal = d['metal']; m.spec = d['spec']; m.coat = d['coat']; m.coatRough = d['coat_rough']; m.trans = d['trans']; m.glass = float(d['glass']); m.ior = d['ior']; m.thin = int(d['thin']); m.emit = _v3(em); m.light = d['light']; m.absorb = _v3(d['absorb'])
        m.tBase = t('base_tex', True); m.tRough = t('rough_tex', False); m.tBump = t('bump_tex', False); m.tEmit = t('emit_tex', True); m.tNormal = t('normal_tex', False); m.tTrans = t('trans_tex', False); m.tMetal = t('metal_tex', False)
        m.tAlpha = -2 if d['alpha_tex'] == 'base' else t('alpha_tex', False); m.bumpAmt = d['bump'] if m.tNormal < 0 else (d['bump'] if d['bump'] != .001 else 1.); m.uvSx, m.uvSy = d['uv'] if np.ndim(d['uv']) else (d['uv'], d['uv']); m.uvOx, m.uvOy = d['uv_off']; m.uvRot = d['uv_rot']
        m.proj = {'uv': 0, 'box': 1, 'world': 2}[d['proj']]; m.projS = d['tile']; m.sheen = d['sheen']; m.nScale = d['noise_scale']; m.nAmt = d['noise']; m.nbScale = d['nbump_scale']; m.nbAmt = d['nbump']; m.hueVar = d['hue_var']; m.valVar = d['val_var']; m.satVar = d['sat_var']; m.roughVar = d['rough_var']; m.irid = d['irid']; m.iridScale = d['irid_scale']
        m.kind = {'uber': 0, 'water': 1}[d['kind']]; p = list(d['p']) + [0]*(16-len(d['p'])); m.p = (F*16)(*p); m.flags = 1*bool(d['vcol']) | 2*bool(d['drop']) | 4*bool(d['cam_emit']) | 8*bool(d['flat']) | 16*bool(d['one_sided']) | 64*bool(d['vcol_emit'])
        if m.tAlpha != -1: self._o['cut'] = 1
        return m
    def mat(self, name=None, **kw):
        m = self._cmat(kw); i = _L.lm_mat(self.c, C.byref(m)); self._md[i] = dict(kw)
        if name: self._mats[name] = i
        return i
    def mat_update(self, i, **kw):
        if isinstance(i, str): i = self._mats[i]
        self._md[i].update(kw); m = self._cmat(self._md[i]); _L.lm_mat_update(self.c, i, C.byref(m))
    # ---- geometry ----
    def proto(self, parts, quality=1):
        """parts: list of dicts P(n,3) I(m,3) mat=id [N=(n,3)|'smooth'|None] [UV=(n,2)] [C=(n,3|4) 0..1 or uint8 sRGB] [P1=(n,3) end of shutter] [mask=bits]. returns proto id"""
        if isinstance(parts, dict): parts = [parts]
        pid = _L.lm_proto(self.c); self.nproto += 1; ids = []
        for q in parts:
            P = _f(q['P'], (-1, 3)); T = np.ascontiguousarray(q['I'], np.uint32).reshape(-1, 3); N = q.get('N', None)
            if isinstance(N, str): N = smooth_normals(P, T) if N == 'smooth' else None
            N = _f(N); UV = _f(q.get('UV')); P1 = _f(q.get('P1')); col = q.get('C')
            if col is not None:
                col = np.asarray(col); col = col if col.dtype == np.uint8 else np.clip(col*255+.5, 0, 255).astype(np.uint8)
                if col.shape[1] == 3: col = np.hstack([col, np.full((len(col), 1), 255, np.uint8)])
                col = np.ascontiguousarray(col)
            mat = q['mat']; mat = self._mats[mat] if isinstance(mat, str) else mat; md = self._md.get(mat, {})
            mask = q.get('mask', (CAM | SEC) if md.get('glass') or md.get('cam_emit') else 7)
            assert len(T) == 0 or T.max() < len(P), 'index out of range'
            ids.append(_L.lm_part(self.c, pid, len(P), _p(P), _p(P1), _p(N), _p(UV), None if col is None else col.ctypes.data_as(C.POINTER(C.c_uint32)), len(T), T.ctypes.data_as(C.POINTER(C.c_uint32)), None, mat, C.c_uint(mask))); self.partinfo.append((pid, len(P), len(T)))
        _L.lm_proto_commit(self.c, pid, quality); self.last_parts = ids; return pid
    def deform(self, part, P, P1=None, N='smooth', I=None, UV=None):
        """move the vertices of a part (id from S.last_parts after proto(quality=0))"""
        P = _f(P); 
        if isinstance(N, str): N = smooth_normals(P, np.asarray(I, np.uint32)) if I is not None else None
        _L.lm_part_update(self.c, part, _p(P), _p(_f(P1)), _p(_f(N)), _p(_f(UV)))
    def place(self, proto, M=None, M1=None, tint=None, mask=7):
        """instance of a proto. M: 4x4 (at shutter open), M1: at shutter close. returns handle"""
        M = np.eye(4) if M is None else M; return self.scatter(proto, np.asarray(M)[None], None if M1 is None else np.asarray(M1)[None], None if tint is None else np.asarray(tint).reshape(1, -1), mask)
    def scatter(self, proto, Ms, Ms1=None, tint=None, mask=7):
        """many instances: Ms (n,4,4) or (n,3,4). tint (n,3) colour multiplier or (n,4) with a 0..1 seed used by hue_var etc."""
        X = m34(Ms); X1 = None if Ms1 is None else m34(Ms1); n = len(X)
        if tint is not None:
            tint = np.asarray(tint, np.float32)
            if tint.shape[1] == 3: tint = np.hstack([tint, np.random.default_rng(7).random((n, 1), np.float32)])
            tint = np.ascontiguousarray(tint, np.float32)
        return _L.lm_inst(self.c, proto, n, _p(X), _p(X1), _p(tint), C.c_uint(mask))
    def move(self, h, M, M1=None, tint=None):
        """new transform(s) for a handle from place/scatter"""
        X = m34(M); X1 = None if M1 is None else m34(M1); tint = _f(tint); _L.lm_inst_update(self.c, h, len(X), _p(X), _p(X1), _p(tint))
    def show(self, h, on=True, mask=7): _L.lm_inst_mask(self.c, h, C.c_uint(mask if on else 0))
    def load(self, path, mats, quality=1, only=None):
        """asset .npz written by bx.export or save_asset -> {object name: proto id}. mats: {material name: id or name}"""
        out = {}; 
        for name, parts in load_asset(path).items():
            if only and name not in only: continue
            out[name] = self.proto([{**q, 'mat': mats[q['mat']] if q['mat'] in mats else mats['*']} for q in parts], quality)
        return out
    # ---- light ----
    def _light(self, l, idx=None):
        if idx is None: return _L.lm_light(self.c, C.byref(l))
        _L.lm_light_update(self.c, idx, C.byref(l)); return idx
    def quad_light(self, c, u, v, L, two=False, visible=True, spot=0., idx=None, emit_mesh=True):
        """rectangle c +- u +- v (half extents), emits along u x v with radiance L (rgb)"""
        u = np.asarray(u, float); v = np.asarray(v, float); c = np.asarray(c, float); n = np.cross(u, v); a = np.linalg.norm(n); l = CLight(); l.type = 0; l.c = _v3(c); l.u = _v3(u); l.v = _v3(v); l.n = _v3(n/a); l.area = 4*a; l.L = _v3(L); l.two = int(two); l.spot = spot; new = idx is None; i = self._light(l, idx)
        if new and visible and emit_mesh:
            m = self.mat(base=(0, 0, 0), emit=L, light=i, one_sided=not two, spec=0.); P = np.array([c-u-v, c+u-v, c+u+v, c-u+v]); h = self.place(self.proto(dict(P=P, I=[[0, 1, 2], [0, 2, 3]], mat=m, mask=CAM | SEC))); self._lm = getattr(self, '_lm', {}); self._lm[i] = (m, h)
        elif not new and i in getattr(self, '_lm', {}): self.mat_update(self._lm[i][0], emit=L)
        return i
    def sphere_light(self, c, r, L, visible=True, idx=None):
        l = CLight(); l.type = 1; l.c = _v3(c); l.r = r; l.area = 4*math.pi*r*r*.5; l.L = _v3(L); l.n = _v3((0, 0, 1)); new = idx is None; i = self._light(l, idx); self._lm = getattr(self, '_lm', {})
        if new and visible: P, T = icosphere(3); m = self.mat(base=(0, 0, 0), emit=L, light=i, spec=0.); h = self.place(self.proto(dict(P=P, I=T, N=P, mat=m, mask=CAM | SEC)), TRS(c, s=r)); self._lm[i] = (m, h)
        elif not new and i in self._lm: self.mat_update(self._lm[i][0], emit=L); self.move(self._lm[i][1], TRS(c, s=r))
        return i
    def env(self, img, rot=0., gain=1., which='both'):
        """equirect HxWx3 float array (row 0 = straight up; columns run -x, -y at 1/4, +x in the middle, +y at 3/4, i.e. column = (atan2(y,x)/2pi+.5)*W) or .exr/.hdr/.npy path. which: both|seen|light"""
        if isinstance(img, str): img = np.load(img) if img.endswith('.npy') else cv2.imread(img, cv2.IMREAD_UNCHANGED)[..., ::-1]
        a = np.ascontiguousarray(img, np.float32); _L.lm_env(self.c, {'both': 3, 'seen': 1, 'light': 2}[which], _p(a), a.shape[1], a.shape[0], F(rot+.5), F(gain))
    def sun(self, dir=None, E=(3, 2.7, 2.2), angle=.53, vis=2000.):
        """dir points TO the sun; E = irradiance rgb; angle = diameter in degrees (bigger = softer); vis = brightness of the disc itself (x E)"""
        if dir is None: _L.lm_sun(self.c, 0, _v3(0), _v3(0), F(0), F(0)); return
        _L.lm_sun(self.c, 1, _v3(dir), _v3(E), F(math.radians(angle/2)), F(vis))
    def fog(self, density=0., height=50., z0=0., colour=(.5, .6, .8), sun=(1, .8, .6), g=.7, max_dist=4000.):
        """height fog with real sun shafts: density per metre at z0, falls off over `height`; colour = ambient in-scatter radiance, sun = sun in-scatter strength"""
        _L.lm_fog(self.c, F(density), F(height), F(z0), _v3(colour), _v3(sun), F(g), F(max_dist))
    def haze(self, density=0., colour=(1, 1, 1)): _L.lm_haze(self.c, F(density), _v3(colour))
    def opts(self, **kw):
        """max_diff (diffuse bounces) max_iter clamp clamp_direct ambient mask drop_in time min_rough env_nee (1 = sample the sky directly, for skies with small bright parts)"""
        assert not set(kw) - set(self._o), kw; self._o.update(kw)
    # ---- camera ----
    def camera(self, eye, target, fov=60., up=(0, 0, 1), roll=0., aperture=0., focus=None, eye1=None, target1=None, fov1=None, roll1=None, focus1=None, prev=None, pano=False, blades=0, squeeze=1., up1=None):
        """fov: horizontal degrees. aperture: lens RADIUS in metres (human eye .002, cinema .01-.02). focus: distance (default |target-eye|). *1 = values at shutter close"""
        self._cam = dict(eye=eye, target=target, fov=fov, up=up, roll=roll, aperture=aperture, focus=focus, eye1=eye1, target1=target1, fov1=fov1, roll1=roll1, focus1=focus1, prev=prev, pano=pano, blades=blades, squeeze=squeeze, up1=up1)
    def _axes(self, eye, target, fov, up, roll, asp):
        e = np.asarray(eye, float); z = np.asarray(target, float)-e; z /= np.linalg.norm(z); x = np.cross(z, up); 
        if np.linalg.norm(x) < 1e-6: x = np.cross(z, (0, 1, 0))
        x /= np.linalg.norm(x); y = np.cross(x, z); r = math.radians(roll); x, y = x*math.cos(r)+y*math.sin(r), y*math.cos(r)-x*math.sin(r); t = math.tan(math.radians(fov)/2); return e, x*t, y*t/asp, z
    def _setcam(self, w, h):
        k = self._cam; asp = w/h; c = CCam(); a = self._axes(k['eye'], k['target'], k['fov'], k['up'], k['roll'], asp)
        b = a if k['eye1'] is None and k['target1'] is None else self._axes(k['eye1'] if k['eye1'] is not None else k['eye'], k['target1'] if k['target1'] is not None else k['target'], k['fov1'] or k['fov'], k['up1'] if k['up1'] is not None else k['up'], k['roll1'] if k['roll1'] is not None else k['roll'], asp)
        p = k['prev']; p = a if p is None else self._axes(p['eye'], p['target'], p.get('fov', k['fov']), p.get('up', k['up']), p.get('roll', 0.), asp)
        c.o0, c.x0, c.y0, c.z0 = [_v3(q) for q in a]; c.o1, c.x1, c.y1, c.z1 = [_v3(q) for q in b]; c.po, c.px, c.py, c.pz = [_v3(q) for q in p]
        d = k['focus'] or float(np.linalg.norm(np.asarray(k['target'], float)-np.asarray(k['eye'], float))); c.focus0 = d; c.focus1 = k['focus1'] or d; c.aperture = k['aperture']; c.blades = k['blades']; c.pano = int(k['pano']); c.shutter = self.shutter; c.squeeze = k['squeeze']; _L.lm_camera(self.c, C.byref(c)); self._pix = 2*math.tan(math.radians(k['fov'])/2)/w if not k['pano'] else 2*math.pi/w
    def hole(self, centre=None, rs=.02, axis=(0, 0, 1), xaxis=(1, 0, 0), rin=None, rout=None, reach=None, gain=0., phase=0., opac=1., hot=(1, .93, .8), warm=(1, .62, .22), cool=(.55, .2, .06), swirl=2.5, doppler=.6, grain=1., seed=0.):
        """bends camera rays round a Schwarzschild radius rs at centre, with an accretion disc rin..rout (gain = brightness, 0 = no disc)"""
        if centre is None: _L.lm_hole(self.c, None); return
        h = CHole(); h.c = _v3(centre); h.rs = rs; h.ax = _v3(axis); h.ex = _v3(xaxis); h.rin = rin or rs*3; h.rout = rout or rs*12; h.reach = reach or rs*30; h.gain = gain; h.phase = phase; h.opac = opac; h.hot = _v3(hot); h.warm = _v3(warm); h.cool = _v3(cool); h.swirl = swirl; h.dopp = doppler; h.grain = grain; h.seed = seed; _L.lm_hole(self.c, C.byref(h))
    # ---- render ----
    def render(self, w=640, h=360, spp=16, seed=0, denoise=True, quality=1, crop=None, fast_build=False):
        """returns dict rgb(h,w,3 linear float, denoised) raw alb nrm depth mv(2) id"""
        o = self._o; _L.lm_opts(self.c, o['max_diff'], o['max_iter'], F(o['clamp']), F(o['clamp_direct']), _v3(o['ambient']), F(o['mask']), int(o['drop_in']), F(o['time']), F(o['min_rough']), int(o['cut']), int(o['env_nee'])); self._setcam(w, h)
        t0 = time.time(); _L.lm_commit(self.c, int(fast_build)); t1 = time.time(); k = (w, h)
        if k not in self._buf: self._buf[k] = [np.zeros((h, w, n), np.float32) for n in (3, 3, 3, 4, 3)]
        r, a, n, x, d = self._buf[k]; x0, y0, x1, y1 = crop or (0, 0, w, h); _L.lm_render(self.c, w, h, spp, seed, F(self._pix), _p(r), _p(a), _p(n), _p(x), x0, y0, x1, y1); t2 = time.time()
        if denoise: _L.lm_denoise(self.c, w, h, _p(r), _p(a), _p(n), _p(d), quality)
        self.t = dict(build=t1-t0, trace=t2-t1, denoise=time.time()-t2, mpaths=(x1-x0)*(y1-y0)*spp/1e6); return dict(rgb=d if denoise else r, raw=r, alb=a, nrm=n, depth=x[..., 0], mv=x[..., 1:3], id=x[..., 3])
    def still(self, path, w=640, h=360, spp=16, exposure=0., look='film', seed=0, quality=2, bloom=.04, **kw):
        """render, denoise, grade, save. returns the uint8 RGB picture"""
        q = self.render(w, h, spp, seed, True, quality, **kw); im = grade(q['rgb'], exposure, look, bloom); os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); cv2.imwrite(path, im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); print('%s %dx%d %d spp: build %.2fs trace %.2fs denoise %.2fs' % (os.path.basename(path), w, h, spp, self.t['build'], self.t['trace'], self.t['denoise']), flush=True); return im
# ------------------------------------------------------------------ helpers
_AI = np.array([[.856627153315983, .137318972929847, .11189821299995], [.0951212405381588, .761241990602591, .0767994186031903], [.0482516061458583, .101439036467562, .811302368396859]], np.float32)
_AO = np.linalg.inv(np.array([[.899796955911611, .11142098895748, .11142098895748], [.0871996192028351, .875575586156966, .0871996192028349], [.013003424885555, .0130034248855548, .801379391839686]], np.float64).astype(np.float64)).astype(np.float32)
def _agx_curve(x):
    x2 = x*x; x4 = x2*x2; return 15.5*x4*x2 - 40.14*x4*x + 31.96*x4 - 6.868*x2*x + .4298*x2 + .1191*x - .00232
def grade(rgb, exposure=0., look='film', bloom=.04, sat=None, contrast=None):
    """linear float -> uint8 display picture with an AgX style film curve"""
    x = np.maximum(rgb, 0).astype(np.float32)*(2.**exposure)
    if bloom > 0:
        h, w = x.shape[:2]; s = cv2.resize(np.minimum(x, 60), (max(8, w//4), max(8, h//4)), interpolation=cv2.INTER_AREA); b = sum(cv2.GaussianBlur(s, (0, 0), w/4*k)*q for k, q in ((.004, .45), (.014, .3), (.05, .25))); x = x*(1-bloom)+cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)*bloom
    y = x @ _AI; y = np.clip((np.log2(np.maximum(y, 1e-10))+12.47393)/16.5, 0, 1); y = _agx_curve(y); sa, co = {'film': (1.22, 1.16), 'flat': (1., 1.), 'punch': (1.4, 1.3)}[look]; sa = sat or sa; co = contrast or co
    y = np.maximum(y, 0)**co; l = (y @ np.array([.2126, .7152, .0722], np.float32))[..., None]; y = l+(y-l)*sa; y = y @ _AO; return (np.clip(y, 0, 1)*255+.5).astype(np.uint8)
def smooth_normals(P, T, crease=None):
    """area weighted vertex normals"""
    P = np.asarray(P, np.float32); T = np.asarray(T).reshape(-1, 3); n = np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]); N = np.zeros_like(P)
    for k in range(3):
        for a in range(3): N[:, a] += np.bincount(T[:, k], n[:, a], len(P))
    return N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)
def TRS(t=(0, 0, 0), r=(0, 0, 0), s=1., order='xyz'):
    """4x4 from translation, euler angles in degrees (applied x then y then z), scale (number or triple)"""
    a = [math.radians(q) for q in r]; cx, sx, cy, sy, cz, sz = math.cos(a[0]), math.sin(a[0]), math.cos(a[1]), math.sin(a[1]), math.cos(a[2]), math.sin(a[2])
    R = {'x': np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]), 'y': np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]), 'z': np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])}; M = np.eye(4); Q = np.eye(3)
    for k in order: Q = R[k] @ Q
    M[:3, :3] = Q*np.asarray(s if np.ndim(s) else (s, s, s), float)[None, :]; M[:3, 3] = t; return M
def axis_rot(axis, deg, about=(0, 0, 0)):
    a = np.asarray(axis, float); a = a/np.linalg.norm(a); t = math.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); R = np.eye(3)+math.sin(t)*K+(1-math.cos(t))*K@K; M = np.eye(4); M[:3, :3] = R; p = np.asarray(about, float); M[:3, 3] = p-R@p; return M
def scatter_mats(P, yaw=None, scale=None, tilt=None, normal=None, seed=0):
    """(n,3,4) matrices for scattering: positions, yaw in radians, scale (n) or (n,3), optional up normal (n,3)"""
    P = np.asarray(P, np.float32); n = len(P); r = np.random.default_rng(seed); yaw = r.random(n)*2*np.pi if yaw is None else np.broadcast_to(yaw, n); s = np.ones((n, 3)) if scale is None else np.broadcast_to(np.asarray(scale, float).reshape(-1, 1) if np.ndim(scale) < 2 else scale, (n, 3))
    up = np.tile([0., 0, 1], (n, 1)) if normal is None else np.asarray(normal, float)
    if tilt: up = up+r.normal(0, tilt, (n, 3))*[1, 1, 0]
    up = up/np.linalg.norm(up, axis=1, keepdims=True); x = np.stack([np.cos(yaw), np.sin(yaw), np.zeros(n)], 1); x = x-up*np.sum(x*up, 1, keepdims=True); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(up, x); M = np.zeros((n, 3, 4), np.float32); M[:, :, 0] = x*s[:, :1]; M[:, :, 1] = y*s[:, 1:2]; M[:, :, 2] = up*s[:, 2:3]; M[:, :, 3] = P; return M
def icosphere(sub=3):
    t = (1+5**.5)/2; P = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float); P /= np.linalg.norm(P, axis=1, keepdims=True); T = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(sub):
        E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, inv = np.unique(E, axis=0, return_inverse=True); inv = inv.reshape(-1); m = P[u[:, 0]]+P[u[:, 1]]; m /= np.linalg.norm(m, axis=1, keepdims=True); k = len(P); P = np.vstack([P, m]); n = len(T); a, b, c = inv[:n]+k, inv[n:2*n]+k, inv[2*n:]+k; T = np.concatenate([np.stack([T[:, 0], a, c], 1), np.stack([T[:, 1], b, a], 1), np.stack([T[:, 2], c, b], 1), np.stack([a, b, c], 1)])
    return P.astype(np.float32), T.astype(np.uint32)
def grid(nx, ny, x=(-1, 1), y=(-1, 1)):
    """flat grid in xy. returns P, I, UV; bend P[:,2] yourself"""
    u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)); P = np.stack([x[0]+u*(x[1]-x[0]), y[0]+v*(y[1]-y[0]), np.zeros_like(u)], -1).reshape(-1, 3).astype(np.float32); i = np.arange(nx*ny).reshape(ny, nx); a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; T = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]); return P, T.astype(np.uint32), np.stack([u, v], -1).reshape(-1, 2).astype(np.float32)
def lathe(prof, n=64, closed=False):
    """spin a profile [(r,z),...] round z. returns P,I,UV (duplicate the seam)"""
    prof = np.asarray(prof, float); m = len(prof); a = np.linspace(0, 2*np.pi, n+1); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]; d /= max(d[-1], 1e-9); P = np.stack([np.outer(np.cos(a), prof[:, 0]), np.outer(np.sin(a), prof[:, 0]), np.tile(prof[:, 1], (n+1, 1))], -1).reshape(-1, 3); UV = np.stack([np.repeat(np.linspace(0, 1, n+1), m), np.tile(d, n+1)], 1); i = np.arange((n+1)*m).reshape(n+1, m); A, B, D, E = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]; T = np.concatenate([np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)]); return P.astype(np.float32), T.astype(np.uint32), UV.astype(np.float32)
def tube(path, r, n=10, uvlen=None, cap=True):
    """round tube along a polyline (m,3); r number or (m,). returns P,I,UV"""
    p = np.asarray(path, float); m = len(p); r = np.broadcast_to(np.asarray(r, float), m); t = np.gradient(p, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12); u = np.cross(t[0], [0, 0, 1.]); u = np.cross(t[0], [1., 0, 0]) if np.linalg.norm(u) < 1e-3 else u; u /= np.linalg.norm(u); U = [u]
    for i in range(1, m): q = U[-1]-t[i]*np.dot(U[-1], t[i]); U.append(q/max(np.linalg.norm(q), 1e-12))
    U = np.array(U); V = np.cross(t, U); a = np.linspace(0, 2*np.pi, n+1); P = (p[:, None]+(U[:, None]*np.cos(a)[None, :, None]+V[:, None]*np.sin(a)[None, :, None])*r[:, None, None]).reshape(-1, 3); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; UV = np.stack([np.tile(np.linspace(0, 1, n+1), m), np.repeat(L/(uvlen or max(L[-1], 1e-9)), n+1)], 1); i = np.arange(m*(n+1)).reshape(m, n+1); A, B, D, E = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]; T = [np.stack([A, B, D], -1).reshape(-1, 3), np.stack([A, D, E], -1).reshape(-1, 3)]
    if cap: k = len(P); P = np.vstack([P, p[[0, -1]]]); UV = np.vstack([UV, [[.5, 0], [.5, 1]]]); e = i[-1]; T += [np.stack([np.full(n, k), i[0, 1:], i[0, :-1]], 1), np.stack([np.full(n, k+1), e[:-1], e[1:]], 1)]
    return P.astype(np.float32), np.concatenate(T).astype(np.uint32), UV.astype(np.float32)
def join(meshes):
    """merge [(P,I,UV) or (P,I,UV,C)] into one"""
    P, T, U, Q = [], [], [], []; k = 0
    for m in meshes: P.append(m[0]); T.append(np.asarray(m[1])+k); U.append(m[2] if len(m) > 2 and m[2] is not None else np.zeros((len(m[0]), 2))); k += len(m[0]); Q.append(m[3]) if len(m) > 3 else None
    r = [np.concatenate(P).astype(np.float32), np.concatenate(T).astype(np.uint32), np.concatenate(U).astype(np.float32)]; return r+[np.concatenate(Q)] if Q else r
def xform(P, M): P = np.asarray(P, float); return (P @ np.asarray(M)[:3, :3].T+np.asarray(M)[:3, 3]).astype(np.float32)
def fbm(P, octaves=5, lac=2.03, gain=.5, seed=0.):
    """fast gradient noise, about -1..1. P: (...,2|3) array"""
    P = np.asarray(P, np.float32); s = P.shape[:-1]; q = np.zeros((int(np.prod(s)), 3), np.float32); q[:, :P.shape[-1]] = P.reshape(-1, P.shape[-1]); q[:, 2] += seed*13.7; o = np.zeros(len(q), np.float32); _L.lm_fbm(len(q), _p(q), octaves, F(lac), F(gain), _p(o)); return o.reshape(s)
def save_asset(path, objs):
    """objs: {name: [dict(P,I,N,UV,C,mat='material name'), ...]}"""
    meta = {}; arr = {}
    for n, parts in objs.items():
        meta[n] = []
        for i, q in enumerate(parts):
            ks = [k for k in ('P', 'I', 'N', 'UV', 'C') if q.get(k) is not None and not isinstance(q.get(k), str)]; meta[n].append(dict(mat=q['mat'], keys=ks, n=q.get('N') if isinstance(q.get('N'), str) else None))
            for k in ks: arr['%s|%d|%s' % (n, i, k)] = np.asarray(q[k])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); np.savez(path, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arr)
def load_asset(path):
    z = np.load(path); meta = json.loads(z['meta'].tobytes()); return {n: [dict(mat=q['mat'], **({'N': q['n']} if q['n'] else {}), **{k: z['%s|%d|%s' % (n, i, k)] for k in q['keys']}) for i, q in enumerate(ps)] for n, ps in meta.items()}
