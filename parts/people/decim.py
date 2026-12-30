"""python3 decim.py [names]: light versions (assets/<name>_1.npz, under 5k triangles) with Blender's edge collapse. own process, no lume"""
import sys, os, glob, numpy as np, bpy; from scipy.spatial import cKDTree
O = os.path.dirname(os.path.abspath(__file__))+'/assets/'; TOTAL = 4700; FULL = dict(colleague=230000, ride_man=9000, ride_woman=9000, ride_elder=9000, child=26000, **{n: 95000 for n in ('bell_girl', 'bell_mother', 'bell_father', 'doctor', 'nurse', 'patient_sit')}, patient_lie=0)   # triangles of the full version, 0 = as built
DROP = ('eye', 'gold', 'strap', 'zipper')
def nearest(P, R, T, k=14):
    _, c = cKDTree(R[T].mean(1)).query(P, min(k, len(T))); q = R[T[c]]; a, b, d = q[:, :, 0], q[:, :, 1], q[:, :, 2]; e0, e1 = b-a, d-a; v = P[:, None]-a; f = lambda x, y: (x*y).sum(-1); d00, d01, d11, d20, d21 = f(e0, e0), f(e0, e1), f(e1, e1), f(v, e0), f(v, e1); den = np.maximum(d00*d11-d01*d01, 1e-18); y = (d11*d20-d01*d21)/den; z = (d00*d21-d01*d20)/den; w = np.clip(np.stack([1-y-z, y, z], -1), 0, 1); w /= w.sum(-1, keepdims=True); D = np.linalg.norm((q*w[..., None]).sum(2)-P[:, None], axis=-1); j = D.argmin(1); i = np.arange(len(P)); return T[c[i, j]], w[i, j]
def dec(P, T, n):
    if len(T) <= n: return P, T
    me = bpy.data.meshes.new('m'); me.from_pydata(P.tolist(), [], T.tolist()); ob = bpy.data.objects.new('o', me); bpy.context.scene.collection.objects.link(ob); w = ob.modifiers.new('w', 'WELD'); w.merge_threshold = .0002; d = ob.modifiers.new('d', 'DECIMATE'); d.ratio = n/len(T); e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); p = np.zeros(len(e.vertices)*3); e.vertices.foreach_get('co', p); t = np.zeros(len(e.loop_triangles)*3, int); e.loop_triangles.foreach_get('vertices', t); bpy.data.objects.remove(ob); return p.reshape(-1, 3), t.reshape(-1, 3)
def big(P, T, C, hair):
    """drop the fine strands of the hair, keep its body"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as cc
    n = len(P); k, l = cc(coo_matrix((np.ones(len(T)*2), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (n, n)), directed=False); c = np.bincount(l[T[:, 0]], minlength=k); return T[c[l[T[:, 0]]] > (150 if hair else 0)]
for n in (sys.argv[1:] or sorted(os.path.basename(x)[:-4] for x in glob.glob(O+'raw/*.npz'))):
    z = np.load(O+'raw/'+n+'.npz'); M = [str(m) for m in z['mats']]; loop = int(z['loop'])
    for lod, tot_ in ((0, FULL.get(n, 45000)), (1, TOTAL)):
        if tot_ == 0: np.savez(O+n+'.npz', **z); continue
        J = [j for j, m in enumerate(M) if not lod or m not in DROP]; X = {}; T = {}; D = dict(loop=loop, speed=z['speed'], **{k: z[k] for k in z.files if k.startswith('info_')}); D['mats'] = np.array([M[j] for j in J]); tot = 0
        for j in J: x = z['%dX' % j]; X[j] = x[8 % len(x)].astype(float) if x.dtype == np.float32 else x[8 % len(x)]/2.4e4+np.array([0, 0, .9]); T[j] = z['%dT' % j].astype(int); T[j] = big(X[j], T[j], None, M[j] in ('hair', 'coils')) if lod or n.startswith('ride') else T[j]
        J = [j for j in J if len(T[j])]; D['mats'] = np.array([M[j] for j in J])
        fix = [j for j in J if not lod and (M[j] in ('eye', 'hair', 'coils', 'gold', 'strap', 'zipper', 'screen') and not n.startswith('ride'))]; s = 0; A = {j: .5*np.linalg.norm(np.cross(X[j][T[j][:, 1]]-X[j][T[j][:, 0]], X[j][T[j][:, 2]]-X[j][T[j][:, 0]]), axis=1).sum()*(3 if M[j] in ('skin', 'hair', 'coils', 'eye') or M[j].startswith('helmet') else 1.5 if M[j] in ('shoe', 'reflex') else 1) for j in J}; s = sum(A[j] for j in J if j not in fix)
        for i, j in enumerate(J):
            p, t = (X[j], T[j]) if j in fix else dec(X[j], T[j], max(int((tot_-(1800 if lod and 'MH' in z.files else 0))*A[j]/s), 24)); u, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); p = p[u]; v, w = nearest(p, X[j], T[j]); x = z['%dX' % j]; ev = lambda a: (a[v].astype(float)*w[..., None]).sum(1); tot += len(t); D['%dT' % i] = t.astype(np.uint32); D['%dX' % i] = np.stack([ev(f) for f in x]).astype(x.dtype)
            if '%dUV' % j in z.files: D['%dUV' % i] = ev(z['%dUV' % j]).astype(np.float32)
            if '%dC' % j in z.files: D['%dC' % i] = ev(z['%dC' % j]).astype(np.uint8)
        if 'MH' in z.files:
            HM = [str(m) for m in z['hmats']]; K = [j for j, m in enumerate(HM) if not lod or m not in DROP+('teeth',)]; D['MH'] = z['MH']; D['hmats'] = np.array([HM[j] for j in K]); near = n in FULL; K = [j for j in K if not lod or HM[j] not in ('hair', 'coils') or len(big(z['H%dP' % j].astype(float), z['H%dT' % j].astype(int), None, True))]; D['hmats'] = np.array([HM[j] for j in K])
            for i, j in enumerate(K):
                P, T_ = z['H%dP' % j].astype(float), z['H%dT' % j].astype(int); T_ = big(P, T_, None, HM[j] in ('hair', 'coils')) if lod else T_; goal = 700 if lod else 60000 if HM[j] == 'skin' and near else 9000 if HM[j] == 'skin' else 10**9; p, t = dec(P, T_, goal); u, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3); p = p[u]; v, w = nearest(p, P, T_) if len(t) != len(T_) else (np.repeat(u[:, None], 3, 1), np.tile([1., 0, 0], (len(u), 1))); tot += len(t); D['H%dT' % i] = t.astype(np.uint32); D['H%dP' % i] = p.astype(np.float32)
                for a, ty in (('UV', np.float32), ('C', np.uint8)):
                    if 'H%d%s' % (j, a) in z.files: D['H%d%s' % (i, a)] = (z['H%d%s' % (j, a)][v].astype(float)*w[..., None]).sum(1).astype(ty)
        if 'hands' in z.files: D['hands'] = z['hands']
        np.savez(O+n+('_1' if lod else '')+'.npz', **D); print(n, lod, tot, flush=True)
