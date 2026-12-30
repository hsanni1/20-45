"""Model in Blender (bpy 5.2, no window), hand the result to lume. Run modelling scripts on their own (q python3 build_x.py), never import bpy and lume in one process."""
import bpy, math, sys, os, numpy as np, json
def new(): bpy.ops.wm.read_factory_settings(use_empty=True)
def link(o): bpy.context.scene.collection.objects.link(o); return o
def material(name):
    """materials are only NAMES here. the look is given in the part module with S.mat(...)"""
    return bpy.data.materials.get(name) or bpy.data.materials.new(name)
def give(o, *names):
    o.data.materials.clear(); [o.data.materials.append(material(n)) for n in names]; return o
def mesh(name, V, Fc, mat='m', uv=None, smooth=True):
    """object from vertex and face lists. uv: per vertex (n,2)"""
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in Fc]); o = link(bpy.data.objects.new(name, me)); give(o, mat)
    if uv is not None: l = me.uv_layers.new(name='UV'); vi = np.zeros(len(me.loops), int); me.loops.foreach_get('vertex_index', vi); l.data.foreach_set('uv', np.asarray(uv, np.float32)[vi].ravel())
    if smooth: me.polygons.foreach_set('use_smooth', [True]*len(me.polygons))
    return o
def bevel(o, w=.002, seg=3, angle=30): m = o.modifiers.new('bev', 'BEVEL'); m.width = w; m.segments = seg; m.limit_method = 'ANGLE'; m.angle_limit = math.radians(angle); m.harden_normals = False; return o
def subsurf(o, n=2): m = o.modifiers.new('sub', 'SUBSURF'); m.levels = m.render_levels = n; return o
def solidify(o, t=.001, off=-1): m = o.modifiers.new('sol', 'SOLIDIFY'); m.thickness = t; m.offset = off; return o
def autosmooth(o, angle=35):
    """smooth shading that keeps edges sharper than angle"""
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o], selected_editable_objects=[o]): bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle))
    return o
def text(s, size=.02, font=None, extrude=.0, mat='text', align='CENTER'):
    c = bpy.data.curves.new('t', 'FONT'); c.body = s; c.size = size; c.extrude = extrude; c.align_x = align; c.align_y = 'CENTER'
    if font: c.font = bpy.data.fonts.load(font)
    o = link(bpy.data.objects.new('text', c)); c.materials.append(material(mat)); return o
def export(path, objs, space='world'):
    """objs: list of objects, or {name: object or [objects]}. modifiers are applied. space 'world' keeps the placement, 'local' puts the object's own origin at 0.
    writes an .npz for lume.Scene.load: one entry per name, split by material name, with sharp/smooth normals, UVs and a colour attribute if there is one"""
    dg = bpy.context.evaluated_depsgraph_get(); dg.update(); out = {}
    if not isinstance(objs, dict): objs = {o.name: o for o in objs}
    for name, lst in objs.items():
        parts = {}
        for o in (lst if isinstance(lst, (list, tuple)) else [lst]):
            e = o.evaluated_get(dg); me = e.to_mesh(); me.calc_loop_triangles(); nl, nt = len(me.loops), len(me.loop_triangles)
            if nt == 0: e.to_mesh_clear(); continue
            co = np.zeros(len(me.vertices)*3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3); vi = np.zeros(nl, np.int32); me.loops.foreach_get('vertex_index', vi); nn = np.zeros(nl*3, np.float32); me.corner_normals.foreach_get('vector', nn); nn = nn.reshape(-1, 3); uv = None
            if me.uv_layers.active: uv = np.zeros(nl*2, np.float32); me.uv_layers.active.data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
            col = None; ca = me.color_attributes.active_color if len(me.color_attributes) else None
            if ca is not None: n = len(ca.data); q = np.zeros(n*4, np.float32); ca.data.foreach_get('color_srgb', q); q = q.reshape(-1, 4); col = q[vi] if ca.domain == 'POINT' else q
            tl = np.zeros(nt*3, np.int32); me.loop_triangles.foreach_get('loops', tl); tl = tl.reshape(-1, 3); tm = np.zeros(nt, np.int32); me.loop_triangles.foreach_get('material_index', tm); M = np.array(o.matrix_world); 
            if space == 'local': s = M[:3, :3]; k = np.linalg.norm(s, axis=0); M = np.diag([*k, 1.])
            P = (co @ M[:3, :3].T+M[:3, 3])[vi]; Q = np.linalg.inv(M[:3, :3]); N = nn @ Q; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); names = [m.name if m else 'none' for m in o.data.materials] or ['none']; flip = np.linalg.det(M[:3, :3]) < 0
            for mi in np.unique(tm):
                t = tl[tm == mi]; t = t[:, ::-1] if flip else t; used = np.unique(t); X = [np.round(P[used], 6), np.round(N[used], 3)]+([np.round(uv[used], 5)] if uv is not None else [])+([np.round(col[used], 3)] if col is not None else []); u, idx, inv = np.unique(np.hstack(X), axis=0, return_index=True, return_inverse=True); rm = np.zeros(nl, np.int64); rm[used] = inv.reshape(-1); g = used[idx]
                parts.setdefault(names[min(mi, len(names)-1)], []).append((P[g], rm[t], N[g], uv[g] if uv is not None else np.zeros((len(g), 2), np.float32), col[g] if col is not None else None))
            e.to_mesh_clear()
        res = []
        for m, L in parts.items():
            k = 0; T = []
            for p in L: T.append(p[1]+k); k += len(p[0])
            c = None if all(p[4] is None for p in L) else np.clip(np.vstack([p[4] if p[4] is not None else np.ones((len(p[0]), 4)) for p in L])*255+.5, 0, 255).astype(np.uint8); res.append(dict(mat=m, P=np.vstack([p[0] for p in L]).astype(np.float32), I=np.vstack(T).astype(np.uint32), N=np.vstack([p[2] for p in L]).astype(np.float32), UV=np.vstack([p[3] for p in L]).astype(np.float32), **({'C': c} if c is not None else {})))
        out[name] = res
    meta = {n: [dict(mat=q['mat'], keys=[k for k in ('P', 'I', 'N', 'UV', 'C') if k in q], n=None) for q in ps] for n, ps in out.items()}; arr = {'%s|%d|%s' % (n, i, k): q[k] for n, ps in out.items() for i, q in enumerate(ps) for k in q if k != 'mat'}; os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True); np.savez(path, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arr); print('wrote', path, {n: sum(len(q['I']) for q in ps) for n, ps in out.items()}, 'triangles; materials', sorted({q['mat'] for ps in out.values() for q in ps}))
