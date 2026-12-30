"""Blender's edge collapse, in a process of its own. python3 dec.py in.npz out.npz  (keys name|P name|I name|n)"""
import sys, bpy, numpy as np
D = np.load(sys.argv[1]); out = {}
for k in sorted({q.rsplit('|', 1)[0] for q in D.files}):
    P, I, n = D[k+'|P'], D[k+'|I'], int(D[k+'|n']); bpy.ops.wm.read_factory_settings(use_empty=True); me = bpy.data.meshes.new('m'); me.vertices.add(len(P)); me.vertices.foreach_set('co', P.ravel()); me.loops.add(len(I)*3); me.loops.foreach_set('vertex_index', I.astype(np.int32).ravel()); me.polygons.add(len(I)); me.polygons.foreach_set('loop_start', np.arange(len(I), dtype=np.int32)*3); me.update(); o = bpy.data.objects.new('o', me); bpy.context.scene.collection.objects.link(o)
    if len(I) > n: m = o.modifiers.new('d', 'DECIMATE'); m.ratio = n/len(I)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); p = np.zeros(len(e.vertices)*3, np.float32); e.vertices.foreach_get('co', p); t = np.zeros(len(e.loop_triangles)*3, np.int32); e.loop_triangles.foreach_get('vertices', t); out[k+'|P'] = p.reshape(-1, 3); out[k+'|I'] = t.reshape(-1, 3).astype(np.uint32)
np.savez(sys.argv[2], **out)
