"""python3 build.py [part ...]: distance fields -> meshes in raw/<part>.npz (lod 0 and lod 1)"""
import sys, os, subprocess, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import shapes as X
from sdf import mesh, snap
todo = sys.argv[1:] or X.PARTS+['low_'+n for n in X.LOW]; J = {}; F = {}
for n in todo:
    t = time.time(); LO = n.startswith('low_'); s = X.low(n[4:]) if LO else X.shape(n)
    for i, (m, f, lo, hi, h, tri) in enumerate(s):
        P, I = mesh(f, lo, hi, h); b = None if LO else X.BASE(n)
        if b and m in ('shell', 'accent', 'shell_d'): v = b[0](P) > -.80*b[1]; I = I[v[I].any(1)]; u, I = np.unique(I, return_inverse=True); P = P[u]; I = I.reshape(-1, 3).astype(np.uint32)
        if not LO: tri = int(tri*(.5 if tri < 3500 else .50))

        for l, k in (((2, tri),) if LO else ((0, tri), (1, max(int(tri*(.10 if tri > 3500 else .07)), 60)))): key = '%s|%d|%s|%d' % (n, i, m, l); J[key+'|P'] = P; J[key+'|I'] = I; J[key+'|n'] = k; F[key] = f
        print(n, m, len(I), '->', tri, '%.1fs' % (time.time()-t), flush=True)
    a, b = '/tmp/rob_%s_a.npz' % n, '/tmp/rob_%s_b.npz' % n; np.savez(a, **J); subprocess.run([sys.executable, HERE+'/dec.py', a, b], check=True, stdout=subprocess.DEVNULL); D = np.load(b); out = {}
    for k in F: P, N = snap(F[k], D[k+'|P'], lim=.0015 if k[-1] == '0' else .004); out[k+'|P'] = P; out[k+'|N'] = N.astype(np.float32); out[k+'|A'] = np.clip(np.minimum(F[k](P+N*.0022)/.0022, F[k](P+N*.007)/.007), 0, 1).astype(np.float32); out[k+'|I'] = D[k+'|I']
    np.savez(HERE+'/raw/%s.npz' % n, **out); os.remove(a); os.remove(b); J = {}; F = {}; print(n, 'done %.1fs' % (time.time()-t), flush=True)
