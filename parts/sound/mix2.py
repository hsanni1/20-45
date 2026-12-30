"""all layers -> out/mix_final.wav, -14 LUFS"""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[2])
from future import *
L = lambda k: np.load(CACHE+'/'+k+'.npy').astype(np.float64)
def pad(x, t1, f): x = fade(x[:ns(t1)], 0, f); y = np.zeros((M, 2)); y[:len(x)] = x; return y
c = lambda *p: cvs(p, n=M)[:, None]
amb = pad(L('amb_before'), 23.2, .1)*c((0, .95), (8.2, .9), (9.4, .62), (10.6, .6), (12.8, .85), (62, .85)); f0 = pad(L('fx_before'), 23.2, .1)*cvs([(0, 1.25), (4.95, 1.25), (5.05, .60), (6.9, .60), (7.1, 1.15), (13.97, 1.15), (13.995, .80), (15, .9), (62, 1.)], n=M, kind='lin')[:, None]+pad(L('fx_hole'), 23.45, .35)*.92; f0[:ns(14.)] += room_new(); m0 = pad(L('mus_before'), 23.2, .1)*.52+pad(L('mus_hole'), 23.45, .3)*.92
mu = L('fut_mus')*c((0, 1), (30.7, 1), (31.2, .72), (33., .74), (33.8, 1), (42.7, 1), (44.6, 1.1), (46, 1.25), (48.9, 1.3), (49.2, 1.0), (54.7, .95), (55.6, 1.25), (59, 1.3), (62, 1.2)); mu = eq(mu, ('pk', 280, .8, -2.), ('hs', 3000, .6, 3.5), ('hs', 7500, .7, 3.)).astype(np.float64); mu *= limit_gain(mu, -5., .004, .08)[:, None]
ef = L('fut_fx')*c((0, .8), (24, .72), (28.5, .72), (30.6, 1.), (33.5, 1.), (34, .85), (43, .75), (44.6, 1.15), (54, 1.1), (55, 1.4), (62, 1.4))
end = np.where(T_ < 60.9, 1, np.cos(np.pi/2*np.clip((T_-60.9)/1.05, 0, 1))**2)[:, None]; x = (amb+f0+m0+mu+ef)*end; g = 1.
for _ in range(7): y = x*g*limit_gain(x*g)[:, None]; g *= float(dB(np.clip(-14-integrated(y), -4, 4)))
y = x*g*limit_gain(x*g)[:, None]; write(ROOT+'/out/mix_final.wav', y); t, l = loud(y, 1., .5); print('LUFS %.1f peak %.2f gain %.1f' % (integrated(y), tpeak(y), 20*np.log10(g))); print(' '.join('%d:%d' % (a, b) for a, b in zip(t[::2], l[::2])))
for a, b in ((0, 14), (15.7, 21.4), (23.5, 44), (45, 50.5), (51, 55), (55, 61)):
    f, P = sg.welch(y[ns(a):ns(b)].mean(1), SR, nperseg=8192); o = [62, 125, 250, 500, 1000, 2000, 4000, 8000, 14000]; e = [10*np.log10(P[(f > q/1.41) & (f < q*1.41)].sum()+1e-20) for q in o]; print(a, [int(round(v-max(e))) for v in e])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as pl
fig, ax = pl.subplots(2, 1, figsize=(19, 8)); f, tt, Z = sg.spectrogram(y.mean(1), SR, nperseg=4096, noverlap=2048); ax[0].pcolormesh(tt, f, 10*np.log10(Z+1e-12), vmin=-110, vmax=-35, shading='auto'); ax[0].set_yscale('log'); ax[0].set_ylim(30, 18000); ax[1].plot(T_[::40], y[::40, 0], lw=.4); ax[1].set_xlim(0, 62); ax[0].set_xlim(0, 62); [a.set_xticks(range(0, 63, 2)) for a in ax]; pl.tight_layout(); pl.savefig(ROOT+'/out/sound/mix2.png', dpi=70)
