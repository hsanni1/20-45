"""Traffic: low cars, vans, buses, bikes. Length along +x (front), wheels on z 0, centred"""
import numpy as np, math, bays
from lume import *
LEN = dict(sedan=4.5, hatch=4.0, suv=4.7, van=5.3, bus=11.6, bike=2.0); W2 = dict(sedan=.89, hatch=.86, suv=.94, van=1.0, bus=1.26, bike=.35)
PROF = dict(sedan=[(-1, .55, .80), (-.97, .35, .98), (-.62, .30, 1.02), (.30, .30, .98), (.80, .32, .86), (.97, .36, .72), (1, .50, .62)], hatch=[(-1, .55, .85), (-.98, .35, 1.02), (.35, .30, 1.0), (.82, .32, .90), (.97, .36, .74), (1, .50, .62)], suv=[(-1, .60, .95), (-.98, .42, 1.12), (.38, .40, 1.12), (.85, .42, 1.05), (.98, .45, .85), (1, .6, .7)], van=[(-1, .55, 2.05), (-.985, .38, 2.12), (.55, .36, 2.12), (.70, .36, 1.75), (.84, .36, 1.15), (.98, .40, .85), (1, .5, .7)], bus=[(-1, .5, 2.9), (-.99, .35, 3.0), (.97, .35, 3.0), (.995, .4, 2.6), (1, .5, .9)])
CAB = dict(sedan=(-.72, -.40, .10, .42, 1.43), hatch=(-.96, -.80, .12, .45, 1.46), suv=(-.96, -.82, .14, .45, 1.72))
def loft(b, m, secs, w, col, e=.86):
    n = 14; a = np.linspace(0, 2*np.pi, n, endpoint=False)+np.pi/n; sq = np.c_[np.sign(np.cos(a))*np.abs(np.cos(a))**.42, np.sign(np.sin(a))*np.abs(np.sin(a))**.42]; P, C = [], []
    for x, z0, z1, k in secs: P.append(np.c_[np.full(n, x), sq[:, 0]*w*k, (z0+z1)/2+sq[:, 1]*(z1-z0)/2])
    P = np.vstack(P); i = np.arange(n); j = (i+1) % n; T = [];
    for s in range(len(secs)-1): T += [np.c_[i+s*n, j+s*n, j+(s+1)*n], np.c_[i+s*n, j+(s+1)*n, i+(s+1)*n]]
    P = np.vstack([P, P[:n].mean(0), P[-n:].mean(0)]); T += [np.c_[j, i, np.full(n, len(P)-2)], np.c_[i+(len(secs)-1)*n, j+(len(secs)-1)*n, np.full(n, len(P)-1)]]; b.add(m, P, np.vstack(T), col)
def car(kind, on=True):
    """materials: body (tint), dark, rim, plus lamps left to the lights"""
    b = bays.Bld(); L2, w = LEN[kind]/2, W2[kind]
    if kind == 'bike':
        for x in (-.65, .65): b.box('dark', (x, 0, .3), (.3, .06, .3), (.03,)*3)
        b.box('body', (0, 0, .62), (.55, .14, .20), (1, 1, 1)); b.box('dark', (-.15, 0, 1.12), (.17, .24, .34), (.05, .05, .07), rz=0); P, T = icosphere(2); b.add('body', P*[.16, .14, .16]+[-.02, 0, 1.62], T, (1, 1, 1)); return b
    loft(b, 'body', [(x*L2, z0, z1, .80 if abs(x) > .99 else .95 if abs(x) > .96 else 1) for x, z0, z1 in PROF[kind]], w, (1, 1, 1))
    if kind in CAB: a0, a1, a2, a3, h = CAB[kind]; zb = PROF[kind][1][2]-.06; loft(b, 'dark', [(a0*L2, zb, zb+.06, .86), (a1*L2, zb, h-.05, .80), (a2*L2, zb, h-.05, .80), (a3*L2, zb, zb+.05, .86)], w, (.03, .035, .04)); b.box('body', ((a1+a2)/2*L2, 0, h-.03), ((a2-a1)/2*L2*.96, w*.70, .035), (1, 1, 1))
    elif kind == 'van': b.box('dark', (.70*L2, 0, 1.62), (.12*L2, w*.94, .30), (.03,)*3); b.box('dark', (-L2*1.002, 0, 1.6), (.01, w*.7, .28), (.03,)*3)
    else: [b.box('win', (0, s*w*.99, 1.95), (L2*.90, .02, .48), (.9, .95, 1.)) for s in (-1, 1)]; [b.box('dark', (x*L2, 0, 1.95), (.07, w*1.02, .52), (.03,)*3) for x in np.linspace(-.9, .9, 8)]; g = np.random.default_rng(4); [b.box('dark', (x*L2, s*w, 1.62+.1*g.random()), (.20, .03, .24), (.06, .05, .05)) for s in (-1, 1) for x in g.uniform(-.85, .85, 11)]; b.box('win', (-L2, 0, 2.05), (.02, w*.8, .42), (.8, .85, .9)); b.box('win', (L2*.995, 0, 1.9), (.03, w*.86, .6), (.4, .42, .45)); b.box('dark', (0, 0, 3.05), (1.4, .8, .12), (.2,)*3)
    for x in (-.62, .64):
        for s in (-1, 1): P, T, _ = lathe([(0, -.1), (.33, -.1), (.33, .1), (0, .1)], 14); b.add('dark', xform(P, TRS((x*L2, s*(w-.09), .33), (90, 0, 0))), T, (.015,)*3)
    b.box('dark', (0, 0, .30), (L2*.9, w*.86, .14), (.01,)*3); b.box('plate', (-L2-.005, 0, .62), (.012, .24, .06), (1, 1, 1)); return b
COL = np.array([(.55, .55, .53), (.62, .62, .60), (.10, .10, .11), (.05, .05, .055), (.20, .21, .23), (.32, .33, .34), (.36, .05, .04), (.05, .09, .22), (.45, .38, .26), (.60, .42, .05), (.08, .16, .12)])
