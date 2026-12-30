"""where the coffee is in the last scene. cup(t) -> 4x4 of the foot of the cup (carried by the robot's hand, down at T_DOWN). SAUCER: where the saucer waits. Read by parts/coffee and by studio.py"""
import math, numpy as np
from lume import TRS
from film import layout as L
END = np.array([L.CUP2['pos'][0], .105, 0.])      # a little further back than L.CUP2: the seat's view cuts the desk at y .08
T_GO, T_DOWN = 52.3, 54.55
SAUCER = TRS(END)
def _q(a, b, t): x = min(max((t-a)/(b-a), 0.), 1.); return x*x*x*(x*(6*x-15)+10)
def cup(t):
    k = _q(T_GO, T_DOWN-.35, t); z = .165*(1-_q(T_GO+.5, T_DOWN, t))**1.15+.004*(1-_q(T_DOWN-.2, T_DOWN, t)); sway = (1-k)*.0025
    p = END+np.array([.21, .15, 0])*(1-k)+[sway*math.sin(2.1*t), sway*math.cos(1.7*t), z]; return TRS(p, (0, 0, 9*(1-k)))
