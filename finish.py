"""python3 finish.py [--dir frames] [--out out/film.mp4] [--w 1920] [--from F --to F] [--sound file.wav] [--crf 15]
Grade, glow, grain, bars, encode. Two processes, seconds per hundred frames."""
from pathlib import Path as _Path; ROOT = str(_Path(__file__).resolve().parents[0])
import sys, os, argparse, subprocess, numpy as np, cv2, time
from multiprocessing import Pool
sys.path.insert(0, ROOT)
from film import layout as L, look
from render import dec, FPS
def one(j):
    f, d, W, H = j; cv2.setNumThreads(1); p = '%s/%05d.png' % (d, f); u = cv2.imread(p, cv2.IMREAD_UNCHANGED); x = dec(u)[..., ::-1]; im = look.final(x, L.warp(f/FPS), f, W, H); return im.tobytes()
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--dir', default='frames'); a.add_argument('--out', default='out/film.mp4'); a.add_argument('--w', type=int, default=1920); a.add_argument('--from', dest='a', type=int, default=0); a.add_argument('--to', dest='b', type=int, default=int(L.T_FILM*FPS)); a.add_argument('--sound'); a.add_argument('--crf', type=int, default=15); a.add_argument('--preset', default='medium'); a.add_argument('--procs', type=int, default=2); k = a.parse_args()
    W = k.w; H = int(round(W*9/16/2))*2; fr = [f for f in range(k.a, k.b) if os.path.exists('%s/%05d.png' % (k.dir, f))]; print(len(fr), 'frames'); tmp = k.out[:-4]+'.tmp.mp4'
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-']+(['-ss', '%.4f' % (k.a/FPS), '-i', k.sound] if k.sound else [])+['-c:v', 'libx264', '-preset', k.preset, '-crf', str(k.crf), '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-movflags', '+faststart']+(['-c:a', 'aac', '-b:a', '320k', '-shortest'] if k.sound else [])+[tmp]
    t0 = time.time(); ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(k.procs) as p:
        for i, b in enumerate(p.imap(one, [(f, k.dir, W, H) for f in fr], chunksize=2)): ff.stdin.write(b)
    ff.stdin.close(); assert ff.wait() == 0; os.replace(tmp, k.out); print(k.out, '%.0f s' % (time.time()-t0))
