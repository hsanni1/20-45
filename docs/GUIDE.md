# The builders' guide

This is the brief that every AI builder agent got before it modelled its part of the city, lightly edited for this repo. It doubles as the manual for `lume`, the path tracer.

In the guide, `q` was a small queue script that let the builders share two processor cores. Leave it out when you run the commands. Times are story seconds: the finished film runs a little longer, because the building site and the hospital play in slow motion (`warp` in `film/layout.py`).

One unbroken first-person shot, 53 seconds, 1920x1080, 24 frames a second. *Life before the singularity, and after.* Everything is modelled in code and path traced. No downloaded models, scans, photos or textures, no AI images. It must pass for real footage.

## The story
- **Before (0-21.6 s), exists already.** A rented room at night, a jammed city. A laptop finishes training an AI: 100%, "now improving itself". The flip clock goes from 20:44 to 20:45. Everything stops. A black hole opens in the coffee, swallows the room and us.
- **After (21.6-53 s), new.** Black. One hanging raindrop with a future city upside down in it. At 23.5 s we burst through it, right above a smart highway on exactly the curve of the old traffic jam: driverless cars at speed close together, a maglev train passing, a flyover above us. We climb past a tower that robots and people build together (31.4 s), join the stream of flying cars (33-35 s), rise to the great view: megacity, space elevator, a ship climbing (36.8 s), turn and dive home beside the sky lanes, past a sky plaza with landing pads (42.4 s), glide into a studio on an open terrace (45.7 s): the same desk, the same seat, the same view as before. A robot hand puts a coffee down. The clock flips to LI | FE.

## The look
- **A clear morning, sun from the left, blue sky with real clouds, soft haze in the distance.** Real sunlight on real materials, like a film shot on location in 60 years. NOT night, NOT neon cyberpunk, NOT blue holograms everywhere, NOT an empty white render. Light strips, signals and screens exist, small and precise, bright enough to see in daylight.
- **Materials:** white ceramic and satin composite, glass that reflects the sky and shows depth behind it, brushed and anodised metal, warm timber, pale concrete, planted greenery as an accent, graphite joints. Accent colours sparingly: signal orange, warm yellow, teal, deep red. 
- **Believable engineering:** things rest on structure, have seams, bolts, vents, hatches, rails, service ladders, markings, numbers. Show how it works. Scale cues everywhere: people, doors, railings, windows, trees.
- What gives CG away: razor sharp edges (bevel), perfectly even colour and gloss (vary both, `noise`, `rough_var`, light dirt and streaks at the edges), perfect repetition, no small detail, wrong scale, floating objects, plain boxes. Look at your own frames and fix what gives them away.
- Text on things is invented, short and in plain capitals. No real brands, no real people, no known vehicles, robots or characters from films or companies: your own designs.

## Coordinates and time
`film/layout.py` is the law: read it first. Metres, seconds, x right, y away from us, z up, origin = top of the desk; the city floor is z = -26. It has every moment `T_...`, `Lane` (curves to drive and fly along: `.at .frame .mats`), `flow` (endless traffic on a lane), `HWY`, `ROADS`, `MAGLEV`, `SKY`, `TOWERS2`, `SITE`, `PLAZA`, `ELEVATOR`, `LAUNCH`, `STUDIO`, `ROBO_DESK`, `PAIR`. `film/camera.py`: `cam(t)`, `clearance(P, t)`, `path_distance(P)`. `film/kit.py`: rounded boxes, `ribbon` (sweep a profile along a lane), `Bag` (merge by material). Ignore the hero view / raindrop code.

## Your part
You own `parts/<name>/` and `out/<name>/`. Write nowhere else, and do not change `film/`, `lume/` or other parts (read them freely). Deliver `parts/<name>/<name>.py`:

```python
import sys, os; sys.path.insert(0, ROOT+'/lume')
import numpy as np, lume
from lume import *                       # Scene, TRS, tube, lathe, grid, fbm, scatter_mats, ...
from film import layout as L
HERE = os.path.dirname(os.path.abspath(__file__))
class Part:
    SCENES = ('world',)
    def __init__(self, S, scene):        # build once: materials, meshes, lights
        self.S = S
        m = S.mat('clock_body', base='#b5401f', rough=.35, bump_tex=HERE+'/tex/x.png', bump=.0003)
        self.h = S.place(S.load(HERE+'/clock.npz', {'body': m, '*': m})['body'], TRS(L.CLOCK['pos'], (0, 0, L.CLOCK['yaw'])))
    def update(self, t):                 # called for every frame, any order: a pure function of t. t = film seconds at shutter open
        dt = self.S.dt                   # shutter closes at t+dt. give both transforms and you get real motion blur
        self.S.move(self.h, M(t), M(t+dt))
```
Frames are drawn in any order by separate processes, so no state from frame to frame and fixed random seeds. Load time under 8 s (bake meshes to .npz and textures to .png first, in your own build scripts). `update` under 0.15 s. Prefix material names with your part's name.

## lume, our path tracer (`lume/lume.py`, read the docstrings)
- **Meshes** are dicts `dict(P=(n,3), I=(m,3), N='smooth'|array|None, UV=(n,2), C=(n,3) sRGB 0..1, mat=id)`. `S.proto([dict, ...], quality=2 for static)` → id. `S.place(id, M, M1=None, tint=(r,g,b))`, `S.scatter(id, Ms, Ms1=None, tint=(n,4))` for many copies, `S.move(handle, M, M1)`, `S.show(handle, on)`. Bending meshes: make the proto with `quality=0` and `P1=P.copy()`, keep `S.last_parts`, then each frame `S.deform(part, P, P1, N)`.
- **S.mat** keys: `base` (hex, linear rgb or image path), `rough`, `metal`, `spec` (.5 = normal plastic/wood), `coat`+`coat_rough` (varnish), `trans` (0..1 light passing through: leaves .4–.6, paper .2–.3, petals .5, cloth .2), `glass=1` with `ior` and `absorb` (rgb per metre) for solid glass and water, `glass=1, thin=1` for panes, `emit` (radiance), `base_tex rough_tex bump_tex normal_tex emit_tex trans_tex metal_tex`, `bump` = height of white in metres, `uv` scale, `proj='box'` with `tile` metres (texture without UVs), `noise`+`noise_scale` (colour mottling, object space, cycles per metre), `rough_var`, `nbump`+`nbump_scale` (procedural bump: slope and cycles per metre, start at .05), `hue_var val_var sat_var` (per copy), `vcol=True` (multiply by C), `sheen`, `irid`+`irid_scale` (pearl), `kind='water'`, `p=(wave size m, slope, speed)`.
- **Textures** any PNG up to 4096. Paint them with numpy, cairo (`cairocffi`), Pillow and `lume.fbm` (fast noise). Fonts: `fc-list`. Grey maps with `srgb` off are handled for you.
- **Lights:** `S.sphere_light`, `S.quad_light` (emits along u×v). The WORLD has only the sun and sky, add none. For lamps, light strips, screens use `emit` on the mesh: it glows and lights its surroundings through bounces.
- Everything mirrors, refracts, casts shadows and blurs by itself. Depth of field and exposure come from the film.
- Model in Blender when it helps (`bx.py`: bevel, subsurf, solidify, cloth, booleans, text to mesh, `bx.export(path, objs)`), in its own process: `q python3 build_x.py`. Never import bpy and lume together.

**Speed. We have two cores for all of us and 1,270 frames to draw:**
- Always start heavy commands with `q` (a queue): `q python3 ...`. Test small: `--w 640 --spp 8` takes seconds. Full size only for a last check, as a crop or at 1280.
- Rays get slow where many boxes overlap. Never scatter thousands of tiny overlapping copies. Merge small things that sit together into one mesh (`kit.Bag`).
- No alpha-cut-out textures (they slow the whole film): model leaves, petals, letters as geometry. Under 1 million unique triangles per part, far things much lighter.
- Detail where the camera is: compute how close it comes to you with `cam(t)`.

**See your part in the real shot** (missing parts are grey stand-ins):
```
cd . && python3 shot.py 24.6 26 34 --parts sky,cars --w 640 --spp 8 --out out/cars/a --sheet
q python3 shot.py 30 --parts sky,cars --eye 10,300,-16 --at 20,310,-19 --fov 40 --nostand --out out/cars/close
```
Then open the JPEG with Read and judge it like a film-maker. `--parts all` loads everything that exists so far: slow, use it once or twice near the end.

## How to work
Be economical: we share a budget. Read layout.py, camera's helpers, kit.py and this guide, not the other parts. Aim for **about 30 to 40 tool calls and at most 12 pictures looked at** (sheets count as one). 1. Get a complete simple version into the film early. 2. Then look, fix the worst thing, repeat. 3. Stop when it holds up in its real shots. Do not start background jobs that outlive you, only stop processes you started. If something in `lume` or `film` is broken, work around it and say so at the end.

**Report back in under 120 words:** what exists, the API if others use it, load seconds, extra trace time, what still gives it away. No code.
