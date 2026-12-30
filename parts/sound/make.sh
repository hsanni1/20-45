#!/bin/bash
# the whole soundtrack from nothing -> out/mix_final.wav (a few minutes)
set -e; cd "$(dirname "$0")"; mkdir -p cache ../../out/sound
python3 run_hole.py
python3 -c "from music import *; np.save(CACHE+'/mus_before.npy', lonely())"
python3 future.py && python3 mix2.py
