cd "$(dirname "$0")"; set -x; python3 build_tex.py; python3 build_towers.py; python3 build_tiles.py
python3 build_place.py
