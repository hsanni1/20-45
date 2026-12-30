#!/bin/bash
# Downloads the generated models and textures (branch "assets") and unpacks them into parts/.
set -e
cd "$(dirname "$0")"; URL="${ASSETS_URL:-https://raw.githubusercontent.com/hsanni1/20-45/assets}"
mkdir -p assets_download; cd assets_download
curl -fsSL "$URL/SHA256SUMS" -o SHA256SUMS
while read -r sum name; do
  if ! echo "$sum  $name" | sha256sum -c --status 2>/dev/null; then echo "$name"; curl -fL --retry 4 -# "$URL/$name" -o "$name"; fi
done < SHA256SUMS
sha256sum -c --quiet SHA256SUMS
cat $(awk '{print $2}' SHA256SUMS) | tar xf - -C ..
echo "assets are in parts/. you can delete the folder assets_download now"
