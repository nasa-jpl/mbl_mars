"""Control: re-cut the rendered map tiles so that the authors' loader pastes them without displacement."""
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def main(src, dst, name):
    with open(os.path.join(src, "cam_data.json")) as f:
        cam = json.load(f)
    with open(os.path.join(src, "params.json")) as f:
        par = json.load(f)
    width, height, nx, ny = cam["img_width"], cam["img_height"], par["tiles_x"], par["tiles_y"]
    os.makedirs(os.path.join(dst, name, "images"), exist_ok=True)
    for item in ("cam_data.json", "params.json"):
        shutil.copy(os.path.join(src, item), dst)
    shutil.copytree(os.path.join(src, name, "cam_poses"), os.path.join(dst, name, "cam_poses"), dirs_exist_ok=True)
    if not os.path.exists(os.path.join(dst, "map_depth")):
        os.symlink(os.path.relpath(os.path.join(src, "map_depth"), dst), os.path.join(dst, "map_depth"))

    def tile(folder, x, y):
        return os.path.join(folder, name, "images", f"OrthoCam_0000_tile_{x}_{y}.png")

    rows = []
    for y in reversed(range(ny)):
        rows.append(np.hstack([np.asarray(Image.open(tile(src, x, y)).convert("L")) for x in range(nx)]))
    full = np.vstack(rows)
    print("[stitch]", name, "exact size", full.shape[::-1], "map size", (width, height), "floor tile", (width // nx, height // ny))
    if full.shape != (height, width):
        sys.exit("tiles do not add up to the map size")
    tw, th = width // nx, height // ny
    for y in range(ny):
        for x in range(nx):
            r, c = (ny - y - 1) * th, x * tw
            part = full[r:height if y == 0 else r + th, c:width if x == nx - 1 else c + tw]
            Image.fromarray(part).save(tile(dst, x, y))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
