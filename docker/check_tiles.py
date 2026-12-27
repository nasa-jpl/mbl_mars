"""Where does the map image lie, compared with its depth map? A test without any matcher or network.

1. The sizes of the tile files against the places where paste_map_tiles() of this repository puts them.
2. Every query (same sun as the map) is projected onto the map with its true pose and the map depth, and the shift
   that gives the best normalized correlation with the pasted map image is measured.
Usage: python docker/check_tiles.py <out folder> [elev_40_azim_180]
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.getcwd())
from utils.data_load_utils import load_map_data, load_observation_data  # noqa: E402
from utils.math_utils import Eul312toSO3, XtoSO3  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
SEARCH = 24  # largest shift tested, in map pixels
SIZE = 400   # side of the compared patch, in map pixels


def tile_places(maps, name):
    """Exact start of every tile, from the sizes of the files, and the start used by the loader."""
    with open(os.path.join(maps, "cam_data.json")) as f:
        cam = json.load(f)
    with open(os.path.join(maps, "params.json")) as f:
        par = json.load(f)
    width, height, nx, ny = cam["img_width"], cam["img_height"], par["tiles_x"], par["tiles_y"]

    def size(x, y):
        with Image.open(os.path.join(maps, name, "images", f"OrthoCam_0000_tile_{x}_{y}.png")) as im:
            return im.size

    widths, heights = [size(x, 0)[0] for x in range(nx)], [size(0, y)[1] for y in range(ny)]
    for y in range(ny):
        for x in range(nx):
            if size(x, y) != (widths[x], heights[y]):
                sys.exit(f"tile {x} {y} has another size than its row or column")
    left = np.cumsum([0] + widths[:-1])
    top = height - np.cumsum(heights)
    print(f"map {width} x {height} px, {nx} x {ny} tiles; widths {sorted(set(widths))} (sum {sum(widths)}), "
          f"heights {sorted(set(heights))} (sum {sum(heights)})")
    if "exact" not in maps:
        same = [x * width // nx for x in range(nx)] == list(left) and \
            [height - (y + 1) * height // ny for y in range(ny)] == list(top)
        print("x * W // nx and H - (y + 1) * H // ny give the exact places:", same)
    pasted_left = np.arange(nx) * (width // nx)
    pasted_top = (ny - 1 - np.arange(ny)) * (height // ny)
    return left, top, pasted_left - left, pasted_top - top


def main(root, name="elev_40_azim_180"):
    elev, azim = int(name.split("_")[1]), int(name.split("_")[3])
    maps = os.path.join(root, sys.argv[3] if len(sys.argv) > 3 else "maps_authors")
    left, top, move_x, move_y = tile_places(maps, name)
    data = load_map_data(maps, [elev], [azim])[name]
    obs = load_observation_data(os.path.join(root, f"queries_{elev}_{azim}"), [elev], [azim])[name]
    res, (h, w) = data["px_resolution"], data["depth"].shape
    print(f"displacement by the loader, in px: x {move_x.min()}..{move_x.max()}, y {move_y.min()}..{move_y.max()}, "
          f"largest {res * np.hypot(np.abs(move_x).max(), np.abs(move_y).max()):.2f} m")
    r_map, t_map = data["R_wc"], data["t_wc"]
    found, expected, peaks = [], [], []
    for path, loc, ypr in zip(obs["rgb_image_path_list"], obs["locs_queries"], obs["ypr_queries"]):
        query = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        t_q = np.array(loc, dtype=float).reshape(3, 1)
        r_q = Eul312toSO3(ypr[1], ypr[2], ypr[0]) @ XtoSO3(np.pi)
        centre = r_map.T @ (t_q - t_map)
        col0, row0 = int(centre[0, 0] / res + w / 2) - SIZE // 2, int(centre[1, 0] / res + h / 2) - SIZE // 2
        rows, cols = np.mgrid[row0:row0 + SIZE, col0:col0 + SIZE]
        depth = data["depth"][row0:row0 + SIZE, col0:col0 + SIZE]
        local = np.stack([(cols.ravel() - w / 2) * res, (rows.ravel() - h / 2) * res, depth.ravel()])
        cam = r_q.T @ (r_map @ local + t_map - t_q)
        u = (obs["fx"] * cam[0] / cam[2] + obs["cx"]).reshape(SIZE, SIZE).astype(np.float32)
        v = (obs["fy"] * cam[1] / cam[2] + obs["cy"]).reshape(SIZE, SIZE).astype(np.float32)
        seen = ((u > 2) & (v > 2) & (u < obs["img_width"] - 3) & (v < obs["img_height"] - 3))
        ortho = cv2.remap(query, u, v, cv2.INTER_LINEAR)
        area = data["gray"][row0 - SEARCH:row0 + SIZE + SEARCH, col0 - SEARCH:col0 + SIZE + SEARCH].astype(np.float32)
        if seen.mean() < 0.2 or area.shape != (SIZE + 2 * SEARCH,) * 2:
            continue
        score = cv2.matchTemplate(area, ortho, cv2.TM_CCOEFF_NORMED, mask=seen.astype(np.float32))
        score[~np.isfinite(score)] = -1
        r, c = np.unravel_index(np.argmax(score), score.shape)
        found.append([(c - SEARCH) * res, -(r - SEARCH) * res])
        peaks.append(score.max())
        # tile below the centre of the query
        i = np.searchsorted(left, col0 + SIZE // 2, side="right") - 1
        j = np.nonzero(top <= row0 + SIZE // 2)[0][0]
        expected.append([move_x[i] * res, -move_y[j] * res] if "exact" not in maps else [0, 0])
    found, expected = np.array(found), np.array(expected)
    miss = np.linalg.norm(found - expected, axis=1)
    print(f"{len(found)} queries projected with their true pose; median correlation {np.median(peaks):.3f}")
    print(f"image against depth and poses, east/north: mean {found[:, 0].mean():.2f} / {found[:, 1].mean():.2f} m, "
          f"range {found[:, 0].min():.2f}..{found[:, 0].max():.2f} / {found[:, 1].min():.2f}..{found[:, 1].max():.2f} m")
    print(f"expected from the tile sizes:               mean {expected[:, 0].mean():.2f} / {expected[:, 1].mean():.2f} m")
    print(f"distance measured - expected: median {np.median(miss):.2f} m, 90 % below {np.percentile(miss, 90):.2f} m")
    print(f"a perfect matcher would be within 1 m for {100 * np.mean(np.linalg.norm(found, axis=1) < 1):.0f} % of the queries")


if __name__ == "__main__":
    main(*sys.argv[1:3])
