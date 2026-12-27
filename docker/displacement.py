"""Signed localization errors against the displacement that the tile stitching puts into the grey map.

The loader pastes tile x at x * (W // 8) and tile y, counted from the bottom, at (15 - y) * (H // 16), so the
image lies up to 8 * frac(W / 8) and 16 * frac(H / 16) pixels away from the depth map and from the poses.
"""
import glob
import json
import os
import re
import sys

import cv2
import numpy as np


def main(root):
    with open(os.path.join(root, "maps_authors", "cam_data.json")) as f:
        cam = json.load(f)
    width, height = cam["img_width"], cam["img_height"]
    res = cam["ortho_scale"] / width
    for path in sorted(glob.glob(os.path.join(root, "poses", "*.json"))):
        kind, m, q, method = re.match(r"(\w+?)-map(\w+)-q(\w+)-(\w+)\.json", os.path.basename(path)).groups()
        el, az = q.split("_")
        folder = os.path.join(root, f"queries_{q}", f"elev_{el}_azim_{az}", "cam_poses")
        with open(path) as f:
            poses = json.load(f)
        err, disp = [], []
        for key, pose in poses.items():
            if pose is None:
                continue
            with open(os.path.join(folder, f"PerspCam0_{int(key):04d}_pose.json")) as f:
                truth = np.array(json.load(f)["t_wc_w"])
            e = -cv2.Rodrigues(np.array(pose["rvec"]))[0].T @ np.array(pose["tvec"]) - truth
            if np.linalg.norm(e) > 10:
                continue
            col = (truth[0] / res + width / 2) / width * 8
            row = (height / 2 - truth[1] / res) / height * 16
            err.append(e)
            disp.append([-(width / 8 - width // 8) * np.floor(col) * res,
                         (height / 16 - height // 16) * np.floor(row) * res])
        if len(err) < 5:
            print(f"{kind:8s} map {m:7s} query {q:7s} {method:10s} n={len(err):3d}: too few poses")
            continue
        err, disp = np.array(err), np.array(disp)
        # what remains without a constant offset; the offset is taken from the same queries
        rest = np.linalg.norm(err - np.median(err, axis=0), axis=1)
        slope = [np.polyfit(disp[:, i], err[:, i], 1)[0] for i in (0, 1)]
        print(f"{kind:8s} map {m:7s} query {q:7s} {method:10s} n={len(err):3d} mean error east/north/up "
              + " ".join(f"{v:5.2f}" for v in err.mean(0))
              + " m; displacement by the authors' stitching at the queries east/north " + " ".join(f"{v:5.2f}" for v in disp.mean(0))
              + " m; slope " + " ".join(f"{v:5.2f}" for v in slope)
              + f"; {100 * np.sum(rest < 1) / len(poses):.0f} % within 1 m without the median error")


if __name__ == "__main__":
    main(sys.argv[1])
