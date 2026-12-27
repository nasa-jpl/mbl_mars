"""Run the unmodified evaluate_mbl.py and record the pose of every PnP call.

The script stores only the size of the error, so cv2.solvePnPRansac is wrapped to keep the pose.
Match figures are drawn for the first two queries only. POSES_OUT names the JSON file to write.
"""
import json
import os
import re
import runpy
import sys

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402

sys.path.insert(0, os.getcwd())
from utils import plot_utils  # noqa: E402

poses, current = {}, {"id": None}
imread, solve, draw = cv2.imread, cv2.solvePnPRansac, plot_utils.show_matches_on_map


def record_imread(path, *args, **kwargs):
    found = re.search(r"PerspCam0_(\d+)\.png$", str(path))
    if found:
        current["id"] = int(found.group(1))
        poses[current["id"]] = None
    return imread(path, *args, **kwargs)


def record_solve(points3d, points2d, *args, **kwargs):
    ok, rvec, tvec, inliers = solve(points3d, points2d, *args, **kwargs)
    if ok:
        poses[current["id"]] = {"rvec": rvec.ravel().tolist(), "tvec": tvec.ravel().tolist(),
                                "matches": len(points2d), "inliers": len(inliers)}
    return ok, rvec, tvec, inliers


def draw_some(*args, **kwargs):
    if current["id"] is not None and current["id"] < 2:
        draw(*args, **kwargs)


cv2.imread, cv2.solvePnPRansac, plot_utils.show_matches_on_map = record_imread, record_solve, draw_some
sys.argv = ["evaluate_mbl.py"] + sys.argv[1:]
runpy.run_path("evaluate_mbl.py", run_name="__main__")
with open(os.environ["POSES_OUT"], "w") as f:
    json.dump(poses, f)
print("[eval] poses saved:", len(poses))
