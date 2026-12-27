"""Localization accuracy from the saved poses and the ground truth written by MARTIAN (own code)."""
import glob
import json
import os
import re
import sys

import cv2
import numpy as np

PAPER = {("40_180", "40_180"): {"geo": 87.2, "finetuned": 49.4, "pretrained": 22.0, "sift": 24.0},
         ("10_180", "10_0"): {"geo": 54.2, "finetuned": 46.3, "pretrained": 13.0, "sift": 4.8}}


def errors(pose_file, query_dir):
    with open(pose_file) as f:
        poses = json.load(f)
    out = []
    for key, pose in sorted(poses.items(), key=lambda kv: int(kv[0])):
        with open(os.path.join(query_dir, "cam_poses", f"PerspCam0_{int(key):04d}_pose.json")) as f:
            truth = np.array(json.load(f)["t_wc_w"])
        if pose is None:
            out.append(np.inf)
            continue
        rot = cv2.Rodrigues(np.array(pose["rvec"]))[0]
        out.append(np.linalg.norm(-rot.T @ np.array(pose["tvec"]) - truth))
    return np.array(out)


def main(root):
    table = {}
    print(f"{'maps':12s} {'map':>7s} {'query':>7s} {'method':>10s}   n   @0.5   @1m   @2m   @5m  @10m  median  paper@1m")
    for path in sorted(glob.glob(os.path.join(root, "poses", "*.json"))):
        kind, m, q, method = re.match(r"(\w+?)-map(\w+)-q(\w+)-(\w+)\.json", os.path.basename(path)).groups()
        el, az = q.split("_")
        err = errors(path, os.path.join(root, f"queries_{q}", f"elev_{el}_azim_{az}"))
        acc = [100 * np.mean(err < t) for t in (0.5, 1, 2, 5, 10)]
        table[(kind, m, q, method)] = acc[1]
        ref = PAPER.get((m, q), {}).get(method, float("nan"))
        print(f"{kind:12s} {m:>7s} {q:>7s} {method:>10s} {len(err):4d} " + " ".join(f"{a:5.1f}" for a in acc)
              + f"  {np.median(err):6.2f}  {ref:6.1f}")
    cells = {(m, q, k): abs(table[("authors", m, q, k)] - v) for (m, q), refs in PAPER.items()
             for k, v in refs.items() if ("authors", m, q, k) in table}
    if len(cells) < 8:
        print(f"[demo] RESULT: INCOMPLETE ({len(cells)} of 8 cells)")
        return
    near = sum(d <= 15 for d in cells.values())
    a, b = ({k: table[("authors", m, q, k)] for k in refs} for (m, q), refs in PAPER.items())
    best = all(t["geo"] == max(t.values()) for t in (a, b))
    order = b["geo"] >= b["finetuned"] > b["pretrained"] > b["sift"]
    print(f"L1: {near} of 8 cells within 15 points; L2: Geo best in both {best}, order in the hard pair {order}")
    print("[demo] RESULT:", "PASS" if near >= 7 and best and order else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1])
