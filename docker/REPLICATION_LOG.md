---
venue: ICRA
year: 2026
repo: nasa-jpl__mbl_mars
url: https://github.com/nasa-jpl/mbl_mars
commit: e1590f0
paper: Geometry-aided Vision-based Localization of Future Mars Helicopters in Challenging Illumination Conditions
languages: Python (PyTorch)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/crop_hirise.py, docker/render_martian.py, docker/run_eval.py, docker/score.py, docker/exact_stitch.py, docker/displacement.py, docker/check_tiles.py, docker/suggested_fix.patch
base_image: python:3.9-slim-bookworm
gpu_required: "yes"
data: "downloaded: HiRISE elevation model and ortho-images of Jezero (0.82 GB) and the released weights (0.82 GB); maps and queries rendered from them with the authors' MARTIAN"
demo: renders 2 maps and 2 x 100 queries with MARTIAN, localizes them with the unchanged evaluate_mbl.py (Geo-LoFTR, fine-tuned and pretrained LoFTR, SIFT) and recomputes the accuracy from the saved poses
run_command: docker build -t osrr/nasa-jpl__mbl_mars:demo . && docker run --init --rm --gpus all -u $(id -u):$(id -g) -v <data>:/data osrr/nasa-jpl__mbl_mars:demo
result: partial
result_detail: "accuracy at 1 m, Geo/fine-tuned/pretrained/SIFT: same sun 81/63/8/10 % (paper 87.2/49.4/22.0/24.0), sun azimuth 180 deg apart 77/59/10/8 % (paper 54.2/46.3/13.0/4.8); 7 of 8 values within 15 points, same order; BUT the map tiles are pasted with a drift of up to 3.7 m, and on a correctly stitched map SIFT gets 100 % and Geo-LoFTR 0 % at 1 m"
fixes: "typing_extensions installed before torch; zip added for MARTIAN's setup script and the importer unpacked as a package; Cycles GPU selected explicitly (OptiX); two memory-hungry MARTIAN helpers replaced by equivalents; terrain cropped to 2.35 x 2.40 km"
image_size: 7.39 GB
build_minutes: 15
work_minutes: 590
date: "2026-12-26"
---

## Summary

This is `partial`: the paper's own test set was not used, and two of the eight light conditions were run. The released weights and code give the paper's ranking on data that I rendered with the authors' own tool from public
HiRISE products. Geo-LoFTR is the best method at 1 m in both light conditions, and 7 of 8 accuracies are within 15 points
of the paper. But the loader puts the map image together with a drift, and in condition A (same sun) the accuracy at 1 m
mostly measures that drift: on a correctly stitched map the ranking of Geo-LoFTR and SIFT is reversed. The authors' own
maps were not seen; that they have the same drift is inferred.

## Repository

`evaluate_mbl.py` registers query images on a 1 km2 area of an ortho map and gets the pose with RANSAC-PnP. The weights
are open (Hugging Face). The authors' test data is on the JPL Dataverse (doi 10.48577/jpl.7JFBOE, CC0; test maps in one tar
of 739 GB, queries 4.2 GB). Its robots.txt disallows all automated clients, so I did not download it (I made one metadata
request and two 1 kB reads while checking). The maps and queries here come from MARTIAN (f03c16d, Blender 4.0.2).

## Steps

1. The HiRISE server answered many requests with HTTP 500; a slow, resumable loop got the files in about 35 minutes.
2. Build: `typing_extensions` had to come before torch (the PyTorch index has only a source package); MARTIAN's setup script
   needs `zip`, and its code imports the terrain importer as a package, so the zip is also unpacked.
3. The full terrain (95 million posts) does not fit in this machine. `crop_hirise.py` cuts the central 2327 x 2377 posts at
   full resolution. The size keeps the remainders of the full map (width % 8 = 5, height % 16 = 15), see the control.
4. `render_martian.py` runs MARTIAN with `jezero.yaml` (only the file paths changed). It fills the mesh with arrays and uses a
   ray cast for the camera height, because the original helpers copy the whole mesh through Python for each query.
5. The first two render attempts built the BVH on the CPU for each image (37 s) and hit the time limit. OptiX needs 8 s.
   One container lost the GPU after a systemd reload of the host and was repeated.
6. The criterion was written before the first run: at least 7 of 8 values within 15 points, Geo-LoFTR best in both
   conditions, and the paper's order in the hard one. Later notes in that file: OptiX, sampling area, shorter control.

## Result

Accuracy in %, 100 queries per condition, 64-200 m altitude, recomputed from the saved poses (equal to the script's output):

| condition | method | 1 m | paper 1 m | 2 m | 10 m | median error |
|---|---|---|---|---|---|---|
| A: queries and map EL 40, AZ 180 | Geo-LoFTR | 81 | 87.2 | 100 | 100 | 0.64 m |
| | fine-tuned LoFTR | 63 | 49.4 | 93 | 100 | 0.85 m |
| | pretrained LoFTR | 8 | 22.0 | 56 | 100 | 1.82 m |
| | SIFT | 10 | 24.0 | 62 | 100 | 1.71 m |
| B: queries EL 10, AZ 0; map EL 10, AZ 180 | Geo-LoFTR | 77 | 54.2 (outside) | 97 | 98 | 0.74 m |
| | fine-tuned LoFTR | 59 | 46.3 | 92 | 100 | 0.92 m |
| | pretrained LoFTR | 10 | 13.0 | 51 | 75 | 1.97 m |
| | SIFT | 8 | 4.8 | 29 | 35 | - (65 % not localized) |

**Control: the map tiles.** The loader pastes the 8 x 16 image tiles at `floor(size / tiles)`. For the full map
(26949 x 57615 px, computed from the HiRISE label) each tile loses 0.63 px in x and 0.94 px in y, so the image drifts against
the depth map and the poses by up to 1.1 m and 3.5 m. The paper's curves for SIFT and pretrained LoFTR rise almost
linearly up to about 4 m, as such a drift would produce. In my runs their errors follow the predicted drift (slope 1.0-1.07 in A).
With the same tiles stitched exactly (condition A, 100 queries):

| method | 1 m, authors' stitching | 1 m, exact stitching | median, exact | mean error east/north, exact |
|---|---|---|---|---|
| SIFT | 10 | **100** | 0.10 m | 0.06 / -0.07 m |
| Geo-LoFTR | 81 | **0** | 1.49 m | 0.11 / -1.51 m |

Geo-LoFTR has a constant offset of 1.5 m to the south on a correct map, opposite to the mean drift. The likely
reason is that it was trained on maps with the drift and learned its average; I did not check the training data. Its advantage at 1 m
therefore does not show better matching in condition A. Its robustness in condition B (98 % within 10 m,
SIFT 35 %) does not depend on this. I did not run B or the other two LoFTR models with exact stitching.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/nasa-jpl__mbl_mars.git
cd nasa-jpl__mbl_mars
# <data>/hirise and <data>/weights/loftr: files and addresses are listed at the top of docker/run_demo.sh
docker build -t osrr/nasa-jpl__mbl_mars:demo .
docker run --init --rm --gpus all -u $(id -u):$(id -g) -v <data>:/data osrr/nasa-jpl__mbl_mars:demo
```

About 4 hours on a Quadro P3000 (6 GB). Finished steps are skipped when the command is repeated.

## Limitations / notes

- Differences from the paper: 5.6 km2 of terrain instead of the whole model, 100 queries instead of 500, two of the eight
  light conditions of Fig. 4 and 5. The queries stay 0.5 km inside the window, so the drift at the queries is near its mean and never near zero.
  This lowers SIFT and pretrained LoFTR and may raise the two fine-tuned models.
- The whole Jezero model was also the source of the training data; I cannot tell whether my window overlaps training views.
- That the authors' published maps have the same drift is inferred from the code, the label and the curves, not seen in the files.
- Not tested: SuperPoint baselines, simulated day, Mars 2020 descent images, `geo_ctx`, pose priors. No training was run.
- The README names `evaluate_matching_mars.py` and `./configs/`, which are `evaluate_mbl.py` and `./config/`.
- `work_minutes` is elapsed time; almost 3 hours of it were waiting for the shared GPU and about 1.7 hours the two slow renders.
- Review: accuracies and mean errors recomputed from the saved poses with separate code: same values. The
  drift is confirmed in the source and in the files: MARTIAN writes tiles 1174 or 1175 px wide and 599 or 600 px high, and
  `paste_map_tiles` places all of them every 1174 and 599 px. The criterion written before the runs is met.

## Reviewer note (2026-12-26)

- Result changed from `success` to **partial**. The maps and queries are our own renderings, not the authors' test set (which its site closes
  to automatic clients); 2 of 8 light conditions and 100 instead of 500 queries were run; and the control with exact stitching
  reverses the order of SIFT and Geo-LoFTR at 1 m in condition A.
- No number was changed. The numbers were not computed again here.

## Test of this branch (2026-12-27)

Everything was run again on a second computer (RTX 3090, shared with other jobs; 2 CPU cores): new downloads, new renderings, the same
criterion. Here the maps and queries were rendered on the CPU (`CYCLES_DEVICE=CPU`, new option), because the GPU was in use. The control
now has both light conditions and all four methods, and `docker/check_tiles.py` and `docker/suggested_fix.patch` are new.

Within 1 m, in % of 100 queries (within 10 m in brackets):

| condition | method | paper | first computer | here | here, exact stitching | exact stitching, median error removed |
|---|---|---|---|---|---|---|
| A | Geo-LoFTR | 87.2 | 81 | 83 (100) | 0 (100) | 100 |
| | fine-tuned LoFTR | 49.4 | 63 | 62 (100) | 50 (100) | 100 |
| | pretrained LoFTR | 22.0 | 8 | 8 (100) | 100 (100) | 100 |
| | SIFT | 24.0 | 10 | 9 (100) | 100 (100) | 100 |
| B | Geo-LoFTR | 54.2 | 77 | 72 (99) | 4 (99) | 93 |
| | fine-tuned LoFTR | 46.3 | 59 | 57 (100) | 47 (100) | 100 |
| | pretrained LoFTR | 13.0 | 10 | 10 (75) | 68 (73) | 68 |
| | SIFT | 4.8 | 8 | 9 (36) | 34 (38) | 34 |

- The criterion is met again (7 of 8 within 15 points, Geo-LoFTR best in both, paper's order in B).
- Mean error to the north with exact stitching, A / B: Geo-LoFTR -1.51 / -1.43 m, fine-tuned -1.07 / -1.01 m, pretrained 0.00 / 0.01 m,
  SIFT -0.07 / 0.11 m. Only the two models trained on MARTIAN data have an offset, so it does not come from the pipeline.
- The last column was computed after seeing the results, and the median is taken from the same queries: it shows the spread of the
  errors, it is not an accuracy.
- Test without a matcher (`check_tiles.py`, condition A): each query is projected onto the map with its true pose and the map depth, and
  compared with the pasted image (median correlation 0.989). The image is 0.50 to 3.00 m too far north and up to 0.75 m too far west at
  the queries, as expected from the tile sizes (median difference 0.25 m = 1 pixel). With exact stitching the shift is at most 1 pixel.
- With whole pixels the largest displacement is 4 px in x and 15 px in y, 3.9 m (the 3.7 m given above comes from the fractions).
- `docker/suggested_fix.patch`: the loader then returns exactly the image of the tiles put side by side (0 different pixels; 92 % differ
  with the present code).
- For the full map (26949 x 57615 px, 8 x 16 tiles), a method with no error of its own would have 20 % of the places within 1 m, 49 % within
  2 m, 75 % within 3 m and 100 % within 4 m. In Fig. 4 (40 deg) the paper's four methods without training on MARTIAN data have 20.0 to 26.4 % at
  1 m, and their curves also become flat at about 4 m. This agrees with a drift in the maps of the paper, but we have not seen these maps.
- When the map size is a multiple of the numbers of tiles, the present code is exact. We found no option of MARTIAN that makes it so:
  the size is `int(size in m / map_px_res)`, and the README gives 0.25 m/px and 8 x 16 tiles for this terrain.
- Last test, from a fresh clone of the branch, all steps with rendering on the GPU (OptiX) and `N_QUERIES=10`: all steps ran, in 48 minutes, and
  the demo ended with `FAIL` (5 of 8 values within 15 points, and SIFT and pretrained LoFTR equal in B). One query is 10 points here, so this
  only tests that everything runs. The criterion was not changed. Geo-LoFTR was the best again (80 and 70 %), and 0 % with exact stitching.
