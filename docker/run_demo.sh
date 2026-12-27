#!/bin/bash
# Render the test data with MARTIAN, localize with the four methods and score. Finished steps are skipped.
# CYCLES_DEVICE=CPU renders without a GPU (the LoFTR models need one); N_QUERIES: queries per condition (100).
#   stages: crop render (or render_a, render_b) eval control tiles score (default: all); control and tiles
#   examine how the tiles of the map are put together
# /data/hirise: DTEEC_045994_1985_046060_1985_U01.IMG, ESP_046060_1985_RED_{A,C}_01_ORTHO.JP2 from
#   https://www.uahirise.org/PDS/DTM/ESP/ORB_045900_045999/ESP_045994_1985_ESP_046060_1985/
# /data/weights/loftr: unpacked weights_loftr.zip from https://huggingface.co/dpisanti/mbl-mars
set -eo pipefail
D=${DATA_DIR:-/data}; O=$D/out; N=${N_QUERIES:-100}; SIZE=${WINDOW:-2400}
# half size of the sampling area: the window minus half a search area (505 m) and a margin, plus half an image
export SAMPLE_HALF=${SAMPLE_HALF:-$(python -c "h=$SIZE*0.5048-40-505; print(f'{h+250},{h+187.5}')")}
mkdir -p "$O/poses" "$O/logs"
STAGES=${*:-crop render eval control tiles score}

martian() { (cd /opt/martian && /opt/blender/blender -b -t "${THREADS:-0}" --python-exit-code 1 --python /opt/mbl_mars/docker/render_martian.py \
    -- "$O/crop/jezero_crop.yaml" --mode dataset --generate_blend_file --dtm_resolution 100 --map_px_res 0.25 "$@"); }

queries() { # el az
  [ -f "$O/queries_$1_$2/done" ] && return
  martian --render_queries --query_dest "$O/queries_$1_$2" --samples "$N" --altitude_range 64 200 --sample_area \
    --sun_EL_range "$1" "$1" --sun_AZ_range "$2" "$2" > "$O/logs/queries_$1_$2.log" 2>&1
  touch "$O/queries_$1_$2/done"; echo "[demo] queries $1 $2 rendered"; }

maps() { # el az, all maps in one folder
  [ -f "$O/maps_authors/elev_$1_azim_$2/done" ] && return
  martian --render_map --save_map_depth --map_dest "$O/maps_authors" --tiles_x 8 --tiles_y 16 \
    --sun_EL_range "$1" "$1" --sun_AZ_range "$2" "$2" > "$O/logs/map_$1_$2.log" 2>&1
  touch "$O/maps_authors/elev_$1_azim_$2/done"; echo "[demo] map $1 $2 rendered"; }

evaluate() { # maps-kind map-el map-az query-el query-az method
  local tag="$1-map$2_$3-q$4_$5-$6" extra=(--method loftr --loftr_model_type "$6")
  [ -f "$O/poses/$tag.json" ] && return
  [ "$6" = sift ] && extra=(--method sift)
  local t0=$SECONDS
  POSES_OUT="$O/poses/$tag.json" python docker/run_eval.py "${extra[@]}" --loftr_weight_path "$D/weights/loftr" \
    --map_data_path "$O/maps_$1" --test_data_path "$O/queries_$4_$5" --dest_dir "$O/results_$1" \
    --elev_maps "$2" --azim_maps "$3" --elev_tests "$4" --azim_tests "$5" --n "$N" > "$O/logs/eval_$tag.log" 2>&1
  echo "[demo] $tag: $(grep 'pose error < 1 m' "$O/logs/eval_$tag.log") in $((SECONDS - t0)) s"; }

for stage in $STAGES; do case $stage in
  crop)   [ -f "$O/crop/jezero_crop.yaml" ] || python docker/crop_hirise.py "$D/hirise" "$O/crop" "$SIZE" ;;
  render)
          queries 40 180; maps 40 180; queries 10 0; maps 10 180 ;;
  render_a) queries 40 180; maps 40 180 ;;
  render_b) queries 10 0; maps 10 180 ;;
  eval)   for m in ${METHODS:-sift geo finetuned pretrained}; do evaluate authors 40 180 40 180 $m; evaluate authors 10 180 10 0 $m; done ;;
  eval_a) for m in ${METHODS:-sift geo finetuned pretrained}; do evaluate authors 40 180 40 180 $m; done ;;
  control) for c in "40 180 40 180" "10 180 10 0"; do read -r mel maz qel qaz <<< "$c"
            [ -f "$O/maps_exact/elev_${mel}_azim_$maz/done" ] || { python docker/exact_stitch.py "$O/maps_authors" "$O/maps_exact" "elev_${mel}_azim_$maz"
              touch "$O/maps_exact/elev_${mel}_azim_$maz/done"; }
            for m in ${METHODS:-sift geo finetuned pretrained}; do evaluate exact $c $m; done
          done ;;
  tiles)  python docker/check_tiles.py "$O" elev_40_azim_180 | tee "$O/tiles.txt" ;;
  score)  python docker/displacement.py "$O" | tee "$O/displacement.txt"; python docker/score.py "$O" | tee "$O/score.txt" ;;
esac; done
