"""Cut a window out of the Jezero HiRISE products so that MARTIAN fits in a small machine.

The elevation model keeps its full resolution (1 m/post) and the ortho-image its 0.25 m/pixel.
The window size is chosen so that the map has the same remainders (W % 8, H % 16) as the full
map: the tile stitching of the authors' code then behaves as it does with the complete terrain.
"""
import os
import re
import sys

import numpy as np
import rasterio
import yaml
from PIL import Image
from rasterio.windows import Window

DTM = "DTEEC_045994_1985_046060_1985_U01.IMG"
ORTHO = "ESP_046060_1985_RED_{}_01_ORTHO.JP2"
MAP_RES = 0.25


def pick(target, scale, tiles, full):
    """Largest number of posts <= target with the same tile remainder as the full map."""
    wanted = int(full * scale / MAP_RES) % tiles
    n = target
    while int(n * scale / MAP_RES) % tiles != wanted:
        n -= 1
    return n


def main(src, dst, target):
    os.makedirs(dst, exist_ok=True)
    path = os.path.join(src, DTM)
    with open(path, "rb") as f:
        head = f.read(8000).decode("latin-1")

    def value(key):
        return re.search(r"\b" + key + r"\s*=\s*([-\d.]+)", head).group(1)

    record, lines, samples = (int(value(k)) for k in ("RECORD_BYTES", "LINES", "LINE_SAMPLES"))
    scale = float(value("MAP_SCALE"))
    rows, cols = pick(target, scale, 16, lines), pick(target, scale, 8, samples)
    r0, c0 = (lines - rows) // 2, (samples - cols) // 2
    full = np.memmap(path, dtype="<f4", mode="r", offset=record, shape=(lines, samples))
    crop = np.array(full[r0:r0 + rows, c0:c0 + cols])
    if crop.min() < -1e30:
        sys.exit("the window contains posts without data")

    # PDS label with the new sizes; the label is padded to one record
    label = open(path, "rb").read(record).decode("latin-1")
    label = label[:label.rindex("END") + 3]
    new_record = max(4 * cols, len(label) + 200)
    if new_record != 4 * cols:
        sys.exit("window too narrow for the label")
    for key, val in (("RECORD_BYTES", new_record), ("FILE_RECORDS", rows + 1),
                     ("LINES", rows), ("LINE_SAMPLES", cols)):
        label = re.sub(r"(\b" + key + r"\s*=\s*)\d+", lambda m, v=val: m.group(1) + str(v), label, count=1)
    dtm_out = os.path.join(dst, "dtm_crop.IMG")
    with open(dtm_out, "wb") as f:
        f.write((label + "\r\n").encode("latin-1").ljust(new_record, b" "))
        crop.astype("<f4").tofile(f)

    out = {}
    for name in "AC":
        with rasterio.open(os.path.join(src, ORTHO.format(name))) as im:
            fx, fy = im.width / samples, im.height / lines
            img = im.read(1, window=Window(round(c0 * fx), round(r0 * fy), round(cols * fx), round(rows * fy)))
            print(name, "ortho", im.width, im.height, im.dtypes, "factor", fx, fy, "crop", img.shape, img.min(), img.max())
        out[name] = os.path.join(dst, f"ortho_{name}.png")
        Image.fromarray(img).save(out[name])

    with open("/opt/martian/configs/jezero.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["Terrain"].update(dtm_file=dtm_out, high_res_ortho=out["A"], low_res_ortho=out["C"])
    with open(os.path.join(dst, "jezero_crop.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    print(f"window: rows {r0}+{rows}, cols {c0}+{cols}, scale {scale}, relief {crop.min():.1f}..{crop.max():.1f} m")
    print("map pixels", int(cols * scale / MAP_RES), int(rows * scale / MAP_RES),
          "full map", int(samples * scale / MAP_RES), int(lines * scale / MAP_RES))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2400)
