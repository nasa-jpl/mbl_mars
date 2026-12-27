# Geo-LoFTR map-based localization (ICRA 2026): MARTIAN (Blender 4.0) to render the data + evaluate_mbl.py.
#
# Build:  docker build -t osrr/nasa-jpl__mbl_mars:demo .
# Run:    docker run --init --rm --gpus all -u $(id -u):$(id -g) -v <data>:/data osrr/nasa-jpl__mbl_mars:demo
#         <data>/hirise   the HiRISE files of the Jezero site and <data>/weights/loftr the released weights
#                         (docker/run_demo.sh lists the files; it does not download anything)
#         Needs an NVIDIA GPU with 6 GB, 6 GB of RAM and about 5 GB of disk; several hours for all steps.
FROM python:3.9-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git unzip xz-utils \
        libegl1 libgl1 libglib2.0-0 libgomp1 libice6 libsm6 libx11-6 libxext6 libxfixes3 libxi6 \
        libxkbcommon0 libxrender1 libxxf86vm1 \
    && rm -rf /var/lib/apt/lists/*

# evaluate_mbl.py: versions of requirements.txt, only the packages that it imports
# (typing_extensions first: the PyTorch index offers only a source package that does not build there)
RUN pip install --no-cache-dir typing_extensions==4.5.0 numpy==1.24.4 pillow==10.2.0 \
    && pip install --no-cache-dir torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118 \
    && pip install --no-cache-dir numpy==1.24.4 scipy==1.10.1 matplotlib==3.7.5 opencv-python-headless==4.9.0.80 \
        einops==0.6.1 kornia==0.7.0 yacs==0.1.8 loguru==0.7.2 joblib==1.2.0 h5py==3.11.0 seaborn==0.13.2 \
        pandas==2.0.3 pillow==10.2.0 PyYAML==6.0.1 pytorch-lightning==1.9.5 albumentations==1.3.1 rasterio==1.3.10

# Blender 4.0.2 with the packages that MARTIAN imports in Blender's own Python 3.10
RUN curl -fsSL --retry 5 https://download.blender.org/release/Blender4.0/blender-4.0.2-linux-x64.tar.xz -o /tmp/b.tar.xz \
    && mkdir /opt/blender && tar -xf /tmp/b.tar.xz -C /opt/blender --strip-components=1 && rm /tmp/b.tar.xz \
    && /opt/blender/4.0/python/bin/python3.10 -m ensurepip \
    && /opt/blender/4.0/python/bin/python3.10 -m pip install --no-cache-dir numpy==1.23.5 scipy==1.10.1 \
        matplotlib==3.7.5 opencv-python-headless==4.7.0.72 imageio==2.31.1 Pillow==9.5.0 PyYAML==6.0.1

# MARTIAN and the terrain importer (GPL-3.0 or later) that its setup script fetches, both downloaded here and not
# part of this repository; main.py imports the importer as a package
RUN apt-get update && apt-get install -y --no-install-recommends zip && rm -rf /var/lib/apt/lists/* \
    && git clone https://github.com/nasa-jpl/martian.git /opt/martian && cd /opt/martian \
    && git checkout f03c16d && ./scripts/setup_dtm_importer.sh \
    && unzip -q blender_addons/hirise_dtmimporter/dtmimporter.zip -d blender_addons/hirise_dtmimporter \
    && chmod -R a+rwX /opt/martian

COPY . /opt/mbl_mars
RUN chmod -R a+rX /opt/mbl_mars
ENV HOME=/tmp/home MPLCONFIGDIR=/tmp/home/mpl PYTHONUNBUFFERED=1 OPENCV_IO_ENABLE_OPENEXR=1 NVIDIA_DRIVER_CAPABILITIES=all
RUN useradd -m demo && mkdir -p /tmp/home && chmod 1777 /tmp/home
WORKDIR /opt/mbl_mars
USER demo
CMD ["bash", "docker/run_demo.sh"]
