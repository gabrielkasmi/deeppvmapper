# DeepPVMapper — deployable image (current pipeline, no functional change).
#
# Build:   docker build --platform linux/amd64 -t deeppvmapper:dev .
# Run:     docker run --gpus all -v /path/to/workspace:/workspace \
#              -e DEPTS="017:2024" deeppvmapper:dev
#
# Layout:
#   /opt/deeppvmapper   code (this repo)                       -- in the image
#   /workspace          mounted volume (RunPod pod volume):
#     images/           BD ORTHO downloads (deleted after each successful dept;
#                       BD TOPO is queried from the IGN WFS, nothing to download)
#     output/           outputs + pipeline_log.txt (+ timings_{dpt}_{year}.json
#                       with PROFILE=1)
#   The run config is the repo's config.yml (/opt/deeppvmapper/config.yml),
#   edited in place by run.sh for each department.
#   /root/dpvm-temp     temp_dir, on the container's local disk: the decode
#                       cache writes/reads ~2 GB per tile, keep it off a
#                       network volume.

# Plain Ubuntu rather than nvidia/cuda: the torch wheels bundle their own
# CUDA/cuDNN libraries, and nvidia/cuda images set NVIDIA_REQUIRE_CUDA, which
# makes the container refuse to start on hosts whose driver is older than the
# image's CUDA version. cu128 wheels run on drivers >= 525 (CUDA 12
# minor-version compatibility; Blackwell GPUs need >= 570 anyway).
FROM ubuntu:24.04

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# GDAL Python bindings from apt (python3-gdal) so they always match the system
# GDAL -- no source build of the `GDAL` pip package. Ubuntu 24.04 ships GDAL
# 3.8 built against numpy 1.26, which satisfies the numpy<2 pin.
# wget + 7zip (7z/7zr) are used by download_images.py.
# openssh-server + tmux: shell access on RunPod (see docker-entrypoint.sh) and
# runs that survive a disconnect.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip \
        python3-gdal python3-numpy gdal-bin libopenjp2-7 \
        wget ca-certificates 7zip \
        openssh-server tmux nano \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd \
    && sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin prohibit-password/; s/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config

# venv that still sees the apt-installed osgeo + numpy
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# torch from the CUDA wheel index (bundles its own CUDA/cuDNN libraries).
# cu128 builds carry kernels for every GPU generation up to Blackwell
# (RTX 50xx, RTX PRO 6000, B200: sm_100/sm_120); the cu124 builds had none
# for those ("no kernel image is available for execution on the device").
RUN pip install torch==2.7.1 torchvision==0.22.1 \
        --index-url https://download.pytorch.org/whl/cu128

# GPU JP2 decoding (decoder: 'auto' / 'gpu'): NVIDIA nvImageCodec, Apache 2.0
# Python bindings over the nvJPEG2000 library (proprietary, redistributable,
# same status as the CUDA/cuDNN libraries shipped in the torch wheels). Not
# imported in the build check: it needs a GPU driver, absent from the builder.
RUN pip install "nvidia-nvimgcodec-cu12[all]==0.10.1.12"

WORKDIR /opt/deeppvmapper
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && python -c "from osgeo import gdal, gdal_array; import numpy, torch; \
import rasterio, pypvroof; from pypvroof import characterize_roofs, installed_capacity; \
print('gdal', gdal.__version__, 'rasterio', rasterio.__version__, '(gdal', rasterio.__gdal_version__ + ')', \
'numpy', numpy.__version__, 'torch', torch.__version__); \
assert gdal.GetDriverByName('JP2OpenJPEG'), 'GDAL built without OpenJPEG'"

COPY . .
RUN chmod +x run.sh docker-entrypoint.sh

ENV CODE_DIR=/opt/deeppvmapper \
    WORKSPACE=/workspace \
    OUTPUT_DIR=/workspace/output \
    DOWNLOADS_DIR=/workspace/downloads \
    TEMP_DIR=/root/dpvm-temp \
    LOG_FILE=/workspace/output/pipeline_log.txt

EXPOSE 22

ENTRYPOINT ["/opt/deeppvmapper/docker-entrypoint.sh"]
