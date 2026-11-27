# DeepPVMapper — deployable image (current pipeline, no functional change).
#
# Build:   docker build --platform linux/amd64 -t deeppvmapper:dev .
# Run:     docker run --gpus all -v /path/to/workspace:/workspace \
#              -e DEPTS="017:2024" deeppvmapper:dev
#
# Layout:
#   /opt/deeppvmapper   code (this repo)                       -- in the image
#   /workspace          mounted volume (RunPod pod volume):
#     weights/          model_bdappv_cls.pth, model_bdappv_seg.pth -- downloaded
#                       from Hugging Face on the first run when absent
#     images/           BD ORTHO downloads (deleted after each successful dept;
#                       BD TOPO is queried from the IGN WFS, nothing to download)
#     output/           outputs + timings_{dpt}.json
#     dpvm-run/         config.yml (seeded from the template on first run,
#                       then edited per department) + pipeline_log.txt. Kept
#                       apart from a legacy /workspace/deeppvmapper/config.yml
#                       so an old run config is never picked up by mistake.
#   /root/dpvm-temp     temp_dir, on the container's local disk: the decode
#                       cache writes/reads ~2 GB per tile, keep it off a
#                       network volume.

# Plain Ubuntu rather than nvidia/cuda: the torch wheels bundle their own
# CUDA/cuDNN libraries, and nvidia/cuda images set NVIDIA_REQUIRE_CUDA, which
# makes the container refuse to start on hosts whose driver is older than the
# image's CUDA version. cu124 wheels only need a driver >= 525.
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
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip \
        python3-gdal python3-numpy gdal-bin libopenjp2-7 \
        wget ca-certificates 7zip \
    && rm -rf /var/lib/apt/lists/*

# venv that still sees the apt-installed osgeo + numpy
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# torch from the CUDA wheel index (bundles its own CUDA/cuDNN libraries)
RUN pip install torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu124

WORKDIR /opt/deeppvmapper
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && python -c "from osgeo import gdal, gdal_array; import numpy, torch; \
import rasterio, pypvroof; from pypvroof import MetadataExtraction; \
print('gdal', gdal.__version__, 'rasterio', rasterio.__version__, '(gdal', rasterio.__gdal_version__ + ')', \
'numpy', numpy.__version__, 'torch', torch.__version__); \
assert gdal.GetDriverByName('JP2OpenJPEG'), 'GDAL built without OpenJPEG'"

COPY . .
RUN chmod +x run.sh docker-entrypoint.sh

ENV CODE_DIR=/opt/deeppvmapper \
    WORKSPACE=/workspace \
    MODEL_DIR=/workspace/weights \
    OUTPUT_DIR=/workspace/output \
    TEMP_DIR=/root/dpvm-temp \
    CONFIG_FILE=/workspace/dpvm-run/config.yml \
    LOG_FILE=/workspace/dpvm-run/pipeline_log.txt

ENTRYPOINT ["/opt/deeppvmapper/docker-entrypoint.sh"]
