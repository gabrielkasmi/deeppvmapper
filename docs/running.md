# Running

## Hardware

- NVIDIA GPU with **24 GB** (tested: RTX PRO 4000 Blackwell). Peak ~23 GB:
  ~14 GB for the JP2 decoding of the next tile + ~8 GB for classification
  (batch 512, fp16). With less: `decoder: cpu` and / or a lower `cls_batch_size`.
- CPU / RAM: tested with 48 vCPU and 125 GB RAM; the thread pools follow the
  CPU quota of the container (`runtime.py`).
- Disk: the images of a département take ~15–30 GB extracted (D013: 24 GB),
  plus about as much for the 7z archives during the extraction. `run.sh`
  prefetches the next département while the current one runs, so plan
  **~100 GB** for `WORKSPACE` (images + outputs) and ~30 GB for `TEMP_DIR`
  (~4 GB per département). Images and temp are deleted after success.
  On RunPod, mount a volume on `/workspace`: without one, `/workspace` is on
  the container disk and a 50 GB disk fills up.
- Network access to Hugging Face, the IGN Géoplateforme and Geofabrik.

## Docker (recommended)

```bash
docker run --gpus all -v /path/to/workspace:/workspace \
  -e DEPTS="013:2026 007:2026" ghcr.io/gabrielkasmi/deeppvmapper:latest
```

With `DEPTS`, the container runs `run.sh`: for each département, download
(BD ORTHO, and in the background the OSM extract of the region) → `main.py` →
delete the images and the temp folder on success. Without `DEPTS` it stays idle (open a
shell, `tmux`, run by hand).

| variable | meaning |
|---|---|
| `DEPTS` | `dpt:year` pairs, 3-character codes (`013:2026`, `02A:2024`) |
| `MAX_TILES` | first N tiles of each département (test); keeps the images, turns `PROFILE` on |
| `PROFILE=1` | write `timings_{tag}.json` |
| `KEEP_DATA=1` | never delete the images |
| `STEPS=3` | step 3 only, from the arrays in `OUTPUT_DIR` (see [below](#step-3-only-recharacterization-cpu)) |
| `TEMP_DIR` | working dir (default `/root/dpvm-temp`, one sub-folder per département and year) |
| `OUTPUT_DIR` | outputs (default `/workspace/output`) |
| `PUBLIC_KEY` | starts sshd with this key. Set it in the RunPod template: the account keys are not always injected, and without it sshd is not started ("Connection refused" on the exposed port) |

Layout: images in `/workspace/images/D{dpt}_{year}`, outputs and
`pipeline_log.txt` in `/workspace/output`. Keep `TEMP_DIR` off the network
volume.

## From source

```bash
python main.py --dpt 13 --year 2026            # whole département, resumes if interrupted
python main.py --dpt 13 --max-tiles 10 --profile
python main.py --dpt 13 --clean                # discard previous progress
DEPTS="013:2026" WORKSPACE="$PWD/workspace" ./run.sh
```

## Step 3 only (recharacterization, CPU)

To recharacterize existing detections without the GPU or the images: put
the `arrays_{d}_{yyyy}.geojson` in `OUTPUT_DIR` and run with `STEPS=3`.
Stages 1 and 2 are switched off, no image is downloaded, a department whose
`characteristics_{d}_{yyyy}.csv` exists is skipped, one without arrays is
logged as FAIL.

```bash
docker run -d --name rerun -v /data/rerun:/workspace \
  -e STEPS=3 -e DEPTS="$(cat /data/rerun/DEPTS.txt)" \
  -e OUTPUT_DIR=/workspace/arrays -e TEMP_DIR=/workspace/temp \
  -e LOG_FILE=/workspace/pipeline_log.txt \
  ghcr.io/gabrielkasmi/deeppvmapper:latest
```

On RunPod, the Step-3 pod can also run the image itself (no `docker run`
inside a pod): set the same variables in the pod, or export them over SSH
and start `run.sh` in `tmux`. RunPod's SSH proxy (`…@ssh.runpod.io`) does
not allow `scp`: send the arrays with `runpodctl send` / `receive`.

### Without the image (generic pod)

The code needs Python ≤ 3.12 (numpy < 2, scipy < 1.14) and the GDAL bindings,
even for step 3 (`main.py` imports every stage). On a pod with another
Python and no GDAL (e.g. Ubuntu 20.04, Python 3.13):

```bash
cd /workspace
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
MAMBA_ROOT_PREFIX=/workspace/mamba ./bin/micromamba create -y -p /workspace/env \
  -c conda-forge python=3.12 gdal "numpy<2" "scipy<1.14"
export PATH=/workspace/env/bin:$PATH
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/gabrielkasmi/deeppvmapper
cd deeppvmapper && pip install -r requirements.txt
# torch loads the system libgcc_s, too old for conda's GDAL (GCC_12.0.0 not found):
export LD_PRELOAD="/workspace/env/lib/libgcc_s.so.1 /workspace/env/lib/libstdc++.so.6"
python -c "import torch; from osgeo import gdal; print('ok')"
STEPS=3 DEPTS="..." OUTPUT_DIR=... TEMP_DIR=/root/dpvm-temp bash run.sh
```

## Resuming

- Classification state is saved after every tile (`temp/raw_detection_results.json`).
- On a crash, `temp_dir` and the images are kept: rerun the same command.
- `run.sh` logs `OK` / `FAIL` per département in `pipeline_log.txt` and moves on.