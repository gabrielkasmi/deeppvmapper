# Running

## Hardware

- NVIDIA GPU with **24 GB** VRAM recommended (tested: RTX PRO 4000 Blackwell). Peak ~23 GB: tile decoding + classification (batch 512, fp16). With less: `decoder: cpu` and/or lower `cls_batch_size` in `config.yml`.
- CPU / RAM: thread pools follow the container's CPU quota (`runtime.py`).
- Disk: varies by country and zone size. Imagery tiles are deleted after success (unless `KEEP_DATA=1`). Plan space for images + outputs + temp.
- Network access to Hugging Face (model weights), the region's imagery source, surface model service, and reference layer services.

## Docker (recommended)

```bash
# France
docker run --gpus all -v /path/to/workspace:/workspace \
  -e DEPTS="013:2026" ghcr.io/gabrielkasmi/deeppvmapper:country-agnostic

# Other country
docker run --gpus all -v /path/to/workspace:/workspace \
  -e REGION=ch -e DEPTS="CH013:2023" ghcr.io/gabrielkasmi/deeppvmapper:country-agnostic
```

With `DEPTS` set, the container runs `run.py`: for each zone, download imagery → `main.py` → delete images and temp on success. Without `DEPTS` it stays idle (open a shell, `tmux`, run by hand).

| Variable | Meaning |
|---|---|
| `DEPTS` | `zone:year` pairs, space or comma separated |
| `REGION` | Region profile (`regions/{name}.yml` or a path), default `fr` |
| `BBOX` | `lon_min,lat_min,lon_max,lat_max` instead of the zone polygon |
| `MAX_TILES` | First N tiles of each zone (test); keeps images, turns `PROFILE` on |
| `PROFILE=1` | Write `timings_{tag}.json` |
| `KEEP_DATA=1` | Never delete the images |
| `STEPS=3` | Characterization + post-processing only, from existing `arrays_{tag}.geojson` |
| `TEMP_DIR` | Working dir (one sub-folder per zone and year) |
| `OUTPUT_DIR` | Outputs directory |
| `DOWNLOADS_DIR` | National datasets kept across zones (e.g. swissTLM3D, LOD2) |
| `PUBLIC_KEY` | Starts sshd with this key (RunPod) |

## From source

```bash
# Direct pipeline call (tiles already on disk)
python main.py --zone 13 --year 2026            # whole zone, resumes if interrupted
python main.py --zone 13 --max-tiles 10 --profile
python main.py --zone 13 --clean                # discard previous progress

# Multi-zone runner (downloads + pipeline + cleanup)
DEPTS="013:2026" REGION=fr WORKSPACE="$PWD/workspace" python run.py
DEPTS="CH013:2023" REGION=ch WORKSPACE="$PWD/workspace" python run.py
```

See [Running outside France](countries/country-agnostic.md) for the full list of supported regions and examples.

## Step 3 only (recharacterization, CPU)

To recharacterize existing detections without the GPU or the images: put the `arrays_{tag}.geojson` in `OUTPUT_DIR` and run with `STEPS=3`. Stages 1 and 2 are switched off, no image is downloaded, a zone whose `characteristics_{tag}.csv` exists is skipped.

```bash
STEPS=3 DEPTS="013:2026" OUTPUT_DIR=/data/arrays TEMP_DIR=/root/dpvm-temp python run.py
```

## Resuming

- Classification state is saved after every tile (`temp/raw_detection_results.json`).
- On a crash, `temp_dir` and the images are kept: rerun the same command.
- `run.py` logs `OK` / `FAIL` per zone in `pipeline_log.txt` and moves on.
