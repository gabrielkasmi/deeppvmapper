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
  -e ZONES="013:2026" ghcr.io/gabrielkasmi/deeppvmapper:country-agnostic

# Other country
docker run --gpus all -v /path/to/workspace:/workspace \
  -e REGION=ch -e ZONES="CH013:2023" ghcr.io/gabrielkasmi/deeppvmapper:country-agnostic
```

With `ZONES` set, the container runs `run.py`: for each zone, download imagery → `main.py` → delete images and temp on success. Without `ZONES` it stays idle (open a shell, `tmux`, run by hand).

| Variable | Meaning |
|---|---|
| `ZONES` | `zone:year` pairs, space or comma separated; `zone:latest` (or `zone` alone) resolves the latest imagery year available (STAC sources) |
| `REGION` | Region profile (`regions/{name}.yml` or a path), default `fr` |
| `BBOX` | `lon_min,lat_min,lon_max,lat_max` instead of the zone polygon |
| `MAX_TILES` | First N tiles of each zone (test); keeps images, turns `PROFILE` on |
| `PROFILE=1` | Write `timings_{tag}.json` |
| `KEEP_DATA=1` | Never delete the images |
| `STEPS=3` | Characterization + post-processing only, from existing `arrays_{tag}.geojson` |
| `TEMP_DIR` | Working dir (one sub-folder per zone and year) |
| `OUTPUT_DIR` | Outputs directory |
| `RUN_CONFIG_FILE` | Effective per-run config passed to `main.py` (default: `TEMP_DIR/config.run.yml`, then `OUTPUT_DIR/config.run.yml`, then the system temp dir). The tracked `config.yml` is never modified |
| `DOWNLOADS_DIR` | National datasets kept across zones (e.g. swissTLM3D, LOD2) |
| `PUBLIC_KEY` | Starts sshd with this key (RunPod) |

## Latest imagery year (`zone:latest`)

`ZONES` accepts `zone:latest` — or `zone` with no year at all: the latest
imagery year available for the zone is resolved **before** the run, and the
pipeline then runs on that concrete year (image folders, output names, logs
and resume all carry the resolved year).

```bash
ZONES="CH061:latest" REGION=ch BBOX=8.28,47.03,8.34,47.07 python run.py
# same thing, without the keyword:
ZONES="CH061" REGION=ch BBOX=8.28,47.03,8.34,47.07 python run.py
```

Currently supported for **STAC imagery catalogues** (e.g. Switzerland,
`regions/ch.yml`): the STAC API is queried without a date filter and the
newest item year intersecting the zone wins. A zone with no intersecting item,
or a source that cannot resolve `latest` yet (grid/listing/index catalogues,
WMS/WCS services, custom sources — they bake the year into URL templates or
profile `{year: ...}` mappings), fails with an explicit error asking for
`zone:year`. Generalizing `latest` to every source is tracked in the GitHub
issue "latest imagery year".

`download_images.py` accepts the same keyword:
`python download_images.py CH061 latest --region ch --bbox 8.28,47.03,8.34,47.07`.
`run.py` accepts `zone:latest` too (resolved up front, before any folder is named).

## From source

```bash
# Direct pipeline call (tiles already on disk)
python main.py --zone 13 --year 2026            # whole zone, resumes if interrupted
python main.py --zone 13 --max-tiles 10 --profile
python main.py --zone 13 --clean                # discard previous progress

# Multi-zone runner (downloads + pipeline + cleanup)
ZONES="013:2026" REGION=fr WORKSPACE="$PWD/workspace" python run.py
ZONES="CH013:2023" REGION=ch WORKSPACE="$PWD/workspace" python run.py
```

See [Running outside France](countries/country-agnostic.md) for the full list of supported regions and examples.

## Step 3 only (recharacterization, CPU)

To recharacterize existing detections without the GPU or the images: put the `arrays_{tag}.geojson` in `OUTPUT_DIR` and run with `STEPS=3`. Stages 1 and 2 are switched off, no image is downloaded, a zone whose `characteristics_{tag}.csv` exists is skipped.

```bash
STEPS=3 ZONES="013:2026" OUTPUT_DIR=/data/arrays TEMP_DIR=/root/dpvm-temp python run.py
```

## Resuming

- Classification state is saved after every tile (`temp/raw_detection_results.json`).
- On a crash, `temp_dir` and the images are kept: rerun the same command.
- `run.py` logs `OK` / `FAIL` per zone in `pipeline_log.txt` and moves on.
- Exit code: `0` when every zone finished, `1` when at least one zone failed
  (final banner `[FAILED]` listing them). `[DONE-PARTIAL]` is not a failure.

## When an external service is degraded

Imagery, surface-model and reference-layer services are third-party and can be
down or slow (seen live: a Brussels WCS answering HTTP 503, a Polish WCS
trickling data). The pipeline's behavior, and what to do as the operator:

- **HTTP downloads** (`scripts/src/net.py`): 3 retries with backoff
  `2 * 2**attempt` s, then the error propagates. A per-host **circuit breaker**
  opens after 3 consecutive network failures (10 for imagery file downloads)
  and fails fast for 300 s, so a down host costs minutes, not hours.
- **Surface-model stages** (pypvroof): each request has its own timeout, but a
  service that trickles data keeps resetting it and the stage can hang
  silently. Since 2026-12-26 the stage is bounded by **`dsm_max_stage_s`**
  (config.yml key, or `dsm.max_stage_s` in the region profile; default
  **4 h / 14400 s**): a heartbeat line is printed every 60 s while the stage
  runs, and on expiry it aborts with `TimeoutError` — the zone fails, images
  and temp are kept. The default is generous on purpose: legitimate stages can
  be long (fr-lidar scales with the department size — 166 s already on a 3x3 km
  test bbox), so regions with fast services can lower it via `dsm.max_stage_s`.
- **What to do**: when a zone fails on a service error, do not debug the
  pipeline — check the service, wait for it to recover, and **rerun the same
  command** (same `ZONES`). The resume contract redoes only what is missing:
  downloaded imagery on disk is reused, partial downloads (`.part`) resume,
  and only the missing tiles are reprocessed. Suspend the zone in the meantime
  if you are running a fleet, so it stops billing.
