# Contributing

## Report a problem

**If something looks wrong, report it.** A crash, a département that fails,
a strange output, a doc that does not match the code, a setting that does
not do what it says: all of it is useful, even when you are not sure it is
a bug. Open an [issue](https://github.com/gabrielkasmi/deeppvmapper/issues)
with, when you can:

- what you ran (command, `DEPTS`, changes to `config.yml`) and the image tag or commit;
- what happened (the end of `pipeline_log.txt` or the traceback) and what you expected;
- your hardware (GPU, VRAM) for a performance or memory problem.

**Wrong detections** (a false positive, a missed installation, a wrong
outline or capacity): give the `installation_id` and the output file, or the
coordinates. You can also correct the map directly on the
[interactive map](https://gabrielkasmi.github.io/deeppvmapper/content/map.html),
no code needed; corrections feed the next releases.

## Roadmap

The next evolutions, roughly by priority. Each one is, or will be, an issue:
comment there before starting, so that the scope is agreed.

| topic | what | issue |
|---|---|---|
| Lower GPU requirements | sequential decoding (no prefetch of the next tile): peak ~14 GB instead of ~23 GB, so 16 GB GPUs can run the GPU decoder, at the cost of some speed | [#25](https://github.com/gabrielkasmi/deeppvmapper/issues/25) |
| New models | new classification and segmentation backbones; possibly one model with a classification head and a segmentation head | [#11](https://github.com/gabrielkasmi/deeppvmapper/issues/11), [#23](https://github.com/gabrielkasmi/deeppvmapper/issues/23) |
| Other imagery and countries | pluggable image loader and building / car park sources, so that the pipeline runs outside IGN data | [#4](https://github.com/gabrielkasmi/deeppvmapper/issues/4), [#5](https://github.com/gabrielkasmi/deeppvmapper/issues/5) |
| Overseas France | DROM départements (local CRS, own BD ORTHO and BD TOPO) | [#8](https://github.com/gabrielkasmi/deeppvmapper/issues/8) |
| Temporal coverage | run past BD ORTHO vintages where a département has a single coverage | [#14](https://github.com/gabrielkasmi/deeppvmapper/issues/14) |
| LiDAR HD coverage | recharacterize the `no_coverage` rows (`STEPS=3`) as IGN publishes the missing LiDAR tiles | |

## Add a country, fix a service

The pipeline runs outside France through country profiles. A national
service that moved or broke, a newer source, or a new country: open an issue
or a pull request. The steps, and what to plug where:
[Adding a country](countries/adding-a-country.md).

## Contribute code

1. Pick an [issue](https://github.com/gabrielkasmi/deeppvmapper/issues)
   (`good first issue` is a good start) or open one to discuss your idea.
2. Fork, branch, and set up as in [Running › From source](running.md#from-source).
3. Run the tests: `python -m pytest tests` (no GPU, no network). For a run
   on real data, `--max-tiles 10` or `tiles_list` keeps it short.
4. Open a pull request that references the issue, with a line in
   `CHANGELOG.md`.
