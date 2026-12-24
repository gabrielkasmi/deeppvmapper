# Contributing to DeepPVMapper

## Report a problem

**If something looks wrong, report it**, even if you are not sure it is a
bug: a crash, a département that fails, a strange output, a doc that does
not match the code. Open an [issue](https://github.com/gabrielkasmi/deeppvmapper/issues)
with, when you can:

- what you ran (command, `ZONES`, changes to `config.yml`) and the image tag or commit;
- what happened (the end of `pipeline_log.txt` or the traceback) and what you expected;
- your hardware (GPU, VRAM) for a performance or memory problem.

**Wrong detections** (false positive, missed installation, wrong outline or
capacity): give the `installation_id` and the output file, or the
coordinates, or correct it on the
[interactive map](https://gabrielkasmi.github.io/deeppvmapper/content/map.html)
(no code needed; corrections feed the next releases).

## Roadmap

| topic | issue |
|---|---|
| Sequential GPU decoding: lower the VRAM requirement from 24 to 16 GB | [#25](https://github.com/gabrielkasmi/deeppvmapper/issues/25) |
| New classification / segmentation backbones | [#11](https://github.com/gabrielkasmi/deeppvmapper/issues/11), [#23](https://github.com/gabrielkasmi/deeppvmapper/issues/23) |
| Pluggable image source and reference layers (other imagery, other countries) | [#4](https://github.com/gabrielkasmi/deeppvmapper/issues/4), [#5](https://github.com/gabrielkasmi/deeppvmapper/issues/5) |
| Overseas France (DROM) | [#8](https://github.com/gabrielkasmi/deeppvmapper/issues/8) |
| Temporal coverage: past BD ORTHO vintages | [#14](https://github.com/gabrielkasmi/deeppvmapper/issues/14) |

Comment on the issue before starting, so that the scope is agreed.

## Contribute code

1. Pick an issue (`good first issue` is a good start) or open one to discuss your idea.
2. Fork, branch, and set up as in the README (Docker image, or from source).
3. Run the tests: `pip install -r requirements-dev.txt` then
   `python -m pytest tests` (no GPU, no network). For a run on
   real data, `--max-tiles 10` or `tiles_list` in `config.yml` keeps it short.
4. Open a pull request that references the issue, with a line in `CHANGELOG.md`.

## Questions

Data requests, feedback, collaboration: [contact Gabriel](mailto:gabriel.kasmi.services@gmail.com).
