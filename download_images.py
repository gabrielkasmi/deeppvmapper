#!/usr/bin/env python3
"""
Download the orthophoto tiles of one zone and year into ./D{zone}_{year}, from
the source of the region profile (imagery.download, see scripts/src/sources/).

    python download_images.py 017 2024                       # France: BD ORTHO of a department
    python download_images.py CH013 2023 --region ch           # Switzerland: SWISSIMAGE of a canton (NUTS-3)
    python download_images.py bern 2023 --region ch --bbox 7.38,46.92,7.48,46.98   # any bbox
    python download_images.py CH061 latest --region ch --bbox 8.28,47.03,8.34,47.07   # latest year available (STAC)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scripts', 'src'))

from region import load_region   # noqa: E402
import sources                   # noqa: E402
import partial                   # noqa: E402  (the .partial mark contract)
from sources.fetch import PartialDownloadError  # noqa: E402


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download the orthophoto tiles of one zone.")
    parser.add_argument("dept", metavar="zone",
                        help="Zone. France: department code, 3 characters (e.g. 017, 02A); "
                             "Switzerland: canton NUTS-3 code (e.g. CH013)")
    parser.add_argument("year", nargs="?", default="latest",
                        help="Year (e.g. 2024), or 'latest' (default): the latest imagery year "
                             "available is resolved (STAC catalogues for now)")
    parser.add_argument("--region", default="fr", help="region profile, name or path (default fr)")
    parser.add_argument("--bbox", default=None,
                        help="lon_min,lat_min,lon_max,lat_max instead of the zone polygon")
    parser.add_argument("--out", default=None, help="output folder (default D{zone}_{year})")
    parser.add_argument("--downloads-dir", default=None,
                        help="national files downloaded once, e.g. province zips (default <repo>/downloads)")
    args = parser.parse_args()
    region = load_region({"region": args.region, "downloads_dir": args.downloads_dir})
    bbox = tuple(float(v) for v in args.bbox.split(",")) if args.bbox else None
    year = args.year
    if not year or year.lower() == "latest":
        year = str(sources.latest_imagery_year(region, args.dept, bbox))
        print(f"{args.dept}: latest imagery year available = {year}")
    out = args.out or f"D{args.dept}_{year}"
    try:
        sources.download(region, args.dept, year, out, bbox)
    except PartialDownloadError as e:
        # Keep the partial download, mark it, and exit with a distinct code so
        # run.py runs the zone on the available tiles instead of deleting all.
        partial.mark(out, ["{}\t{}\t{}".format(name, url, err) for name, url, err in e.errors])
        print(f"WARNING: partial imagery for {args.dept}: {len(e.errors)} tiles failed to download; "
              f"the partial download is kept (see {partial.path(out)}) and the zone can run on the available tiles.")
        sys.exit(3)
    partial.unmark(out)      # complete download: a previous partial mark is stale
