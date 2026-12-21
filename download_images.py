#!/usr/bin/env python3
"""
Download the orthophoto tiles of one zone and year into ./D{zone}_{year}, from
the source of the region profile (imagery.download, see scripts/src/sources.py).

    python download_images.py 017 2024                       # France: BD ORTHO of a department
    python download_images.py CH013 2023 --region ch           # Switzerland: SWISSIMAGE of a canton (NUTS-3)
    python download_images.py bern 2023 --region ch --bbox 7.38,46.92,7.48,46.98   # any bbox
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scripts', 'src'))

from region import load_region   # noqa: E402
import sources                   # noqa: E402


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download the orthophoto tiles of one zone.")
    parser.add_argument("dept", metavar="zone",
                        help="Zone. France: department code, 3 characters (e.g. 017, 02A); "
                             "Switzerland: canton NUTS-3 code (e.g. CH013)")
    parser.add_argument("year", help="Year (e.g. 2024)")
    parser.add_argument("--region", default="fr", help="region profile, name or path (default fr)")
    parser.add_argument("--bbox", default=None,
                        help="lon_min,lat_min,lon_max,lat_max instead of the zone polygon (STAC source)")
    parser.add_argument("--out", default=None, help="output folder (default D{zone}_{year})")
    parser.add_argument("--downloads-dir", default=None,
                        help="national files downloaded once, e.g. province zips (default <repo>/downloads)")
    args = parser.parse_args()
    region = load_region({"region": args.region, "downloads_dir": args.downloads_dir})
    bbox = tuple(float(v) for v in args.bbox.split(",")) if args.bbox else None
    sources.download(region, args.dept, args.year, args.out or f"D{args.dept}_{args.year}", bbox)
