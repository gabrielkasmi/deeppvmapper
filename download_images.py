#!/usr/bin/env python3
"""
Download and extract the IGN BD ORTHO (RVB, 20 cm, JP2, Lambert 93) of one
department and year, into ./D{dept}_{year}.

The archive name is looked up in the Geoplateforme catalogue of the
department (RVB, 20 cm, JP2, Lambert 93, the requested year; edition 2-0
preferred over 1-0), so it does not depend on a hand-built name; if the
catalogue cannot be read, the usual names are tried
(BDORTHO_{2-0|1-0}_RVB-0M20_JP2-E080_LAMB93_D{dept}_{year}-01-01).

The archive is published either as a single .7z (small departments) or split
into .7z.001, .7z.002, ... The list of files is read from the resource page,
so both layouts are handled; if that page cannot be read, the split parts are
probed one by one (historical behaviour), then the single .7z.
"""
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE     = "https://data.geopf.fr/telechargement"
VERSIONS = ["2-0", "1-0"]


def archive_name(version, dept, year):
    return f"BDORTHO_{version}_RVB-0M20_JP2-E080_LAMB93_D{dept}_{year}-01-01"


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "deeppvmapper"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def catalogue_names(dept):
    """RVB 20 cm JP2 Lambert 93 archive names of a department, None if unreadable."""
    pattern = r"BDORTHO_[0-9]-[0-9]_RVB-0M20_JP2-E080_LAMB93_D" + re.escape(dept) + r"_\d{4}-\d{2}-\d{2}"
    for attempt in range(3):
        try:
            page = _get(f"{BASE}/resource/BDORTHO?zone=D{dept}&limit=500")
            return sorted(set(re.findall(pattern, page)))
        except Exception as e:
            err = e
            time.sleep(2 * (attempt + 1))
    print(f"  Catalogue illisible ({err}), noms usuels essayes")
    return None


def candidate_names(dept, year):
    """Archive names to try for (dept, year), best first."""
    names = catalogue_names(dept)
    if names is None:
        return [archive_name(v, dept, year) for v in VERSIONS]
    match = [n for n in names if f"_D{dept}_{year}-" in n]
    if not match:
        years = sorted({n.rsplit("_", 1)[1][:4] for n in names})
        raise RuntimeError(f"Pas de BD ORTHO RVB 20 cm Lambert 93 pour D{dept}_{year} "
                           f"(annees disponibles : {', '.join(years) or 'aucune'})")
    # newest edition first (2-0 before 1-0)
    return sorted(match, key=lambda n: n.split("_")[1], reverse=True)


def list_archive_files(name):
    """Archive file names (.7z or .7z.NNN, sorted) of a resource, [] if absent, None if unreadable."""
    url = f"{BASE}/resource/BDORTHO/{name}"
    for attempt in range(3):
        try:
            page = _get(url)
            files = set(re.findall(re.escape(name) + r"\.7z(?:\.\d{3})?(?=[\"<\s])", page))
            return sorted(files)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return []
            err = e
        except Exception as e:  # network error: retry
            err = e
        time.sleep(2 * (attempt + 1))
    print(f"  Liste des fichiers illisible ({err}), sondage des parties")
    return None


def wget(url, output_dir):
    # dot:giga = one plain line per 32 MB with %, speed and ETA: readable in
    # a log file (the default bar redraws a single line with \r)
    return subprocess.run(["wget", "--progress=dot:giga", "-P", str(output_dir), "-c", url],
                          check=False).returncode == 0


def download_listed(name, files, output_dir):
    for i, f in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] {f}", flush=True)
        if not wget(f"{BASE}/download/BDORTHO/{name}/{f}", output_dir):
            raise RuntimeError(f"Echec du telechargement de {f}")


def download_probed(name, output_dir):
    """Fallback without the listing: split parts, then the single archive."""
    base_url = f"{BASE}/download/BDORTHO/{name}/{name}.7z"
    n = 0
    for i in range(1, 100):
        if not wget(f"{base_url}.{i:03d}", output_dir):
            break
        n = i
        print(f"  Part {i:03d}")
    if n:
        return True
    return wget(base_url, output_dir)


def extract(archive, output_dir):
    """
    7z x. On some mounted volumes (e.g. RunPod /workspace, files owned by
    nobody) 7z cannot restore file times/permissions after writing each file
    and exits with an error although the data is extracted: such
    "Cannot set file attribute" errors are reported and ignored, any other
    error still fails.
    """
    r = subprocess.run(["7z", "x", str(archive), f"-o{output_dir}", "-y"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if r.returncode == 0:
        return
    errors = [l for l in r.stdout.splitlines() if l.lstrip().startswith("ERROR")]
    if errors and all("Cannot set file attribute" in l for l in errors):
        print(f"  {len(errors)} attributs de fichiers non appliques (volume), donnees extraites",
              flush=True)
        return
    print(r.stdout[-4000:], flush=True)
    raise RuntimeError(f"Extraction en erreur (7z code {r.returncode})")


def download_and_extract_bdortho(dept: str, year: str):
    output_dir = Path(f"D{dept}_{year}")
    output_dir.mkdir(exist_ok=True)

    name = None
    for candidate in candidate_names(dept, year):
        print(f"Archive {candidate}...", flush=True)
        files = list_archive_files(candidate)
        if files:
            download_listed(candidate, files, output_dir)
            name = candidate
            break
        if files is None and download_probed(candidate, output_dir):
            name = candidate
            break
    if name is None:
        raise RuntimeError(f"Aucune version trouvee pour D{dept}_{year}")

    first = output_dir / f"{name}.7z.001"
    if not first.exists():
        first = output_dir / f"{name}.7z"
    print("Extraction...", flush=True)
    extract(first, output_dir)

    for part in output_dir.glob(f"{name}.7z*"):
        part.unlink()
    print(f"Done -> {output_dir}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Telecharge et extrait la BD ORTHO RVB d'un departement.")
    parser.add_argument("dept", help="Numero de departement sur 3 caracteres (ex: 017, 02A)")
    parser.add_argument("year", help="Annee (ex: 2024)")
    args = parser.parse_args()
    download_and_extract_bdortho(dept=args.dept, year=args.year)
