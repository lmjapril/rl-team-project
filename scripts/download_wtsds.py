"""Download and verify the original WTSDS benchmark using the standard library."""

import argparse
import io
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "wtsds"
OFFICIAL = "https://www.cicirello.org/datasets/wtsds/wtsds-instances.zip"
MIRROR = "https://codeload.github.com/cicirello/scheduling-benchmarks/zip/refs/heads/master"
MIRROR_FOLDER = ("scheduling-benchmarks-master", "wtsds")
EXPECTED = {f"wt_sds_{number}.instance" for number in range(1, 121)}
SECTIONS = ("Process Times:", "Weights:", "Duedates:", "Setup Times:")


def verify(folder):
    files = {path.name for path in folder.glob("*.instance") if path.is_file()}
    if files != EXPECTED:
        raise ValueError(
            f"Expected 120 instances, found {len(files)} "
            f"({len(EXPECTED - files)} missing, {len(files - EXPECTED)} unexpected)."
        )
    sample_name = "wt_sds_1.instance"
    for name in sorted(files):
        contents = (folder / name).read_text(encoding="utf-8-sig")
        sizes = re.findall(r"^Problem Size:[ \t]*(\d+)[ \t]*$", contents, re.MULTILINE)
        if sizes != ["60"]:
            raise ValueError(f"{name}: expected Problem Size 60, found {sizes}")
        if name == sample_name:
            sample = contents

    lines = [line.strip() for line in sample.splitlines()]
    positions = [lines.index(section) for section in SECTIONS]
    if positions != sorted(positions):
        raise ValueError(f"{sample_name}: sections out of order")
    initial_rows = [
        line.split()
        for line in lines[positions[-1] + 1:]
        if re.fullmatch(r"-1\s+\d+\s+\d+", line)
    ]
    if sorted(int(row[1]) for row in initial_rows) != list(range(60)):
        raise ValueError(f"{sample_name}: expected one initial setup row per job")
    return " ".join(initial_rows[0])


def extract(archive, destination, mirror):
    seen = set()
    for member in archive.infolist():
        name = member.orig_filename
        parts = tuple(name.rstrip("/").split("/"))
        if (
            "\\" in name
            or "\x00" in name
            or any(part in {"", ".", ".."} or ":" in part for part in parts)
            or stat.S_ISLNK(member.external_attr >> 16)
        ):
            raise ValueError(f"Unsafe ZIP entry: {name!r}")
        if member.is_dir() or (mirror and parts[:-1] != MIRROR_FOLDER):
            continue
        filename = parts[-1]
        if filename not in EXPECTED and not re.fullmatch(
            r"(?:readme|licen[sc]e)(?:\.[a-z0-9]+)?", filename, re.IGNORECASE
        ):
            continue
        if filename.casefold() in seen:
            raise ValueError(f"Duplicate ZIP filename: {filename!r}")
        seen.add(filename.casefold())
        with archive.open(member) as source, (destination / filename).open("xb") as target:
            shutil.copyfileobj(source, target)


def download():
    if DATA.resolve() != DATA:
        raise ValueError(f"Data directory must resolve within the repository: {DATA}")
    DATA.mkdir(parents=True, exist_ok=True)
    for url, mirror in ((OFFICIAL, False), (MIRROR, True)):
        with tempfile.TemporaryDirectory(prefix=".wtsds-", dir=DATA) as temp:
            staging = Path(temp)
            try:
                with urlopen(url, timeout=30) as response:
                    payload = response.read()
                with ZipFile(io.BytesIO(payload)) as archive:
                    extract(archive, staging, mirror)
                verify(staging)
            except (OSError, ValueError, BadZipFile, RuntimeError) as error:
                print(f"Download or archive validation failed for {url}: {error}", file=sys.stderr)
                continue

            for path in staging.iterdir():
                # Give published files the destination directory's permissions.
                with tempfile.NamedTemporaryFile(dir=DATA, delete=False) as target:
                    pending = Path(target.name)
                    try:
                        with path.open("rb") as source:
                            shutil.copyfileobj(source, target)
                        target.close()
                        pending.replace(DATA / path.name)
                    finally:
                        target.close()
                        pending.unlink(missing_ok=True)
            print(f"Download source: {url}")
            return
    raise ValueError("WTSDS could not be obtained from either source.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="verify existing files offline")
    args = parser.parse_args()
    try:
        if not args.verify_only:
            download()
        initial_row = verify(DATA)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Verified 120 instances, each with Problem Size 60, in {DATA}")
    print(f"wt_sds_1.instance: {', '.join(SECTIONS)} initial setup example: {initial_row}")


if __name__ == "__main__":
    main()
