"""Safely copy the supplied ZIPs into models/ and data/, without overwrites."""

import shutil
import stat
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ARTIFACTS_DIR, DATA_DIR, MODEL_DIRS  # noqa: E402


def safe_extract(archive: Path, destination: Path) -> None:
    """Validate every member before writing; publish a new directory atomically.

    Existing destinations are only verified, never overwritten. A failed extraction
    stays in a temporary directory which is automatically cleaned up.
    """
    if not archive.is_file():
        raise FileNotFoundError(f"Missing archive: {archive}")
    if destination.is_symlink():
        raise ValueError(f"Destination must not be a symlink: {destination}")
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        seen = set()
        for member in members:
            name = member.filename
            path = PurePosixPath(name)
            mode = member.external_attr >> 16
            if (path.is_absolute() or not path.parts or ".." in path.parts
                    or "\\" in name or ":" in name or stat.S_ISLNK(mode)
                    or any(p.endswith((".", " ")) for p in path.parts)):
                raise ValueError(f"Unsafe ZIP member: {name}")
            key = str(path).casefold()
            if key in seen:
                raise ValueError(f"Duplicate ZIP member: {name}")
            seen.add(key)
            target = (destination / path).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"ZIP member escapes destination: {name}")
        if sum(m.file_size for m in members) > 2_000_000_000:
            raise ValueError("Unexpected archive size (over 2 GB uncompressed).")

        if destination.exists():
            for member in members:
                target = destination / member.filename
                if member.is_dir():
                    continue
                if not target.is_file() or target.stat().st_size != member.file_size:
                    raise ValueError(f"Incomplete or changed extraction: {target}")
                crc = 0
                with target.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        crc = zlib.crc32(chunk, crc)
                if crc != member.CRC:
                    raise ValueError(f"Changed extracted file: {target}; refusing to overwrite.")
            return

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temp:
            staging = Path(temp) / "contents"
            staging.mkdir()
            for member in members:
                target = staging / member.filename
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(member) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
            staging.rename(destination)


def prepare_artifacts() -> None:
    for system, destination in MODEL_DIRS.items():
        safe_extract(ARTIFACTS_DIR / f"{system.lower()}.zip", destination)
        print(f"Verified {system}: {destination}")
    safe_extract(ARTIFACTS_DIR / "m3.zip", DATA_DIR)
    print(f"Verified M3: {DATA_DIR}")


if __name__ == "__main__":
    try:
        prepare_artifacts()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Artifact preparation failed: {error}") from error
