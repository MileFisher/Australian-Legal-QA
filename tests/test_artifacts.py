import stat
import zipfile

import pytest

from scripts.prepare_artifacts import safe_extract


@pytest.mark.parametrize("filename", ["../escape.txt", "/absolute.txt", "C:/outside.txt", "folder\\..\\..\\escape.txt"])
def test_rejects_unsafe_paths_before_writing(tmp_path, filename):
    archive = tmp_path / "input.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("safe.txt", "safe")
        bundle.writestr(filename, "unsafe")
    destination = tmp_path / "output"
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract(archive, destination)
    assert not destination.exists()


def test_rejects_symlinks(tmp_path):
    archive = tmp_path / "input.zip"
    member = zipfile.ZipInfo("link")
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(member, "../outside")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract(archive, tmp_path / "output")


def test_existing_files_are_verified_never_overwritten(tmp_path):
    archive = tmp_path / "input.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("nested/file.txt", "original")
    destination = tmp_path / "output"
    before = archive.read_bytes()
    safe_extract(archive, destination)
    safe_extract(archive, destination)
    target = destination / "nested/file.txt"
    target.write_text("modified")
    with pytest.raises(ValueError, match="Changed extracted file"):
        safe_extract(archive, destination)
    assert target.read_text() == "modified"
    assert archive.read_bytes() == before
