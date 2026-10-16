import importlib.util
from pathlib import Path
import stat
import zipfile
import pytest


def load_verifier():
    path = Path(__file__).resolve().parents[1] / "scripts" / "verify_archive.py"
    spec = importlib.util.spec_from_file_location("archive_verifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("bad_path", ["code/../../escape", "code/.venv/library.py", "results/data.hdf5", "code/a\\b"])
def test_archive_rejects_unsafe_or_forbidden_entries(tmp_path, bad_path):
    archive = tmp_path / "test.zip"
    with zipfile.ZipFile(archive, "w") as output:
        for path in ("report.pdf", "code/README.md", "results/results.csv", "ai_log/ai_statement.md", bad_path):
            output.writestr(path, "dummy")
    with pytest.raises(ValueError):
        load_verifier().verify(archive, tmp_path)
    assert not (tmp_path / "escape").exists()


def test_archive_rejects_symlink(tmp_path):
    archive = tmp_path / "test.zip"
    with zipfile.ZipFile(archive, "w") as output:
        for path in ("report.pdf", "code/README.md", "results/results.csv", "ai_log/ai_statement.md"):
            output.writestr(path, "dummy")
        link = zipfile.ZipInfo("code/link")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        output.writestr(link, "/outside")
    with pytest.raises(ValueError, match="symlinks"):
        load_verifier().verify(archive, tmp_path)
