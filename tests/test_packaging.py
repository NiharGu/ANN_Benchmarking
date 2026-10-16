import importlib.util
from pathlib import Path
import shutil
import subprocess
import pytest


def test_packager_rejects_quick_results(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("packager", root / "scripts" / "package_submission.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    project = tmp_path / "code"
    project.mkdir()
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    (project / "README.md").write_text("test")
    subprocess.run(["git", "-C", str(project), "add", "."], check=True)
    subprocess.run(["git", "-C", str(project), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "Initial"], check=True)
    from reportlab.pdfgen.canvas import Canvas
    output = tmp_path / "out"
    (output / "results").mkdir(parents=True)
    canvas = Canvas(str(output / "report.pdf"))
    canvas.drawString(10, 10, "Quick validation")
    canvas.save()
    (output / "results" / "results.csv").write_text("mode\nquick\n")
    with pytest.raises(ValueError, match="Only full-mode"):
        module.checked_sources(project, output, tmp_path / "ai_log")
