"""Refresh the AI-generated file inventory without claiming complete transcripts."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
files = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True).splitlines()
statement = root.parent / "ai_log" / "ai_statement.md"
header = """# AI use statement

AI tools were used to plan and implement this project. The following files were
AI-generated and require student review. Runtime results are machine-generated
measurements produced by AI-generated code, not invented benchmark values.

Complete raw conversation exports must accompany this statement. Until those
exports are supplied, AI logging is incomplete and packaging is blocked.

| Source or project file | Classification |
| --- | --- |
"""
statement.parent.mkdir(parents=True, exist_ok=True)
statement.write_text(header + "".join(f"| `code/{p}` | AI-generated |\n" for p in files))
