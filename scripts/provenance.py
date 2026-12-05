"""Refresh the AI-generated file inventory without claiming complete transcripts."""
from pathlib import Path
import json
import subprocess

root = Path(__file__).resolve().parents[1]
files = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True).splitlines()
statement = root.parent / "ai_log" / "ai_statement.md"
manifest_path = statement.parent / "transcript_manifest.json"
complete = manifest_path.exists() and json.loads(manifest_path.read_text()).get("complete") is True
snapshot = ("The transcript manifest marks the recorded snapshot complete through its export time."
            if complete else "The transcript export is in progress; packaging requires a complete manifest.")
header = """# AI use statement

AI tools were used to plan and implement this project. The following files were
AI-generated and require student review. Runtime results are machine-generated
measurements produced by AI-generated code, not invented benchmark values.

Visible prompts, assistant responses and generated tool inputs/code accompany
this statement in conversation.json and tool_calls.json. Internal reasoning and
system instructions are excluded. See transcript_manifest.json for the snapshot.

""" + snapshot + """

| Source or project file | Classification |
| --- | --- |
"""
statement.parent.mkdir(parents=True, exist_ok=True)
statement.write_text(header + "".join(f"| `code/{p}` | AI-generated |\n" for p in files))
