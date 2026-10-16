import json
from pathlib import Path
import shutil
import subprocess
import sys


def test_export_includes_generated_code_and_excludes_internal_content(tmp_path):
    source = Path(__file__).resolve().parents[1] / "scripts" / "export_ai_log.py"
    target = tmp_path / "code" / "scripts" / "export_ai_log.py"
    target.parent.mkdir(parents=True)
    shutil.copy2(source, target)
    records = [
        {"type": "session_meta", "payload": {"cwd": str(tmp_path)}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
          "content": [{"type": "input_text", "text": "Information retreival assignment"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant",
          "content": [{"type": "output_text", "text": "Visible response"}]}},
        {"type": "response_item", "payload": {"type": "reasoning", "summary": "INTERNAL_REASONING"}},
        {"type": "response_item", "payload": {"type": "message", "role": "developer",
          "content": [{"type": "input_text", "text": "INTERNAL_INSTRUCTIONS"}]}},
        {"type": "response_item", "payload": {"type": "custom_tool_call", "name": "functions.exec",
          "input": "generated_code()", "call_id": "code"}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "functions.request_user_input",
          "arguments": "question", "call_id": "question"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "question", "output": "answer"}}
    ]
    session = tmp_path / "session.jsonl"
    session.write_text("".join(json.dumps(record) + "\n" for record in records))
    subprocess.run([sys.executable, str(target), "--session", str(session)], check=True, capture_output=True)
    directory = tmp_path / "ai_log"
    exported = "".join(p.read_text() for p in directory.glob("*.json"))
    assert "Visible response" in exported and "generated_code()" in exported and "answer" in exported
    assert "INTERNAL_REASONING" not in exported and "INTERNAL_INSTRUCTIONS" not in exported
    assert json.loads((directory / "transcript_manifest.json").read_text())["complete"] is False
