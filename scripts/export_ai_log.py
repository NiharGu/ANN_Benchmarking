"""Export visible user/assistant messages from this assignment's Codex session.

Exclude reasoning, developer/system messages, approval-review sessions and
unrelated projects. Run again after the final assistant reply before packaging.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--complete", action="store_true", help="Confirm this export covers all AI work, after the session finishes")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    lines = [json.loads(line) for line in args.session.read_text().splitlines() if line.strip()]
    meta = next(x["payload"] for x in lines if x.get("type") == "session_meta")
    if Path(meta["cwd"]).resolve() != root.parent.resolve():
        raise ValueError("Session belongs to a different workspace")
    messages = []
    tool_calls = []
    question_ids = set()
    for item in lines:
        if item.get("type") != "response_item":
            continue
        payload = item["payload"]
        if payload.get("type") in ("custom_tool_call", "function_call"):
            tool_calls.append({"timestamp": item.get("timestamp"),
                               **{key: payload[key] for key in ("type", "name", "input", "arguments", "call_id") if key in payload}})
            if "request_user_input" in payload.get("name", ""):
                question_ids.add(payload.get("call_id"))
        if payload.get("type") in ("custom_tool_call_output", "function_call_output") and payload.get("call_id") in question_ids:
            tool_calls.append({"timestamp": item.get("timestamp"), "type": "user_question_reply",
                               "call_id": payload["call_id"], "output": payload.get("output")})
        if payload.get("type") == "message" and payload.get("role") in ("user", "assistant"):
            text = "\n".join(block.get("text", "") for block in payload.get("content", [])
                             if block.get("type") in ("input_text", "output_text", "text"))
            if text:
                messages.append({"timestamp": item.get("timestamp"), "role": payload["role"], "text": text})
    if any("request action you are assessing" in m["text"] for m in messages):
        raise ValueError("Approval-review sessions are not user conversation exports")
    if not any("Information retreival" in m["text"] for m in messages):
        raise ValueError("Session does not include the assignment planning prompt")
    directory = root.parent / "ai_log"
    directory.mkdir(exist_ok=True)
    (directory / "conversation.json").write_text(json.dumps(messages, indent=2, ensure_ascii=False) + "\n")
    (directory / "tool_calls.json").write_text(json.dumps(tool_calls, indent=2, ensure_ascii=False) + "\n")
    (directory / "transcript_manifest.json").write_text(json.dumps({"complete": args.complete,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "files": ["conversation.json", "tool_calls.json"],
        "note": "Visible user prompts, assistant responses, generated tool inputs/code and question replies; internal reasoning and system instructions excluded."}, indent=2) + "\n")
    print(f"Exported {len(messages)} messages; complete={args.complete}")


if __name__ == "__main__":
    main()
