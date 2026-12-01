import json
from pathlib import Path

brain_dir = Path("/home/suraj/.gemini/antigravity-ide/brain")

def inspect_conv(conv_id, out_name):
    transcript_path = brain_dir / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
    out_path = Path(f"/home/suraj/Git/Age-conditioned-pediatric-EHR/scratch/{out_name}.txt")
    
    with open(transcript_path, "r", encoding="utf-8", errors="ignore") as f, open(out_path, "w", encoding="utf-8") as out:
        for idx, line in enumerate(f):
            try:
                obj = json.loads(line)
                step_type = obj.get("type")
                content = obj.get("content", "")
                tool_calls = obj.get("tool_calls", [])
                
                if step_type == "USER_INPUT":
                    out.write(f"\n{'='*80}\n[STEP {idx}] USER_INPUT:\n{content}\n{'='*80}\n")
                elif step_type == "PLANNER_RESPONSE":
                    # If there's text content, log snippet or summary
                    if content:
                        out.write(f"\n[STEP {idx}] PLANNER_RESPONSE:\n{content}\n")
                    if tool_calls:
                        out.write(f"[STEP {idx}] Tool calls: {[tc.get('name') for tc in tool_calls]}\n")
            except Exception as e:
                out.write(f"Error parsing line {idx}: {e}\n")
    print(f"Wrote {out_path}")

inspect_conv("65cb2407-28fb-43bb-a02b-3b20d435ba87", "conv1_gen9_brief")
inspect_conv("daea182d-44fd-4d93-9836-d64d581a9b89", "conv2_gen9_continue")
