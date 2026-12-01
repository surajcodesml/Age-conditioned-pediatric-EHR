import os
import glob
import json
import datetime
from pathlib import Path

brain_dir = Path("/home/suraj/.gemini/antigravity-ide/brain")
print(f"Scanning {brain_dir}...")

conv_dirs = [d for d in brain_dir.iterdir() if d.is_dir()]
print(f"Total conversation directories found: {len(conv_dirs)}")

results = []
for d in conv_dirs:
    # check mtime
    mtime = datetime.datetime.fromtimestamp(d.stat().st_mtime)
    
    # check for transcript.jsonl
    transcript_file = d / ".system_generated" / "logs" / "transcript.jsonl"
    has_transcript = transcript_file.exists()
    
    # check for md files in directory
    md_files = list(d.glob("*.md"))
    
    # check if any gen9 mention
    gen9_mention = False
    first_user_prompt = ""
    user_prompts = []
    
    if has_transcript:
        try:
            with open(transcript_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                        if obj.get("type") == "USER_INPUT":
                            content = obj.get("content", "")
                            user_prompts.append(content[:200])
                            if not first_user_prompt:
                                first_user_prompt = content
                        if "gen9" in str(line).lower() or "dtr" in str(line).lower():
                            gen9_mention = True
                    except Exception:
                        pass
        except Exception as e:
            print(f"Error reading {transcript_file}: {e}")
            
    # also check md files for gen9
    for md in md_files:
        try:
            text = md.read_text(encoding="utf-8", errors="ignore")
            if "gen9" in text.lower() or "dtr" in text.lower():
                gen9_mention = True
        except Exception:
            pass

    results.append({
        "id": d.name,
        "mtime": str(mtime),
        "md_count": len(md_files),
        "md_files": [f.name for f in md_files],
        "has_transcript": has_transcript,
        "gen9_mention": gen9_mention,
        "user_prompts_count": len(user_prompts),
        "first_prompt": first_user_prompt[:300] if first_user_prompt else ""
    })

# Sort by mtime
results.sort(key=lambda x: x["mtime"], reverse=True)

print("--- Matches ---")
for r in results:
    if r["gen9_mention"] or "2026-11-09" in r["mtime"]:
        print(f"ID: {r['id']} | MTIME: {r['mtime']} | GEN9: {r['gen9_mention']} | MDs: {r['md_files']}")
        print(f"   First Prompt: {r['first_prompt']}")
        print()

with open("/home/suraj/Git/Age-conditioned-pediatric-EHR/scratch/brain_scan_summary.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved summary to scratch/brain_scan_summary.json")
