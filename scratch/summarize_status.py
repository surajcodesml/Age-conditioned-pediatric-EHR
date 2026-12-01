import json

with open("/home/suraj/Git/Age-conditioned-pediatric-EHR/scratch/campaign_status.json") as f:
    data = json.load(f)

for p, info in data.items():
    print(f"=== {p.upper()} (Arms: {info.get('num_arms')}) ===")
    arms = info.get("arms", {})
    for arm, arm_data in sorted(arms.items()):
        print(f"  {arm:30s}: {arm_data['completed_runs']} runs")
    if info.get("files"):
        print(f"  Files: {info['files']}")
    print()
