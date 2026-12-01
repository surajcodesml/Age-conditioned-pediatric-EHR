import os
from pathlib import Path

kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
for node in sorted(kfd_nodes.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999):
    props_file = node / "properties"
    if props_file.exists():
        print(f"=== NODE {node.name} ===")
        for line in props_file.read_text().splitlines():
            for key in ["name", "gfx_target_version", "simd_count", "vendor_id", "device_id", "location_id", "hive_id"]:
                if line.startswith(key + " "):
                    print(f"  {line}")
