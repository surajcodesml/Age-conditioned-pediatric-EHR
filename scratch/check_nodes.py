import os
from pathlib import Path

kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
if kfd_nodes.exists():
    for node in sorted(kfd_nodes.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999):
        props_file = node / "properties"
        if props_file.exists():
            props = {}
            for line in props_file.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    props[parts[0]] = parts[1]
            print(f"Node {node.name}: name={props.get('name')}, gfx_target_version={props.get('gfx_target_version')}, simd_count={props.get('simd_count')}")
else:
    print("KFD nodes path does not exist")
