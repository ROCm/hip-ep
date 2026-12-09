"""Package the Linux AIE build with a Windows or Linux XRT xclbinutil."""
import argparse
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build", type=Path)
parser.add_argument("--xclbinutil", default="xclbinutil")
args = parser.parse_args()
project = args.build.resolve() / "direct.mlir.prj"
partition = project / "main_aie_partition.json"
metadata = json.loads(partition.read_text(encoding="utf-8"))
metadata["aie_partition"]["PDIs"][0]["file_name"] = str(project / "main.pdi")
partition.write_text(json.dumps(metadata), encoding="utf-8")
subprocess.run([
    args.xclbinutil,
    "--add-replace-section", f"MEM_TOPOLOGY:JSON:{project / 'main_mem_topology.json'}",
    "--add-kernel", str(project / "main_kernels.json"),
    "--add-replace-section", f"AIE_PARTITION:JSON:{partition}",
    "--force", "--output", str(args.build.resolve() / "direct.xclbin"),
], check=True)
