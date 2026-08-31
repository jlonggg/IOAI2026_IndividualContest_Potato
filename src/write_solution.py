"""Write body.py into the ONE active PublicEmbeddingPlayer cell of solution.ipynb.

Trap 3/6 guards: locate the cell by marker (never by index), assert exactly one
active definition exists before and after, and verify via nbconvert.
"""
import json, subprocess, sys, tempfile, os
from pathlib import Path

NB = Path(sys.argv[2] if len(sys.argv) > 2
         else Path(__file__).resolve().parent.parent / "solution.ipynb")
BODY = Path(sys.argv[1] if len(sys.argv) > 1 else "body.py").read_text()
MARK = "class PublicEmbeddingPlayer"


def active(src):
    return any(l.strip() and not l.strip().startswith("#") for l in src.splitlines())


nb = json.loads(NB.read_text())
hits = [i for i, c in enumerate(nb["cells"])
        if c["cell_type"] == "code" and MARK in "".join(c["source"]) and active("".join(c["source"]))]
assert len(hits) == 1, f"expected exactly 1 active solution cell, found {hits}"

nb["cells"][hits[0]]["source"] = BODY.splitlines(keepends=True)
nb["cells"][hits[0]]["outputs"] = []
nb["cells"][hits[0]]["execution_count"] = None
NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")

with tempfile.TemporaryDirectory() as d:
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "python",
                    str(NB), "--output", "check", "--output-dir", d],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    text = Path(d, "check.py").read_text()

n = sum(1 for l in text.splitlines() if l.startswith("class PublicEmbeddingPlayer"))
assert n == 1, f"nbconvert output has {n} class definitions, expected 1"
bad = [l for l in text.splitlines()
       if l.split("#")[0].strip().startswith(("import ", "from "))
       and not any(m in l for m in ("numpy", "json", "sys", "os", "pathlib",
                                    "huggingface_hub", "subprocess", "shutil", "time"))]
assert not bad, f"disallowed import (Trap 4): {bad}"
print(f"wrote cell {hits[0]}; nbconvert verified 1 class, {NB.stat().st_size} B", file=sys.stderr)
