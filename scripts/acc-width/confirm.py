"""Final comparison on the remaining 5500 test images, with no format search."""
from run import cl, run_set, out, work
from holdout import prepare
from plan import CONFIRM
import json
import hashlib

if __name__ == "__main__":
    prepare(final=True)
    q = cl.CommandQueue(cl.create_some_context(interactive=False))
    run_set(q, "confirmation", CONFIRM)
    path = out / "manifest.json"
    info = json.loads(path.read_text())
    info["confirmation"] = CONFIRM
    for p in (work / "confirmation.bin", out / "confirmation.csv", out / "confirmation.npz"):
        info["sha256"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    path.write_text(json.dumps(info, indent=2) + "\n")
