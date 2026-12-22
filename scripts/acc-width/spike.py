"""One real RISC-V inference per depth and accumulator on the selection set."""
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from plan import DEPTHS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
from spike_extension import build_extension, build_guest, spike_command

work = Path("work/acc-width")
out = Path("results/acc-width")
work.mkdir(parents=True, exist_ok=True)
extra = "--e4m7" in sys.argv
folder_out = work / "e4m7" if extra else work
folder_out.mkdir(exist_ok=True)
library = folder_out / "study.so"
build_extension(library, "src/spike/acc-width.cc")
values = {}
for d in DEPTHS:
    folder = Path("work/k1000") if d == 20 else Path(f"work/depth/{d}")
    elf = folder_out / f"r{d}.elf"
    build_guest(
        elf,
        ["src/guest/network.c", folder / "blobs.S"],
        [
            "-I" + str(folder),
            "-DNATIVE_FP8",
            "-DFP8_FORMAT=FP8_E4",
            f"-DBLOCKS_PER_STAGE={(d-2)//6}",
        ],
    )
    command = spike_command(library, "xfp8", "rv64gc", elf, folder_out / "test.dtb")
    for mode in ("4-7",) if extra else ("5-5", "5-10", "8-7"):
        key = f"4-{mode}-{d}"
        data = subprocess.check_output(
            [*command, elf, "1"], env=dict(os.environ, STUDY_ACC=mode), timeout=600
        )
        v = np.frombuffer(data, "<f4")
        assert len(v) == 10 and np.isfinite(v).all()
        ref = np.load(work / f"{key}.npy")[0]
        assert data == ref.tobytes(), (key, v, ref)
        values[key] = v
        print(key, "10/10", flush=True)
np.savez_compressed(out / ("spike-e4m7.npz" if extra else "spike.npz"), **values)
