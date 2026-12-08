"""Build guests and shared extensions against the project's vector Spike checkout."""

import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "work/tools/usr/bin"
SOURCE = ROOT / "work/src/vector"
SPIKE = ROOT / "work/trends/vector/spike"


def build_extension(library, source):
    includes = [SPIKE.parent, *(SOURCE / part for part in (
        "riscv", "fesvr", "softfloat",
        "berkeley-softfloat-3/source/include", "berkeley-softfloat-3/source/RISCV",
    ))]
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++20", "-O3", "-Wall", "-Wextra", "-shared", "-fPIC",
         *(flag for path in includes for flag in ("-iquote", path)), source, "-o", library],
        cwd=ROOT, check=True,
    )


def build_guest(elf, sources, defines=()):
    subprocess.run(
        [TOOLS / "riscv64-unknown-elf-gcc",
         "-B" + str(TOOLS.parent / "lib/riscv64-unknown-elf/bin") + "/",
         "-march=rv64gc", "-mabi=lp64d", "-mcmodel=medany", "-msmall-data-limit=0",
         "-mno-relax", "-O3", "-ffp-contract=fast", "-ffreestanding", "-nostdlib",
         "-Isrc/guest", "-T", "src/guest/link.ld", *defines, "-Iwork/build",
         "src/guest/start.S", *sources, "-o", elf],
        cwd=ROOT, check=True,
    )


def spike_command(library, extension, isa, test, dtb):
    options = [SPIKE, "--isa=" + isa, "-m32"]
    if library is not None:
        options += ["--extlib=" + str(library), "--extension=" + extension]
    env = dict(os.environ, PATH=f"{TOOLS}:{os.environ['PATH']}")
    dts = subprocess.check_output([*options, "--dump-dts", test], env=env)
    subprocess.run([TOOLS / "dtc", "-q", "-I", "dts", "-O", "dtb", "-o", dtb],
                   input=dts, check=True)
    return [*options, "--dtb=" + str(dtb)]
