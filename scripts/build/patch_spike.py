from pathlib import Path
from shutil import copyfile

root = Path(__file__).resolve().parents[2]
spike = root / "work/src/spike/riscv"
handler = spike / "insns/fmadd_s.h"
makefile = spike / "riscv.mk.in"
text = handler.read_text()
if "approx_fma" not in text:
    needle = "WRITE_FRD(f32_mulAdd("
    assert text.count(needle) == 1
    handler.write_text(text.replace(needle, "extern float32_t approx_fma(float32_t, float32_t, float32_t);\nWRITE_FRD(approx_fma("))
text = makefile.read_text()
if "approx_fma.cc" not in text:
    assert text.count("processor.cc") == 1
    makefile.write_text(text.replace("processor.cc", "approx_fma.cc " + chr(92) + "\n\tprocessor.cc"))
for name in ("rounding.h", "stochastic.h", "approx_fma.cc"):
    copyfile(root / "src/spike" / name, spike / name)
