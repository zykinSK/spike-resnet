"""Show the four disassembled opcodes and run one real ResNet-20 image in Spike."""
import subprocess
import numpy as np
from network import W, ARCH, command, elf, build
from check_isa import main as probe

if __name__ == "__main__":
    # Always build the current sources, without overwriting archived benchmark files.
    build()
    probe(W)
    print("\n".join((W / "trace.txt").read_text().splitlines()[:4]), flush=True)
    data = subprocess.check_output([*command("e4m7"), elf("e4m7"), "1", "0"], timeout=180)
    with np.load(ARCH) as ref:
        assert data[:40] == ref["4-4-7-20"][0].tobytes() and len(data) == 48
        v = np.frombuffer(data[:40], "<f4")
        print("ResNet-20, CIFAR-10 №", ref["indices"][0])
        print("E4M3FN × E4M3FN → E4M7:", v)
        print("Класс", v.argmax(), "· метка", ref["labels"][0], "· 10/10 побитовых совпадений")
        print("Гостевых инструкций:", int.from_bytes(data[40:], "little"))
