"""Legacy xfp8 guest validation and checks of compiler-emitted opcode fields."""
import runpy, re, subprocess
from network import W, OUT, OP, TOOLS, build_guest, command, elf, dump_csv


def main():
    old = runpy.run_path("scripts/e5m2/run-native-fp8.py")
    for fmt, (define, dtype, _) in old["FORMATS"].items():
        guest = W / f"original-{fmt}.elf"
        build_guest(guest, ["tests/fp8-native-guest.c"], ["-DNATIVE_FP8", f"-DFP8_FORMAT={define}"])
        old["verify"](command("legacy"), guest, fmt, dtype)
    rows = []
    for mode, op in OP.items():
        listing = subprocess.check_output(
            [TOOLS / "riscv64-unknown-elf-objdump", "-d", elf(mode)], text=True
        )
        words = [int(w, 16) for w in re.findall(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s", listing, re.M)]
        custom = [w >> 25 for w in words if w & 0x707F == 0xB]
        fmadd = sum((w & 0x600007F) == 0x43 for w in words)
        if op:
            assert set(custom) == {0, op} and fmadd == 0, (mode, set(custom), fmadd)
        else:
            assert not custom and fmadd > 0
        rows.append(
            dict(
                mode=mode,
                scalar_fmadd_sites=fmadd,
                pack_sites=custom.count(0),
                custom_mac_sites=custom.count(op),
                funct7=op if op else "",
            )
        )
    dump_csv(OUT / "sites.csv", rows)
    print("Static instruction sites:", rows)


if __name__ == "__main__":
    main()
