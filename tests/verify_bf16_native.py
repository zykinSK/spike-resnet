"""Verify BF16 FMA in Spike against exact integer arithmetic before rounding."""

from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/build"))
from spike_extension import build_guest, spike_command


def exact_grid():
    seed = 0x12345678

    def draw():
        nonlocal seed
        seed = (1664525 * seed + 1013904223) & 0xffffffff
        bits = seed >> 16
        return bits & 0x8000 if bits & 0x7f80 == 0x7f80 else bits

    def units(bits):
        exponent = (bits >> 7) & 0xff
        fraction = bits & 0x7f
        mag = ((128 + fraction) << (exponent - 1)) if exponent else fraction
        return -mag if bits & 0x8000 else mag

    for _ in range(128):
        b = draw()
        for _ in range(32):
            a, c = draw(), draw()
            # Each finite BF16 is an integer times 2^-133.
            value = units(a) * units(b) + (units(c) << 133)
            sign = 0x8000 if value < 0 or value == 0 and ((a ^ b) & c & 0x8000) else 0
            mag = abs(value)
            shift = max(133, mag.bit_length() - 8)
            significand, rem = divmod(mag, 1 << shift)
            half = 1 << (shift - 1)
            significand += rem > half or rem == half and significand & 1
            if significand == 256:
                significand >>= 1
                shift += 1
            if significand < 128:
                code = significand
            elif shift - 132 >= 255:
                code = 0x7f80
            else:
                code = ((shift - 132) << 7) | (significand - 128)
            yield (sign | code) << 16


def main():
    with TemporaryDirectory() as directory:
        temp = Path(directory)
        elf = temp / "bf16-grid.elf"
        build_guest(elf, ["tests/bf16-fma-grid.c", "src/guest/bf16-network.S"], ["-DBF16_ACC"])
        cmd = spike_command(None, None, "rv64gcv_zvfbfwma_zvl256b_zvfbfa", elf, temp / "bf16.dtb")
        raw = subprocess.check_output([*cmd, elf], timeout=30)
    expected = list(exact_grid())
    actual = struct.unpack(f"<{len(expected)}I", raw)
    for i, (found, want) in enumerate(zip(actual, expected)):
        if found != want:
            raise SystemExit(f"Операция BF16 {i}: Spike {found:08x}, эталон {want:08x}")
    print(f"{len(expected)} операций BF16 FMA побитово совпали с точным целочисленным эталоном.")


if __name__ == "__main__":
    main()
