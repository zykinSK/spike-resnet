"""Fixed protocol. A format is (operand exponent, accumulator exponent, fraction)."""
DEPTHS = (20, 56, 110)
BASE = (0, 8, 23)
GRID = (
    [BASE]
    + [(4, 4, m) for m in range(3, 8)]
    + [(4, 5, m) for m in range(2, 11)]
    + [(4, 8, 7), (4, 8, 23)]
    + [(5, 5, m) for m in [2, 3, 4, 5, 6, 7, 10]]
    + [(5, 8, 7), (5, 8, 23)]
)
STANDARDS = [(4, 5, 10), (4, 8, 7), (4, 8, 23)]


def code(spec):
    return "-".join(map(str, spec))


def name(spec):
    f, e, m = spec
    factors = {0: "FP32", 4: "E4M3FN", 5: "E5M2"}[f]
    acc = {(5, 10): "FP16", (8, 7): "BF16", (8, 23): "FP32"}.get((e, m), f"E{e}M{m}")
    return factors + " / " + acc


def finalists(loss):
    # Count differences on 1000 inputs, threshold inclusive. Prefer the
    # lower worst loss at the same width, then the lexicographic first.
    eligible = [s for s in GRID if s[0] and loss[s] <= 10]
    best = min(eligible, key=lambda s: (1 + s[1] + s[2], loss[s], s))
    f, e, m = best
    # Confirm the winner, its adjacent narrower grid, the best from the
    # other exponent family and standard controls, with no holdout tuning.
    other = [s for s in eligible if s[1] in (4, 5) and s[1] != e]
    alt = min(other, key=lambda s: (1 + s[1] + s[2], loss[s], s)) if other else None
    return list(
        dict.fromkeys([BASE, best] + [s for s in [(f, e, m - 1), alt] if s in GRID] + STANDARDS)
    )


# Frozen after validation. The third split is used only for confirmation.
CONFIRM = [BASE, (4, 4, 7), (4, 8, 23)]
