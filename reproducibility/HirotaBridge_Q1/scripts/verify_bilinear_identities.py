"""Symbolically verify the normalized Hirota bilinear identities."""

from __future__ import annotations

import json
from pathlib import Path

import sympy as sp


def main() -> None:
    t, z = sp.symbols("t z", real=True)
    q = sp.Function("q")(t, z)
    s = sp.Function("s")(t, z)
    f = sp.exp(s)
    g = q * f

    dz = sp.diff(g, z) * f - g * sp.diff(f, z)
    dt2 = sp.diff(g, t, 2) * f - 2 * sp.diff(g, t) * sp.diff(f, t) + g * sp.diff(f, t, 2)
    dt3 = (
        sp.diff(g, t, 3) * f
        - 3 * sp.diff(g, t, 2) * sp.diff(f, t)
        + 3 * sp.diff(g, t) * sp.diff(f, t, 2)
        - g * sp.diff(f, t, 3)
    )
    ff2 = 2 * (f * sp.diff(f, t, 2) - sp.diff(f, t) ** 2)

    checks = {
        "Dz": sp.simplify(dz / f**2 - sp.diff(q, z)),
        "Dt2": sp.simplify(dt2 / f**2 - (sp.diff(q, t, 2) + 2 * sp.diff(s, t, 2) * q)),
        "Dt3": sp.simplify(dt3 / f**2 - (sp.diff(q, t, 3) + 6 * sp.diff(s, t, 2) * sp.diff(q, t))),
        "Dff2": sp.simplify(ff2 / (2 * f**2) - sp.diff(s, t, 2)),
    }
    passed = all(value == 0 for value in checks.values())
    output = {
        "passed": passed,
        "checks": {key: str(value) for key, value in checks.items()},
        "sympy_version": sp.__version__,
    }
    output_path = Path(__file__).resolve().parents[1] / "results" / "audits" / "bilinear_symbolic.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
