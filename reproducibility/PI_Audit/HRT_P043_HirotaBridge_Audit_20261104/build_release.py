#!/usr/bin/env python3
"""Build a source-safe PI review ZIP for the HRT-P043 audit."""
from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import date
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "HRT_P043_HirotaBridge_PI_Audit_20261104.zip"
SIDECAR = OUT.with_suffix(OUT.suffix + ".sha256")
FILES = [
    "README.md",
    "01_EXECUTIVE_REVIEW.md",
    "02_THEORY_AUDIT.md",
    "03_RESULTS_AND_STATISTICS.md",
    "04_LITERATURE_AUDIT.md",
    "05_RED_TEAM_REVIEW.md",
    "06_REPRODUCIBILITY_GAPS.md",
    "07_BOUNDED_PAPER_ROUTE.md",
    "08_ARTIFACT_RECOVERY_AND_UPDATED_LITERATURE.md",
    "audit_table6.py",
    "table6_transcription.json",
    "table6_arithmetic_audit.json",
    "claim_ledger.json",
    "gate_state.json",
    "source_manifest.json",
    "literature_search_log.json",
    "build_release.py",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest().upper()


def main() -> None:
    for name in FILES:
        p = HERE / name
        if not p.is_file():
            raise FileNotFoundError(p)
    for p in HERE.glob("*.json"):
        json.loads(p.read_text(encoding="utf-8"))

    entries = [
        {"path": name, "sha256": sha256(HERE / name), "size_bytes": (HERE / name).stat().st_size}
        for name in FILES
    ]
    manifest = {
        "package_id": "HRT-P043-HirotaBridge-PI-Audit",
        "created_date": date.today().isoformat(),
        "decision": "HOLD_FOR_STATISTICAL_CLAIM_FREEZE_AND_SUBMISSION",
        "scope": "PI review dossier; all reported experimental metrics remain source-reported until raw artifacts are audited.",
        "source_manuscript_included": False,
        "full_text_extraction_included": False,
        "rendered_source_pages_included": False,
        "files": entries,
        "manifest_self_hash": "OMITTED_TO_AVOID_RECURSIVE_HASHING",
    }
    manifest_path = HERE / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    root = HERE.name
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in FILES:
            zf.write(HERE / name, f"{root}/{name}")
        zf.write(manifest_path, f"{root}/release_manifest.json")

    with zipfile.ZipFile(OUT, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC error in {bad}")
        names = zf.namelist()
        forbidden = [n for n in names if n.lower().endswith((".pdf", ".png", ".txt"))]
        if forbidden:
            raise RuntimeError(f"Forbidden source/render files in release: {forbidden}")
        if len(names) != len(FILES) + 1:
            raise RuntimeError(f"Unexpected ZIP member count: {len(names)}")

    digest = sha256(OUT)
    SIDECAR.write_text(f"{digest}  {OUT.name}\n", encoding="ascii")
    print(json.dumps({
        "archive": str(OUT),
        "sha256": digest,
        "members": len(FILES) + 1,
        "crc": "PASS",
        "source_pdf_or_extracted_text_included": False,
    }, indent=2))


if __name__ == "__main__":
    main()
