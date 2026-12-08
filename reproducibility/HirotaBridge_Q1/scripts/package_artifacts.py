"""Create clean code, result, and checkpoint archives with SHA-256 manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


CODE_ROOTS = ["src", "scripts", "configs", "tests", "research", "notebooks"]
CODE_FILES = ["README.md", "pyproject.toml", "requirements.txt"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add_files(archive: zipfile.ZipFile, project: Path, files: list[Path]) -> list[dict]:
    records = []
    for path in sorted(set(files)):
        relative = path.relative_to(project)
        archive.write(path, Path("HirotaBridge_Q1") / relative)
        records.append(
            {"path": relative.as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=".")
    parser.add_argument("--prefix", default="HirotaBridge")
    args = parser.parse_args()
    project = Path(args.project).resolve()
    output = project / "submission_artifacts"
    output.mkdir(parents=True, exist_ok=True)

    code_paths = [project / name for name in CODE_FILES if (project / name).exists()]
    for root in CODE_ROOTS:
        directory = project / root
        if directory.exists():
            code_paths.extend(
                path
                for path in directory.rglob("*")
                if path.is_file() and "__pycache__" not in path.parts
            )
    result_paths = []
    result_root = project / "results"
    if result_root.exists():
        result_paths = [
            path
            for path in result_root.rglob("*")
            if path.is_file() and path.suffix != ".pt" and "checkpoints" not in path.parts
        ]
    checkpoint_root = project / "results" / "full" / "checkpoints"
    checkpoint_paths = (
        [path for path in checkpoint_root.rglob("*") if path.is_file()]
        if checkpoint_root.exists()
        else []
    )

    groups = {
        "code": code_paths,
        "notebook": [
            project / "notebooks" / "HirotaBridge_Full_Colab.ipynb"
        ] if (project / "notebooks" / "HirotaBridge_Full_Colab.ipynb").exists() else [],
        "results": result_paths,
        "checkpoints": checkpoint_paths,
    }
    manifest = {"project": str(project), "archives": {}}
    for name, paths in groups.items():
        archive_path = output / f"{args.prefix}_{name}.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            records = add_files(archive, project, paths)
        manifest["archives"][name] = {
            "file": archive_path.name,
            "bytes": archive_path.stat().st_size,
            "sha256": sha256(archive_path),
            "members": records,
        }
    manifest_path = output / f"{args.prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({name: data["file"] for name, data in manifest["archives"].items()}, indent=2))


if __name__ == "__main__":
    main()
