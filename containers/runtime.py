"""Translate the Poetry export and adapt CPU-only TensorFlow distribution metadata."""

import base64
import csv
import hashlib
import importlib.metadata
import re
import sys
from pathlib import Path


def export(directory: Path) -> None:
    variants = {}
    for name in ("gpu", "cpu", "deeplc-ms2pip-cpu", "alphapeptdeep-gpu"):
        path = directory / f"{name}.lock"
        # The application wheel is built from this checkout, not installed as a path dependency.
        text = re.sub(r"^quantms-rescoring @ file:[^\n]*\n", "", path.read_text(), flags=re.M)
        if name in {"cpu", "deeplc-ms2pip-cpu"}:
            text, removed = re.subn(
                r"^tensorflow==[^\n]*\n(?:[ \t]+[^\n]*\n)*", "", text, flags=re.M
            )
            if removed != 1 or not re.search(r"^tensorflow-cpu==", text, re.M):
                raise ValueError("Expected one pinned wheel for each TensorFlow variant")
            if re.search(r"^(nvidia-|triton==)", text, re.M) or (name == "cpu" and not re.search(
                r"^torch==[^ ;]+\+cpu[ ;]", text, re.M
            )):
                raise ValueError("CPU export contains unexpected PyTorch or CUDA dependencies")
        if name == "deeplc-ms2pip-cpu" and re.search(r"^(torch|peptdeep)==", text, re.M):
            raise ValueError("DeepLC/MS2PIP image must not contain PyTorch or PeptDeep")
        if name == "alphapeptdeep-gpu" and re.search(
            r"^(tensorflow[-=]|deeplc[=r]|ms2rescore==)", text, re.M
        ):
            raise ValueError("AlphaPeptDeep image must not contain TensorFlow or MS2Rescore")
        variants[name] = re.split(r"(?m)^(?=\S)", text)

    # Use byte-identical, hash-pinned requirement blocks only; differing versions remain
    # in their individual overlays. Keep index options out of the shared layer.
    common = [block for block in variants["gpu"] if block.strip()
              and not block.startswith("-") and all(block in blocks for blocks in variants.values())]
    if not common:
        raise ValueError("No shared requirements found")
    (directory / "common.lock").write_text("".join(common))
    for name, blocks in variants.items():
        (directory / f"{name}.lock").write_text(
            "".join(block for block in blocks if block not in common)
        )


def adapt_metadata(variant: str) -> None:
    changes = {}
    if variant in {"cpu", "deeplc-ms2pip-cpu"}:
        for name in ("deeplc", "deeplcretrainer"):
            changes[name] = {"tensorflow": "tensorflow-cpu"}
        changes["quantms-rescoring"] = {"tensorflow": "tensorflow-cpu"}
    if variant == "deeplc-ms2pip-cpu":
        changes["quantms-rescoring"].update({"peptdeep": None, "torch": None})
    if variant == "alphapeptdeep-gpu":
        changes["quantms-rescoring"] = {
            "deeplc": None, "ms2rescore": None, "tensorflow": None, "keras": None,
        }
    for name, replacements in changes.items():
        distribution = importlib.metadata.distribution(name)
        metadata = next(file for file in distribution.files if file.name == "METADATA")
        record = next(file for file in distribution.files if file.name == "RECORD")
        metadata_path = distribution.locate_file(metadata)
        content = metadata_path.read_bytes()
        for requirement, replacement in replacements.items():
            prefix = rb"^Requires-Dist: " + requirement.encode() + rb"(?=[\s(<>=!~;])"
            if replacement is None:
                content, replaced = re.subn(prefix + rb"[^\n]*\n", b"", content, flags=re.M | re.I)
            else:
                content, replaced = re.subn(
                    prefix, b"Requires-Dist: " + replacement.encode(), content, flags=re.M | re.I
                )
            if replaced != 1:
                raise ValueError(f"Expected one {requirement} requirement in {name}")
        metadata_path.write_bytes(content)
        record_path = distribution.locate_file(record)
        with record_path.open(newline="") as file:
            rows = list(csv.reader(file))
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
        for row in rows:
            if row[0] == str(metadata):
                row[1:] = [f"sha256={digest}", str(len(content))]
                break
        else:
            raise ValueError(f"Missing METADATA in {name} RECORD")
        with record_path.open("w", newline="") as file:
            csv.writer(file).writerows(rows)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["export", directory]:
            export(Path(directory))
        case ["cpu" | "deeplc-ms2pip-cpu" | "alphapeptdeep-gpu" as variant]:
            adapt_metadata(variant)
        case _:
            raise SystemExit("Expected export LOCK_DIRECTORY or a target name")
