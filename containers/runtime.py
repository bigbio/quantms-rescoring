"""Translate the Poetry export and adapt CPU-only TensorFlow distribution metadata."""

import base64
import csv
import hashlib
import importlib.metadata
import re
import sys
from pathlib import Path


def export(gpu: Path, cpu: Path) -> None:
    for path in (gpu, cpu):
        # The application wheel is built from this checkout, not installed as a path dependency.
        text = re.sub(r"^quantms-rescoring @ file:[^\n]*\n", "", path.read_text(), flags=re.M)
        if path == cpu:
            text, removed = re.subn(
                r"^tensorflow==[^\n]*\n(?:[ \t]+[^\n]*\n)*", "", text, flags=re.M
            )
            if removed != 1 or not re.search(r"^tensorflow-cpu==", text, re.M):
                raise ValueError("Expected one pinned wheel for each TensorFlow variant")
            if re.search(r"^(nvidia-|triton==)", text, re.M) or not re.search(
                r"^torch==[^ ;]+\+cpu[ ;]", text, re.M
            ):
                raise ValueError("CPU export contains unexpected PyTorch or CUDA dependencies")
        path.write_text(text)


def substitute_tensorflow() -> None:
    # The CPU wheel exports the same Python modules under a different distribution name.
    for name in ("deeplc", "deeplcretrainer"):
        distribution = importlib.metadata.distribution(name)
        metadata = next(file for file in distribution.files if file.name == "METADATA")
        record = next(file for file in distribution.files if file.name == "RECORD")
        metadata_path = distribution.locate_file(metadata)
        content, replaced = re.subn(
            rb"(^Requires-Dist: )tensorflow(?=[\s(<>=!~;])",
            rb"\g<1>tensorflow-cpu",
            metadata_path.read_bytes(),
            flags=re.M | re.I,
        )
        if replaced != 1:
            raise ValueError(f"Expected one TensorFlow requirement in {name}")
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
        case ["export", gpu, cpu]:
            export(Path(gpu), Path(cpu))
        case ["cpu"]:
            substitute_tensorflow()
        case _:
            raise SystemExit("Expected export GPU_LOCK CPU_LOCK or cpu")
