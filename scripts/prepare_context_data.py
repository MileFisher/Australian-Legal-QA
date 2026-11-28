"""Recover notebook 01's splits and publish them only after exact hash verification."""

import argparse
import hashlib
import io
import json
import math
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODEL_DIRS, ROOT


def group_split(frame, fraction):
    # GroupShuffleSplit uses sorted unique groups and ShuffleSplit's seeded
    # permutation, then maps membership back to ascending original row indices.
    groups, inverse = np.unique(frame.document_id, return_inverse=True)
    indices = np.random.RandomState(42).permutation(len(groups))
    held_out = np.isin(inverse, indices[:math.ceil(fraction * len(groups))])
    return frame.iloc[np.flatnonzero(~held_out)].copy(), frame.iloc[np.flatnonzero(held_out)].copy()


def prepare_splits(archive=None, prepared=None, output=ROOT / "data/context_splits"):
    expected = json.loads((MODEL_DIRS["M2"] / "training_config.json").read_text())["split_sha256"]
    if prepared:
        raw = {name: (Path(prepared) / f"{name}.csv").read_bytes() for name in expected}
    else:
        with zipfile.ZipFile(archive) as bundle:
            names = [n for n in bundle.namelist() if Path(n).name == "court_decisions.csv"]
            if len(names) != 1 or bundle.getinfo(names[0]).file_size > 64 * 1024 * 1024:
                raise ValueError("Expected one bounded court_decisions.csv in the EDA archive.")
            court = pd.read_csv(io.BytesIO(bundle.read(names[0])))
        final = court[court.jurisdiction.isin(["new_south_wales", "commonwealth"])
                      & (court.question_tokens <= 128) & (court.answer_tokens <= 192)].copy().reset_index(drop=True)
        train, temporary = group_split(final, 0.2)
        validation, test = group_split(temporary, 0.5)
        raw = {name: frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
               for name, frame in [("train", train), ("validation", validation), ("test", test)]}
    actual = {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()}
    if actual != expected:
        raise ValueError(f"Recovered splits differ from M2 training. No files published. Actual hashes: {actual}")
    output = Path(output)
    if output.exists():
        if all((output / f"{name}.csv").read_bytes() == data for name, data in raw.items()):
            return actual
        raise ValueError("Existing split directory differs; choose a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".splits-") as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        for name, data in raw.items():
            (staging / f"{name}.csv").write_bytes(data)
        (staging / "manifest.json").write_text(json.dumps(dict(split_sha256=actual,
            source=str(prepared or archive), verified_against="M2 training_config.json"), indent=2), encoding="utf-8")
        staging.rename(output)
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, default=ROOT.parent / "legal_qa_output.zip")
    source.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/context_splits")
    args = parser.parse_args()
    print(json.dumps(prepare_splits(args.archive, args.prepared, args.output), indent=2))
