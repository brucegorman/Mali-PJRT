"""Convert the verified official CIFAR-10 archive into memory-mappable arrays."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import tarfile

import numpy as np


CIFAR10_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"


def prepare(archive, output):
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != CIFAR10_SHA256:
        raise ValueError(f"Unexpected CIFAR-10 archive SHA-256: {digest}")

    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "source.json"
    metadata.unlink(missing_ok=True)
    with tarfile.open(archive, "r:gz") as source:
        for split, batches in (("train", [f"data_batch_{i}" for i in range(1, 6)]),
                               ("test", ["test_batch"])):
            count = len(batches) * 10_000
            images = np.lib.format.open_memmap(output / f"{split}_images.npy", mode="w+",
                                               dtype=np.uint8, shape=(count, 32, 32, 3))
            labels = np.lib.format.open_memmap(output / f"{split}_labels.npy", mode="w+",
                                               dtype=np.uint8, shape=(count,))
            for i, name in enumerate(batches):
                with source.extractfile(f"cifar-10-batches-py/{name}") as member:
                    # The archive was checked against the exact official bytes above.
                    batch = pickle.load(member, encoding="bytes")
                rows = slice(i * 10_000, (i + 1) * 10_000)
                images[rows] = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                labels[rows] = batch[b"labels"]
            images.flush()
            labels.flush()
    metadata.write_text(json.dumps({"archive_sha256": digest, "train": 50_000, "test": 10_000}) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.output)
