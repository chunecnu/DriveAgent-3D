"""Index ground-truth environment points predicted as actors in the two public archives."""

import argparse
import gzip
import json
import struct
from contextlib import ExitStack
from pathlib import Path

import numpy as np

RECORD = np.dtype([("frame", "<u2"), ("gt", "i1"), ("pred", "i1"), ("pos", "<i2", 3)])


def build(root, target, ds):
    target = target / ds
    meta = json.loads((target / "index.json").read_text())
    frames = json.loads(gzip.decompress((target / "frames.dap").read_bytes()))
    if len(frames) > 65536:
        raise ValueError("frame index overflow")
    with ExitStack() as stack:
        files = [
            stack.enter_context(
                gzip.GzipFile(
                    filename=str(target / f"reverse{i}.dap"), mode="wb", mtime=0
                )
            )
            for i in range(len(meta["models"]))
        ]
        actors = np.zeros(256, bool)
        actors[meta["actors"]] = True
        for f, frame in enumerate(frames):
            if f % 8 == 0:
                buf = gzip.decompress((root / ds / f"{f // 8}.dap").read_bytes())
                offset = 0
            (n,) = struct.unpack_from("<I", buf, offset)
            if n != frame[3]:
                raise ValueError("full cloud required")
            offset += 4
            p = (
                np.frombuffer(buf, "<i2", 3 * n, offset)
                .reshape(3, n)
                .cumsum(axis=1, dtype="<i2")
                .T
            )
            offset += 8 * n
            gt = np.frombuffer(buf, "i1", n, offset)
            offset += n
            env = (gt >= 0) & ~actors[gt]
            for file in files:
                pred = np.frombuffer(buf, "i1", n, offset)
                offset += n
                mask = env & actors[pred]
                rows = np.empty(mask.sum(), dtype=RECORD)
                rows["frame"], rows["gt"], rows["pred"], rows["pos"] = (
                    f,
                    gt[mask],
                    pred[mask],
                    p[mask],
                )
                file.write(rows.tobytes())
        print(ds, [v.tell() // 10 for v in files], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cloud", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("docs/archive"))
    args = parser.parse_args()
    for key in ("nuscenes", "semantickitti"):
        build(args.cloud, args.dest, key)
