"""Single-view SemanticKITTI inference. Load the selected weights once per window."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from rangeproto_worker import load_model, predict_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "config", "weight"):
        parser.add_argument(key, type=Path)
    parser.add_argument("epoch", type=int)
    parser.add_argument(
        "--frame",
        action="append",
        nargs=2,
        required=True,
        type=Path,
        metavar=("SCAN", "OUTPUT"),
    )
    args = parser.parse_args()
    model, transform = load_model(args.repo, args.config, args.weight, args.epoch, 19)
    from pointcept.utils.env import set_seed

    for scan, output in args.frame:
        # GridSample chooses one representative per voxel. A frame's result must
        # be reproducible whether requested on its own or in a longer window.
        set_seed(42)
        labels = predict_frame(model, transform, scan, 19, 4, 1.0)
        with NamedTemporaryFile(
            dir=output.parent, suffix=".npy", delete=False
        ) as pending:
            try:
                np.save(pending, labels, allow_pickle=False)
                pending.close()
                os.replace(pending.name, output)
            finally:
                Path(pending.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
