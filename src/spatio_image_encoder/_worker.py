"""One campaign worker process: ``python -m spatio_image_encoder._worker <args.pkl> <status.json>``.

Started by ``run_campaign(..., workers=n)`` with ``CUDA_VISIBLE_DEVICES`` set
to one GPU; writes its ``CampaignStatus`` to ``status.json``.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    args_path, status_path = (argv or sys.argv[1:])[:2]
    from .campaign import run_campaign

    kwargs = pickle.loads(Path(args_path).read_bytes())
    status = run_campaign(**kwargs, workers=1, log=lambda line: print(line, flush=True))
    Path(status_path).write_text(json.dumps({"state": status.state, "hours": status.hours, "root": str(status.root)}))


if __name__ == "__main__":
    main()
