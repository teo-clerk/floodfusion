"""IGARSS 2027: rung 3 (fine-tuning on CEMS labels) for seeds 43 and 44. Exploratory; see reports/v1_3_deviations.md.

The recipe, folds, learning rate and scorer are v1.3's (``scripts/v13_queue.sh cv`` and ``score``); only the seed and
the output folder differ. ``crossval`` skips finished folds but restarts an interrupted one, so this driver hands
``fit`` the fold's own ``last.pt`` when there is one. A resumed fold restores weights, optimiser, schedule and sampler
epoch; the loader's augmentation stream restarts, so it is not bit-identical to an uninterrupted run. Every resume is
recorded in ``resumes.jsonl`` beside the runs.

    python scripts/igarss27_r3.py train --seed 43 --fold fold0
    python scripts/igarss27_r3.py score --seed 43
    python scripts/igarss27_r3.py train --seed 43 --fold fold0 --smoke      # 128 chips, 3 epochs, separate folder
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import floodfusion.train as train_module
from floodfusion import crossval, ladder

LOGGER = logging.getLogger("igarss27_r3")
OUT = Path("runs/igarss27")
FOLDS = tuple(f"fold{i}" for i in range(5))
SMOKE_CHIPS, SMOKE_EPOCHS, SMOKE_PAIRS = 128, 3, 1


def runs_root(seed: int, smoke: bool) -> Path:
    return OUT / ("smoke" if smoke else f"r3_seed{seed}")


def _resuming(fit: Any, root: Path) -> Any:
    """``fit`` that continues an interrupted run from its ``last.pt``, and never retrains a finished one."""
    def wrapped(data: Any, run_dir: Path, **kwargs: Any) -> dict[str, Any]:
        record = run_dir / "run.json"
        if record.is_file():
            done = json.loads(record.read_text(encoding="utf-8"))
            if done.get("status") == "finished":
                LOGGER.info("%s: training already finished, only its evaluation is missing", run_dir)
                return done
        last = run_dir / "last.pt"
        if last.is_file():
            LOGGER.warning("%s: resuming an interrupted run", run_dir)
            with (root / "resumes.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({"run": str(run_dir), "unix": time.time()}) + "\n")
            kwargs["resume"] = last
        return fit(data, run_dir, **kwargs)
    return wrapped


def _small(load: Any) -> Any:
    """Smoke test only: the first chips of each part, and few epochs."""
    def wrapped(cfg: Any, data_root: Any) -> Any:
        data = load(cfg, data_root)
        small = replace(data.cfg, train=replace(data.cfg.train, epochs=SMOKE_EPOCHS, warmup_epochs=1))
        return replace(data, train=data.train[:SMOKE_CHIPS], val=data.val[:SMOKE_CHIPS], cfg=small)
    return wrapped


def train(seed: int, fold: str, smoke: bool) -> None:
    root = runs_root(seed, smoke)
    root.mkdir(parents=True, exist_ok=True)
    train_module.fit = _resuming(train_module.fit, root)
    if smoke:
        train_module.load_training_data = _small(train_module.load_training_data)
    crossval.main(["run", "--data-root", "data/pool_v13", "--overlay", "configs/overlays/kurosiwo.yaml",
                   "--overlay", "reports/v13_lr_row21_fusion_context_seasonal.yaml", "--baseline-rows",
                   "--learned-rows", "21", "--seed-protocol", "full", "--init-from-root", "runs/v12/final/all/all",
                   "--runs-root", str(root), "--protocol", "kfold", "--fold", fold, "--seeds", str(seed)])


def score(seed: int, smoke: bool) -> None:
    from floodfusion.cems_scores_v12 import write_scores

    ladder.SEED = f"seed{seed}"      # score_r3 reads it for the run folders and the priors
    case_root = Path("data/cems_benchmark_v12")
    fold_of = ladder.fold_of_activation(Path("data/pool_v13/chips"))
    if smoke:                        # fold0's smallest held-out activation
        sizes = {a: sum(p.stat().st_size for p in case_root.glob(f"{a}_AOI*/events/*/stack.tif"))
                 for a, f in fold_of.items() if f == "fold0"}
        fold_of = {a: "fold0" for a in sorted(sizes, key=sizes.__getitem__)[:SMOKE_PAIRS]}
    scores = ladder.score_r3(runs_root(seed, smoke), case_root, fold_of, records=Path("data/cems_records"))
    out = runs_root(seed, smoke) / "scores.json.gz"
    write_scores(scores, out)
    LOGGER.info("scores written to %s (%d pairs)", out, len(scores["pairs"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=("train", "score"))
    parser.add_argument("--seed", type=int, choices=(43, 44), required=True)
    parser.add_argument("--fold", choices=FOLDS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "score":
        score(args.seed, args.smoke)
    elif args.fold is None:
        parser.error("train needs --fold")
    else:
        train(args.seed, args.fold, args.smoke)


if __name__ == "__main__":
    main()
