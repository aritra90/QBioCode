#!/usr/bin/env python3
"""Which datasets of one collated run fall in Region A.

    python experiments/analysis/region_a_check.py $BENCH/collated_molnet2
    python experiments/analysis/region_a_check.py $BENCH/collated_molnet2 --write-ids ids.txt

Region A is section 3.3a of merged_tabular_vs_tcga_analysis.ipynb: the datasets where
every arm is near chance AND no side is ahead, i.e. where a wider quantum search has
room to change the verdict without having to beat a strong classical baseline.

    mean arm balanced accuracy <= 0.60     (the dataset is hard for everything)
    |delta| <= 0.10                        (and neither side is ahead)

with ``delta = classical - quantum`` per the notebook's sign convention, so delta > 0
means classical ahead. Both sides are the VALIDATION ENVELOPE: per cell
(Dataset, embeddings, iteration) the arm with the best ``tuning_score`` is picked
(``val_auc`` breaking ties) and scored on that cell's test rows -- fair_selection's rule,
not the best test score, which would be selection on the outcome. The thresholds and the
envelope come from qbio_analysis, so this script cannot drift from the notebook's
definition without the notebook's constants changing too.

This is a screen, not a test: no p-value, no multiplicity correction. It answers "is this
dataset in the box", which is what the Region A campaigns (merge_regiona.py) are selected
on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from qbio_analysis import (  # noqa: E402
    CLASSICAL_ARMS,
    QUANTUM_ARMS,
    cell_matrix,
    load_results,
    per_dataset_delta,
    validation_matrix,
)

#: Section 3.3a's box. Kept as the notebook names them so a grep finds both.
ACC_MAX = 0.6
DELTA_BAND = 0.10
DELTA_BAND_WIDE = 0.15

ARMS = list(CLASSICAL_ARMS) + list(QUANTUM_ARMS)


def placement(collated: Path) -> pd.DataFrame:
    """Per dataset: ``mean_arm_score`` and ``delta``, the two axes of the 3.3a plot.

    Raises:
        ValueError: When an arm the region is defined over is missing from the run, since
            a mean over a subset of the arms is not the same quantity and would silently
            shift every dataset along the difficulty axis.
    """
    df = load_results(collated)
    test = cell_matrix(df, "balanced_accuracy")
    val = validation_matrix(df)

    missing = [a for a in ARMS if a not in test.columns]
    if missing:
        raise ValueError(
            f"{collated}: no {missing} column(s). Region A's difficulty axis is the mean "
            f"over all {len(ARMS)} arms; with an arm missing it is a different axis. "
            f"Present: {sorted(test.columns)}"
        )

    return pd.DataFrame({
        "mean_arm_score": test[ARMS].mean(axis=1).groupby(level=0).mean(),
        "best_arm_score": test[ARMS].groupby(level=0).mean().max(axis=1),
        "delta": per_dataset_delta(test, val),
        "cells": test[ARMS].notna().all(axis=1).groupby(level=0).sum(),
    })


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("collated", type=Path,
                    help="a collate_results.py --out-dir holding ModelResults.csv")
    ap.add_argument("--write-ids", type=Path, default=None,
                    help="write the Region A dataset ids (one per line) here, in the "
                         "format experiments/pilot10/region_a/*.txt uses")
    args = ap.parse_args(argv)

    place = placement(args.collated.resolve())
    inside = (place.mean_arm_score <= ACC_MAX) & (place.delta.abs() <= DELTA_BAND)
    inside_wide = (place.mean_arm_score <= ACC_MAX) & (place.delta.abs() <= DELTA_BAND_WIDE)

    table = place.assign(region_a=inside, region_a_wide=inside_wide)
    table = table.sort_values("mean_arm_score")
    table.index = table.index.str.replace(".csv", "", regex=False)
    print(table[["mean_arm_score", "best_arm_score", "delta", "cells",
                 "region_a", "region_a_wide"]].round(4).to_string())

    n = int(inside.sum())
    print(f"\nRegion A (mean arm acc <= {ACC_MAX}, |delta| <= {DELTA_BAND}): "
          f"{n}/{len(place)} datasets")
    print(f"  widened to |delta| <= {DELTA_BAND_WIDE}: {int(inside_wide.sum())}")
    # Which cut excludes what: a corpus can miss the region for opposite reasons, and the
    # answer changes what you would do about it.
    print(f"  accuracy cut alone keeps {int((place.mean_arm_score <= ACC_MAX).sum())}; "
          f"delta band alone keeps {int((place.delta.abs() <= DELTA_BAND).sum())}")
    print(f"  delta: mean {place.delta.mean():+.4f}, "
          f"quantum ahead on {int((place.delta < 0).sum())}/{len(place)} datasets")

    if n:
        print(f"\n--- the {n} dataset(s) in Region A ---")
        # Selected on the column, not on `inside`: `table` has been sorted, so a boolean
        # array built from the unsorted frame would be applied POSITIONALLY and name the
        # wrong rows -- with the right count, which is what makes it hard to see.
        print(table[table["region_a"]][["mean_arm_score", "delta"]].round(4).to_string())
        shown = table[table["region_a"]]
        assert (shown.mean_arm_score <= ACC_MAX).all() and (shown.delta.abs() <= DELTA_BAND).all(), (
            "a listed dataset is outside the box -- the mask and the table disagree")

    if args.write_ids:
        ids = sorted(place.index[inside].str.replace(".csv", "", regex=False))
        args.write_ids.write_text(
            f"# Region A (mean arm balanced accuracy <= {ACC_MAX} and |delta| <= "
            f"{DELTA_BAND}), protocol selection (tuning_score, val_auc tie-break). "
            f"{len(ids)} datasets.\n"
            f"# Generated from {args.collated}/ModelResults.csv; regenerate, don't edit.\n"
            + "".join(f"{d}\n" for d in ids))
        print(f"\nwrote {len(ids)} ids to {args.write_ids}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
