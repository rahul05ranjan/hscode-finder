"""Run the TF-IDF nearest-neighbour baseline on the CROSS test set (and optionally HSCodeComp).

Usage:
    pip install -e ".[data]"
    python scripts/run_baseline.py --out results/baseline_tfidf.json
    python scripts/run_baseline.py --hscodecomp   # also score HSCodeComp

Prints a markdown table you can paste into the model card.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hscode_finder.baselines import TfidfKnn
from hscode_finder.data import load_cross, load_hscodecomp, remove_overlap
from hscode_finder.metrics import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=25, help="neighbours that vote")
    ap.add_argument("--hscodecomp", action="store_true", help="also evaluate on HSCodeComp")
    ap.add_argument("--out", type=Path, default=None, help="write JSON results here")
    args = ap.parse_args()

    train = load_cross("train")
    val = load_cross("validation")
    test = load_cross("test")
    held_out = val + test
    hscc = load_hscodecomp() if args.hscodecomp else []
    clean_train = remove_overlap(train, held_out + hscc)
    print(f"train {len(train)} -> {len(clean_train)} after removing overlap; test {len(test)}")

    model = TfidfKnn(k=args.k).fit(clean_train)
    results = {}

    preds = model.predict([e.text for e in test])
    rep = evaluate(preds, [e.code for e in test])
    results["cross_test"] = rep.as_dict()
    print("\n## CROSS test (200 rulings)\n")
    print(rep.to_markdown())

    if hscc:
        preds = model.predict([e.text for e in hscc])
        rep = evaluate(preds, [e.code for e in hscc])
        results["hscodecomp"] = rep.as_dict()
        print("\n## HSCodeComp (632 listings)\n")
        print(rep.to_markdown())

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"model": "tfidf-knn", "k": args.k, **results}, indent=2))
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
