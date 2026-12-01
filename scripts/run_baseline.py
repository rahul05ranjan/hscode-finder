"""Run the nearest-neighbour baselines on the CROSS test set (and optionally HSCodeComp).

Usage:
    pip install -e ".[data]"
    python scripts/run_baseline.py                       # word-matching (TF-IDF) baseline
    python scripts/run_baseline.py --hscodecomp          # also score HSCodeComp

    pip install -e ".[train]"
    python scripts/run_baseline.py --model embed         # off-the-shelf embedding model
    python scripts/run_baseline.py --model both --hscodecomp --out results/baselines.json

Prints markdown tables you can paste into the model card.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hscode_finder.baselines import EmbeddingKnn, TfidfKnn, sentence_transformer_encoder
from hscode_finder.baselines.embed_knn import DEFAULT_MODEL
from hscode_finder.data import load_cross, load_hscodecomp, remove_overlap
from hscode_finder.metrics import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tfidf", "embed", "both"], default="tfidf")
    ap.add_argument("--embed-model", default=DEFAULT_MODEL, help="sentence-transformers model id")
    ap.add_argument("--k", type=int, default=25, help="neighbours that vote")
    ap.add_argument("--hscodecomp", action="store_true", help="also evaluate on HSCodeComp")
    ap.add_argument("--out", type=Path, default=None, help="write JSON results here")
    args = ap.parse_args()

    train = load_cross("train")
    val = load_cross("validation")
    test = load_cross("test")
    hscc = load_hscodecomp() if args.hscodecomp else []
    clean_train = remove_overlap(train, val + test + hscc)
    print(f"train {len(train)} -> {len(clean_train)} after removing overlap; test {len(test)}")

    models = {}
    if args.model in ("tfidf", "both"):
        models["tfidf-knn"] = lambda: TfidfKnn(k=args.k)
    if args.model in ("embed", "both"):
        models[f"embed-knn ({args.embed_model})"] = lambda: EmbeddingKnn(
            sentence_transformer_encoder(args.embed_model), k=args.k
        )

    eval_sets = {"CROSS test (200 rulings)": test}
    if hscc:
        eval_sets[f"HSCodeComp ({len(hscc)} listings)"] = hscc

    results: dict[str, dict] = {}
    for name, make in models.items():
        t0 = time.perf_counter()
        model = make().fit(clean_train)
        print(f"\n# {name}  (fit {time.perf_counter() - t0:.1f}s)")
        results[name] = {}
        for set_name, examples in eval_sets.items():
            preds = model.predict([e.text for e in examples])
            rep = evaluate(preds, [e.code for e in examples])
            results[name][set_name] = rep.as_dict()
            print(f"\n## {set_name}\n")
            print(rep.to_markdown())

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"k": args.k, "results": results}, indent=2))
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
