"""Command-line entry point for splitting, scoring and running experiments."""

import argparse
import csv
import json
import logging
from contextlib import nullcontext
from itertools import groupby, islice
from operator import attrgetter
from pathlib import Path

import numpy as np

from matcher.eval.eval import metrics, save_threshold_plot, threshold_curve
from matcher.name_matcher import SCORERS, TfidfScorer
from matcher.utils.parse_tsv import TsvIterator, split_index


def training_names(path):
    """Collect every distinct training query and candidate string."""
    names = {}
    with TsvIterator(path) as rows:
        for row in rows:
            #the same name can show up in many rows, so only keep it once
            names[row.name1] = None
            names[row.name2] = None
    return names


def score_file(path, scorer, algorithm, output=None):
    """Score the input in batches and keep only the arrays needed for metrics."""
    counts = 0
    next_log = 250_000
    all_labels, all_scores = [], []

    #only open a second TSV if the user asked to save individual scores
    output_file = (
        open(output, "w", encoding="utf-8", newline="") if output else nullcontext()
    )

    logging.info("Starting %s on %s", algorithm, path)

    with TsvIterator(path) as rows, output_file as destination:
        writer = None
        if destination is not None:
            writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
            writer.writerow(("name", "alias", "label", "score", "prediction"))

        #Canvas keeps each query's rows together. Limit how many pairs we hold at once.
        for name, group in groupby(rows, key=attrgetter("name1")):
            while True:
                batch = list(islice(group, 10_000))
                if not batch:
                    break

                aliases = [row.name2 for row in batch]
                scores = np.asarray(scorer.score_many(name, aliases))
                labels = np.array([row.label for row in batch], dtype=np.int8)

                #keep the labels and scores for evaluation after reading the file
                all_labels.append(labels)
                all_scores.append(scores)

                if writer is not None:
                    chosen = predict(algorithm, scores, scorer.threshold)
                    for row, score, prediction in zip(batch, scores, chosen):
                        writer.writerow((row.name1, row.name2, row.label, score, int(prediction)))

                counts += len(batch)
                if counts >= next_log:
                    logging.info("%s scored %s name pairs", algorithm, f"{counts:,}")
                    next_log += 250_000

    if counts == 0:
        raise ValueError(f"no labeled pairs in {path}")

    logging.info("Finished %s on %s (%s name pairs)", algorithm, path, f"{counts:,}")
    return np.concatenate(all_labels), np.concatenate(all_scores)


def predict(algorithm, scores, threshold):
    #exact match always uses equality, even if someone passes a threshold of 0
    return scores == 1.0 if algorithm == "exact" else scores >= threshold


def make_scorer(algorithm, threshold, ngrams, fit_data):
    scorer_type = SCORERS[algorithm]
    if algorithm != "tfidf":
        return scorer_type("", "", threshold)

    #fit the vocabulary and IDF weights on training names before scoring
    scorer = TfidfScorer("", "", threshold, ngrams)
    names = training_names(fit_data)
    logging.info("Fitting TF-IDF on %s distinct training strings", f"{len(names):,}")
    return scorer.fit(names)


def run_experiment(train, test, plot_dir, ngrams):
    plot_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for algorithm in SCORERS:
        scorer = make_scorer(algorithm, 0.5, ngrams, train)
        labels, scores = score_file(train, scorer, algorithm)
        threshold = None

        #pick the cutoff on training scores only
        if algorithm != "exact":
            curve = threshold_curve(labels, scores)
            threshold = float(curve[-1])
            plot_path = plot_dir / f"{algorithm}-threshold.png"
            save_threshold_plot(algorithm, curve, plot_path)
            logging.info("Selected %s threshold %.12g", algorithm, threshold)

        training_metrics = metrics((labels, predict(algorithm, scores, threshold)))
        row = {
            "threshold": threshold,
            "training": training_metrics,
            "training_pairs": len(labels),
            "training_positive": int(labels.sum()),
        }

        #the discussion compares Jaccard at these three cutoffs
        if algorithm == "jaccard":
            row["training_examples"] = {
                value: metrics((labels, predict(algorithm, scores, value)))
                for value in (0.01, 0.5, 1.0)
            }

        #keep the same scorer and cutoff when moving to the held-out queries
        labels, scores = score_file(test, scorer, algorithm)
        row["test"] = metrics((labels, predict(algorithm, scores, threshold)))
        row["test_pairs"] = len(labels)
        row["test_positive"] = int(labels.sum())
        results[algorithm] = row
        logging.info("%s held-out metrics: %s", algorithm, row["test"])

    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split", action="store_true", help="generate the 80/20 entity split")
    mode.add_argument("--experiment", action="store_true", help="tune and evaluate all scorers")
    mode.add_argument("--benchmark", action="store_true", help="compare serial and parallel scoring")
    parser.add_argument("-f", "--file", type=Path, help="labeled input TSV for single-method scoring")
    parser.add_argument("-s", "--scorer", choices=SCORERS, default="exact")
    parser.add_argument("-e", "--evaluate", action="store_true", help="print precision, recall and F1")
    parser.add_argument("-o", "--output", type=Path, help="save per-pair scores to a TSV")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--ngram-range", type=int, nargs=2, default=(1, 4), metavar=("MIN", "MAX"))
    parser.add_argument("--train", type=Path, default=Path("data/annotated-index-train.tsv"))
    parser.add_argument("--test", type=Path, default=Path("data/annotated-index-test.tsv"))
    parser.add_argument("--index", type=Path, default=Path("data/annotated-index.tsv"))
    parser.add_argument("--queries", type=Path, default=Path("data/queries.tsv"))
    parser.add_argument("--seed", type=int, default=5400)
    parser.add_argument("--plots", type=Path, default=Path("plots"))
    parser.add_argument("--log-file", type=Path, default=Path("logs.txt"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=500_000, help="number of pairs for benchmarking")
    args = parser.parse_args()

    if not (args.split or args.experiment or args.benchmark or args.file):
        parser.error("give -f for scoring or use --split, --experiment or --benchmark")

    #compare resolved paths so a different spelling of the same path is caught too
    if args.output and args.file and args.output.resolve() == args.file.resolve():
        parser.error("--output must be different from the input file")

    return parser, args


def main():
    parser, args = parse_args()

    try:
        #show progress in terminal and append the same messages to the log
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[logging.FileHandler(args.log_file, encoding="utf-8"), logging.StreamHandler()],
        )

        if args.split:
            split_index(args.index, args.queries, args.train, args.test, args.seed)
        elif args.experiment:
            results = run_experiment(args.train, args.test, args.plots, args.ngram_range)
            print(json.dumps(results, indent=2))
        elif args.benchmark:
            from matcher.eval.benchmark import benchmark

            result = benchmark(args.train, args.pairs, args.workers)
            logging.info("Multiprocessing benchmark: %s", result)
            print(json.dumps(result, indent=2))
        else:
            scorer = make_scorer(args.scorer, args.threshold, args.ngram_range, args.train)
            labels, scores = score_file(args.file, scorer, args.scorer, args.output)

            #only print the metrics for a single scorer if the user passed -e
            if args.evaluate:
                predictions = predict(args.scorer, scores, args.threshold)
                print(json.dumps(metrics((labels, predictions)), indent=2))

    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()