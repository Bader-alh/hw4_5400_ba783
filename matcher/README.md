# DSAN 5400 Assignment 4: Fuzzy Name Matching

This project compares four ways of matching names from the Canvas dataset: exact match, Jaccard, Levenshtein, and TF-IDF cosine similarity. For the bonus, I also ran Jaro-Winkler and compared serial scoring with four workers. The results are in `discussion.md`.
## AI use disclosure

I used AI to help organize formatting of markdown structure and some content, also used to debug some code errors. Also used for some assistance on command line options
## Setup and testing

Open the outer `matcher` folder in VS Code. This is the folder with `environment.yml` and `setup.py`. In Anaconda Prompt, change to same folder and run:

```cmd
conda env create -f environment.yml
conda activate dsan5400-matcher
python -m pip install -e . --no-deps
python -m pytest -q
```

All four tests passed on my Windows machine.


## Run the experiment

The canva TSVs and the train/test split are in `data/`. To run experiment and benchmark:

```cmd
python -m matcher.bin.main --experiment
python -m matcher.bin.main --benchmark
```

The experiment picks thresholds on training split, gives precision, recall, and F1, and saves training threshold plots in `plots/`. The benchmark compares serial scoring with four workers on same 500,000 pairs and runs each version three times.

The program appends progress and results to `logs.txt`. Add `--log-file run.log` to either command if you want a separate log.

To recreate the 80/20 split by query name using seed `5400`, run:

```cmd
python -m matcher.bin.main --split
```

## Run one scorer

```cmd
python -m matcher.bin.main -f data/annotated-index-test.tsv -s exact -e
python -m matcher.bin.main -f data/annotated-index-test.tsv -s tfidf --ngram-range 2 4 --threshold 0.5 -e
python -m matcher.bin.main -f tests/data/test_names.tsv -s jaccard -e -o sample-scores.tsv
```

- `-f` takes a UTF-8 TSV with three columns: query name, candidate name, and a `0` or `1` match label. The Canvas files have no header. A header with `label`, `match`, or `is_match` in the third column also works.
- `-s` selects `exact`, `jaccard`, `levenshtein`, `tfidf`, or `jaro-winkler`.
- `-e` prints precision, recall, and F1. `-o` saves the scores and predictions to a TSV.
- Single-scorer fuzzy runs use a cutoff of `0.5` by default. Use `--threshold` to change it. Exact match uses literal string equality.
- TF-IDF uses character n-grams of length 1 through 4 by default. Use `--ngram-range` to change the range or `--train` to use a different file for fitting the vectorizer.

Run `python -m matcher.bin.main --help` to see all options. If the package is installed, you can also use `name-matcher`.

## Project layout

- `data/` contains the original TSVs and the train/test split.
- `matcher/name_matcher.py` contains the scorer interface and the five scorers.
- `matcher/utils/parse_tsv.py` reads the TSV files and creates the split.
- `matcher/eval/` contains the evaluation, plotting, and benchmark code.
- `matcher/bin/main.py` is the command-line entry point.
- `tests/` contains four pytest tests and their sample TSV.
- `plots/` contains the training threshold plots.

