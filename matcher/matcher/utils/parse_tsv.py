"""Read labeled TSV pairs and create entity-level data splits."""

import csv
import logging
import random
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass
class Comparison:
    """A pair of names, its reference label and its similarity score."""

    name1: str
    name2: str
    label: int
    score: float = 0.0


class DocIterator(Iterator):
    def __str__(self):
        return type(self).__name__


class TsvIterator(DocIterator):
    """Read name, alias, and a 0/1 label, with or without a header."""

    def __init__(self, path):
        self.path = path
        self.fp = open(path, encoding="utf-8-sig", newline="")
        self.reader = csv.reader(self.fp, delimiter="\t")

    def __next__(self):
        #another call after the last row should still stop the iterator
        if self.fp.closed:
            raise StopIteration

        try:
            row = next(self.reader)

            #Canvas has no header, but the test file has one
            has_header = (
                self.reader.line_num == 1
                and len(row) == 3
                and row[2].lower() in {"label", "match", "is_match"}
            )
            if has_header:
                row = next(self.reader)

            if len(row) != 3 or row[2] not in {"0", "1"}:
                raise ValueError(
                    f"{self.path}:{self.reader.line_num}: expected name, alias, 0/1"
                )

            name, alias, label = row
            return Comparison(name, alias, int(label))

        except (StopIteration, ValueError, csv.Error):
            #close the file when we reach the end or when a row can't be read
            self.fp.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.fp.close()


def split_index(index_path, queries_path, train_path, test_path, seed=5400):
    """Keep every pair for a query in the same split."""

    #remove duplicate queries while keeping their order before shuffling
    with open(queries_path, encoding="utf-8-sig") as query_file:
        queries = list(dict.fromkeys(line.rstrip("\r\n") for line in query_file))

    if len(queries) < 2:
        raise ValueError("need at least two query names to split the index")

    #assign whole query names to train or test before reading the pairs
    random.Random(seed).shuffle(queries)
    split_at = int(0.8 * len(queries))
    training = set(queries[:split_at])
    testing = set(queries[split_at:])
    seen = set()

    with (
        TsvIterator(index_path) as rows,
        open(train_path, "w", encoding="utf-8", newline="") as train_file,
        open(test_path, "w", encoding="utf-8", newline="") as test_file,
    ):
        train_writer = csv.writer(train_file, delimiter="\t", lineterminator="\n")
        test_writer = csv.writer(test_file, delimiter="\t", lineterminator="\n")

        #send each row to the split assigned to its query name
        for row in rows:
            if row.name1 in training:
                writer = train_writer
            elif row.name1 in testing:
                writer = test_writer
            else:
                raise ValueError(f"query in index missing from query list: {row.name1!r}")

            seen.add(row.name1)
            writer.writerow((row.name1, row.name2, row.label))

    #check that every query in the list actually had rows in the index
    if seen != training | testing:
        raise ValueError("some names in the query list have no rows in the index")

    logging.info(
        "Split by query name with seed %d: %d train, %d test",
        seed,
        len(training),
        len(testing),
    )