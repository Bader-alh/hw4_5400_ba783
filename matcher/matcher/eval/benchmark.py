"""Time the same Jaccard comparisons in serial and with a process pool."""

import logging
from itertools import islice
from multiprocessing import get_context
from statistics import median
from time import perf_counter

from matcher.name_matcher import JaccardScorer
from matcher.utils.parse_tsv import TsvIterator


def score_chunk(pairs):
    #both versions call this function so they do the same scoring work
    return [JaccardScorer.score(name, alias) for name, alias in pairs]


def benchmark(path, pair_count, workers, repeats=3):
    if pair_count < 1 or workers < 2 or repeats < 1:
        raise ValueError("benchmark needs positive pair/repeat counts and at least two workers")

    #read the pairs before starting the timer so file reads aren't included
    with TsvIterator(path) as rows:
        pairs = [(row.name1, row.name2) for row in islice(rows, pair_count)]

    if not pairs:
        raise ValueError("no pairs available for the benchmark")

    #give both versions the same batches in the same order
    chunk_size = 10_000
    chunks = [
        pairs[start : start + chunk_size]
        for start in range(0, len(pairs), chunk_size)
    ]

    serial_times = []
    parallel_times = []

    #use the same process start method on Windows and Linux
    context = get_context("spawn")

    for run in range(1, repeats + 1):
        #the serial version scores each chunk in the current process
        start = perf_counter()
        serial_scores = list(map(score_chunk, chunks))
        serial_elapsed = perf_counter() - start

        #include starting the workers and sending the batches and scores back and forth
        start = perf_counter()
        with context.Pool(workers) as pool:
            parallel_scores = pool.map(score_chunk, chunks)
        parallel_elapsed = perf_counter() - start

        #check that the scores and their order match before recording the times
        if serial_scores != parallel_scores:
            raise RuntimeError("serial and parallel scores differ")

        serial_times.append(serial_elapsed)
        parallel_times.append(parallel_elapsed)
        logging.info(
            "Benchmark run %d: serial %.3fs, %d workers %.3fs",
            run,
            serial_elapsed,
            workers,
            parallel_elapsed,
        )

    #use the median so one unusually slow run has less effect
    serial_median = median(serial_times)
    parallel_median = median(parallel_times)
    speedup = serial_median / parallel_median

    return {
        "pairs": len(pairs),
        "workers": workers,
        "serial_seconds": serial_times,
        "parallel_seconds": parallel_times,
        "median_serial_seconds": serial_median,
        "median_parallel_seconds": parallel_median,
        "speedup": speedup,
    }