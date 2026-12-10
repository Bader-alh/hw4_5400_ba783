from pathlib import Path

import pytest

from matcher.name_matcher import ExactMatchScorer, JaccardScorer, LevenshteinScorer, TfidfScorer
from matcher.utils.parse_tsv import TsvIterator


@pytest.fixture(scope="module")
def name_pairs():
    path = Path(__file__).parent / "data" / "test_names.tsv"
    with TsvIterator(path) as rows:
        return [(row.name1, row.name2) for row in rows]


def test_exact_match(name_pairs):
    joe, same_joe = name_pairs[0]
    other_name = name_pairs[1][1]
    assert ExactMatchScorer(joe, same_joe).is_match()
    assert ExactMatchScorer.score(joe, other_name) == 0.0
    assert not ExactMatchScorer(joe, other_name, threshold=0).is_match()


def test_jaccard(name_pairs):
    assert JaccardScorer.score(*name_pairs[2]) == 1.0
    assert JaccardScorer.score(*name_pairs[3]) == pytest.approx(2 / 4)
    assert JaccardScorer.score(*name_pairs[6]) == 0.0
    assert not JaccardScorer(*name_pairs[3], threshold=0.51).is_match()


def test_levenshtein(name_pairs):
    #kitten to sitting takes three edits and the longer name has seven characters
    first, second = name_pairs[4]
    assert LevenshteinScorer.score(first, second) == pytest.approx(4 / 7)
    assert LevenshteinScorer.score(second, first) == pytest.approx(4 / 7)
    assert LevenshteinScorer.score(second, second) == 1.0


def test_tfidf_cosine(name_pairs):
    first, second = name_pairs[5]
    scorer = TfidfScorer(first, second, ngram_range=(1, 1))
    with pytest.raises(ValueError, match="training names"):
        scorer.score(first, second)
    scorer.fit([first, second])
    assert scorer.score(first, first) == pytest.approx(1.0)
    assert 0 < scorer.score(first, second) < 1
    assert scorer.score(first, name_pairs[6][1]) == 0.0
    for invalid in ((0, 4), (1, 5), (4, 1), (1,), (1, 2.5)):
        with pytest.raises(ValueError, match="ngram_range"):
            TfidfScorer(first, second, ngram_range=invalid)
