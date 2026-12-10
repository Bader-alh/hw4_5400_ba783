"""Similarity scorers for pairs of names."""

from abc import ABC, abstractmethod

import numpy as np
from rapidfuzz.distance import JaroWinkler, Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer


class NameMatchScorer(ABC):
    """store a name pair and expose a common scoring interface."""

    def __init__(self, name1, name2, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

        self.name1 = name1
        self.name2 = name2
        self.threshold = threshold

    def __str__(self):
        return f"{type(self).__name__}: {self.name1} / {self.name2}"

    def __repr__(self):
        return (
            f"{type(self).__name__}({self.name1!r}, {self.name2!r}, "
            f"threshold={self.threshold!r})"
        )

    @staticmethod
    @abstractmethod
    def score(name1, name2):
        """Return the raw similarity between two names."""

    def is_match(self):
        return self.score(self.name1, self.name2) >= self.threshold

    def score_many(self, name, aliases):
        return [self.score(name, alias) for alias in aliases]


class ExactMatchScorer(NameMatchScorer):
    @staticmethod
    def score(name1, name2):
        return float(name1 == name2)

    def is_match(self):
        #a threshold of 0 would accept unequal names if we used the base method
        return self.name1 == self.name2


class JaccardScorer(NameMatchScorer):
    @staticmethod
    def score(name1, name2):
        #using sets means repeated letters and their order don't affect the score
        chars1, chars2 = set(name1), set(name2)
        union = chars1 | chars2

        #both strings are empty if there are no characters in the union
        return len(chars1 & chars2) / len(union) if union else 1.0


class LevenshteinScorer(NameMatchScorer):
    @staticmethod
    def score(name1, name2):
        #use normalized similarity so a higher score means a closer match
        return Levenshtein.normalized_similarity(name1, name2)


class TfidfScorer(NameMatchScorer):
    def __init__(self, name1, name2, threshold=0.5, ngram_range=(1, 4)):
        super().__init__(name1, name2, threshold)

        if not isinstance(ngram_range, (tuple, list)) or len(ngram_range) != 2:
            raise ValueError("ngram_range must contain a minimum and maximum")

        low, high = ngram_range
        if type(low) is not int or type(high) is not int or not 1 <= low <= high <= 4:
            raise ValueError("ngram_range must be two integers with 1 <= min <= max <= 4")

        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(low, high))
        self._name_rows = None

    def fit(self, names):
        #an alias can appear in many pairs, but only needs one row in the matrix
        name_rows = {name: i for i, name in enumerate(dict.fromkeys(names))}
        self._vectors = self.vectorizer.fit_transform(name_rows) #WHY IS THIS BREAKING???? kernal crashed,, adjust later,, (fixed?)
        self._name_rows = name_rows
        return self

    def score(self, name1, name2):
        return float(self.tfidf_matcher(name1, [name2])[0])

    def score_many(self, name, aliases):
        return self.tfidf_matcher(name, aliases)

    def tfidf_matcher(self, name, aliases):
        """Return cosine similarities for one query against the given aliases."""
        if self._name_rows is None:
            raise ValueError("fit the TF-IDF scorer on training names first")

        #reuse the query vector if we already made it during fitting
        query_row = self._name_rows.get(name)
        if query_row is None:
            query = self.vectorizer.transform([name])
        else:
            query = self._vectors[query_row]

        #the vectorizer normalizes the vectors, so use the dot product for cosine
        training_scores = (self._vectors @ query.T).toarray().ravel()

        #use -1 for aliases that don't have a row in the training matrix
        alias_rows = np.array(
            [self._name_rows.get(alias, -1) for alias in aliases],
            dtype=np.intp,
        )
        seen = alias_rows != -1
        scores = np.empty(len(aliases))
        scores[seen] = training_scores[alias_rows[seen]]

        #transform new aliasies with same vocabulary and fill original spots
        unseen_positions = np.flatnonzero(~seen)
        if unseen_positions.size:
            unseen_aliases = [aliases[i] for i in unseen_positions]
            unseen_vectors = self.vectorizer.transform(unseen_aliases)
            scores[unseen_positions] = (unseen_vectors @ query.T).toarray().ravel()

        #round tiny precision differences before comparing scores to the threshold
        return np.clip(scores, 0, 1).round(12)


class JaroWinklerScorer(NameMatchScorer):
    @staticmethod
    def score(name1, name2):
        #the Winkler adjustment gives extra weight to a shared prefix
        return JaroWinkler.normalized_similarity(name1, name2)


SCORERS = {
    "exact": ExactMatchScorer,
    "jaccard": JaccardScorer,
    "levenshtein": LevenshteinScorer,
    "tfidf": TfidfScorer,
    "jaro-winkler": JaroWinklerScorer,
}