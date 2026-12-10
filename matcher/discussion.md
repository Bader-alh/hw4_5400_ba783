# Assignment 4: Fuzzy Name Matching

## A. Data and split

The Wikidata query returned 250 names in English. For the actual experiment, I used the two files from Canvas. There were 250 query names and 10,000 candidate rows for each one, for a total of 2.5 million pairs. Only 861 pairs were labeled as matches, so the data is very imbalanced.

I used the full dataset since it ran quickly on my computer. I used seed `5400` to shuffle the query names, then put 200 names in training and 50 in testing. All rows for the same query stayed in the same split. Both splits search the same candidate index, so candidate names can appear in both.

| Split | Query names | Total pairs | Matches |
| --- | ---: | ---: | ---: |
| Training | 200 | 2,000,000 | 734 |
| Test | 50 | 500,000 | 127 |

## B-G. Thresholds and results

For each fuzzy method, I looked at precision and recall at different thresholds on the training set. I chose the threshold that gave the highest training F1. If two thresholds had the same F1, I used the higher one. I then applied those thresholds to the test set, which gave me the results below.

| Method | Threshold | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| Exact match | Exact equality | 1.0000 | 0.1260 | 0.2238 |
| Jaccard | 0.7368421052631579 | 0.4262 | 0.4094 | 0.4177 |
| Normalized Levenshtein | 0.6451612903225806 | 0.5632 | 0.3858 | 0.4579 |
| TF-IDF cosine similarity | 0.500180218498 | 0.8019 | 0.6693 | 0.7296 |
| Jaro-Winkler (bonus) | 0.8796934865900383 | 0.5258 | 0.4016 | 0.4554 |

### B. Exact match

Exact match was correct every time it predicted a match, so the test precision was 1.0. However, it only found 16 of the 127 actual matches. Even a small difference, like adding a middle initial, is enough for this method to miss a match.

### C–E. Jaccard and threshold choice

Jaccard compares the set of characters in each name. At a threshold of 1.0, both names need to have the same set of characters. The order can be different, so two different names can still get a score of 1. At 0.01, almost any character overlap is enough. That gives us very high recall, but precision is close to zero because a lot of unrelated names share letters.

| Jaccard threshold | Training precision | Training recall | Training F1 |
| --- | ---: | ---: | ---: |
| 0.01 | 0.00037 | 0.9986 | 0.00074 |
| 0.50 | 0.00814 | 0.7016 | 0.0161 |
| 1.00 | 0.96491 | 0.0749 | 0.1391 |
| Selected (about 0.737) | 0.50218 | 0.3134 | 0.3859 |

The threshold that gave the best training F1 was around 0.737. At this threshold, Jaccard found 52 of the 127 test matches. Recall improved compared to exact match, but some of the extra pairs it predicted were false positives. The training plot is in `plots/jaccard-threshold.png`.

### F. Levenshtein

Levenshtein counts how many insertions, deletions, or substitutions it takes to change one name into the other. The code uses RapidFuzz and converts the distance to a similarity score by dividing it by the length of the longer name and subtracting from 1. I used a separate threshold because a Levenshtein score and a Jaccard score measure different things. The best threshold on the training set was around 0.645. On the test set, it had better precision than Jaccard, but slightly lower recall. The training plot is in `plots/levenshtein-threshold.png`.

### G. TF-IDF and cosine similarity

I think the Rockefeller example makes it clear why character n-grams help. If we treat the whole name as one token, "Nelson Rockefeller" and "Nelson A. Rockefeller" become different tokens. With character n-grams, they still share a lot of the same parts.

The vectorizer lowercases the names and uses n-grams of leng 1 through 4 by default. It fits on distinct name strings in the training pairs and uses the same vocab and IDF weights for the test pairs. TF-IDF puts less weight on common pieces, and cosine similarity compares the resulting vectors.

TF-IDF had the highest test F1 at 0.7296. It found 85 of the 127 matches and made 21 false-positive predictions. The two Rockefeller names scored around 0.838, while "Richard Nixon" and "Tricky Dick" scored around 0.051 even though they refer to the same person.

I exported test scores and sorted the false positives by score (in command line,,). The highest-scoring false positive was "Karl Carstens" and "Peter Carstens." They share a surname and scored around 0.655, above the cutoff of about 0.5002, even though the dataset labels them as different people. The training plot is in `plots/tfidf-threshold.png`.

## K. Matching English and Chinese names

The bilingual Wikidata query returned names such as “George Washington” and “乔治·华盛顿”. It also had both simplified and traditional Chinese characters. I would start by using the Wikidata item ID to group the English and Chinese names for the same person. If I didn't have a known English alias, I would try converting the Chinese name to Pinyin and checking variations in spacing, tone marks, and name order. I would also keep common spellings that people actually use, like “Tsai Ing-wen” and “Cai Yingwen”. If two people have the same romanized name, I would check something else about them, like their birth year or the office they held. I would evaluate the English–Chinese pairs separately to see if this actually helps.

## L(a). Jaro–Winkler

I included Jaro–Winkler because it is used for record linkage and can give a high score to names with small spelling differences. Jaro looks at matching characters and their order, and Winkler gives extra weight when the names start the same way. This can help when there's a typo near the end of the name, although people can also share the same first few letters. The test F1 was 0.4554, which was close to Levenshtein at 0.4579. The training plot is in `plots/jaro-winkler-threshold.png`.

Reference: Winkler, W. E. (1990). String Comparator Metrics and Enhanced Decision Rules in the Fellegi–Sunter Model of Record Linkage. American Statistical Association, Section on Survey Research Methods.

## L(b). Multiprocessing

I compared serial Jaccard scoring with four workers on the same 500,000 training pairs. Both versions used batches of 10,000 pairs and gave the same scores in all three runs. I loaded the file before timing. The parallel time includes starting the workers and sending the batches and scores between processes.

I ran this on Windows with an AMD Ryzen 7 5800X, 8 physical cores, 16 logical processors, and 32 GB of RAM.

| Run | Serial (seconds) | Four workers (seconds) |
| --- | ---: | ---: |
| 1 | 0.739 | 2.489 |
| 2 | 0.738 | 2.451 |
| 3 | 0.732 | 2.643 |
| Median | 0.738 | 2.489 |

The four-worker version took around 3.37 times as long, so the speedup was only 0.296×. I think this happened because each Jaccard comparison is already quick. Starting the workers and moving the data between them probably took more time than the workers saved.