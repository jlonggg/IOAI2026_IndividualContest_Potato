# 🥔 Potato — Semantic Word Guessing

Official task statement, IOAI 2026 Individual Contest.

## 1. Context and goal

Representing and comparing **word meaning** is a core problem in natural language
processing. Two words can share no characters and still sit close in meaning —
`hammer` and `shovel` are both tools.

In this task you build a system that **guesses a word from semantic similarity
alone**. The judge picks a secret word from a fixed vocabulary. Your program is
never told the secret; it only learns, for a pair of words, which of the two is
semantically closer to the secret.

The goal is to identify the secret word in **at most 30 turns** — the fewer turns,
the higher the score.

---

## 2. Task

Build a `PublicEmbeddingPlayer` that interacts with the judge to find the secret.

Every game opens with the same fixed pair:

```
lamp vs potato
```

Each turn the judge says which of the two words on the table is closer to the
secret. Your program then proposes **one new word** from the vocabulary.

### Example

```
secret: shovel

← {"turn": 1, "winner_word": "potato", "verdict": "second",
    "word1": "lamp", "word2": "potato"}
→ {"new_word": "rock"}

← {"turn": 2, "winner_word": "rock", "verdict": "second",
    "word1": "potato", "word2": "rock"}
→ {"new_word": "hammer"}

← {"turn": 3, "winner_word": "hammer", "verdict": "second",
    "word1": "rock", "word2": "hammer"}
→ {"new_word": "shovel"}

← {"status": "win"}
```

The game ends the moment a proposed word matches the secret exactly
(case-insensitive). Every proposed word **must** appear in
`dataset/vocabulary.json`.

### Protocol

Each turn the judge sends one JSON object:

```json
{
  "turn": 1,
  "winner_word": "potato",
  "verdict": "second",
  "word1": "lamp",
  "word2": "potato"
}
```

- `turn` — turn number, `1` to `30`.
- `word1`, `word2` — the two words being compared.
- `verdict`:
  - `first` — `word1` is closer to the secret.
  - `second` — `word2` is closer to the secret.
  - `same` — the two are equally close.
- `winner_word` — the word that stays on the table for the next comparison.
- On `verdict = "same"`, `word1` is the one kept.

Your program replies:

```json
{
  "new_word": "rock"
}
```

---

## 3. Data

A fixed vocabulary of **1602 English words**, with one public embedding per word.

```
dataset/
├── vocabulary.json
└── public_embeddings.npy
```

### `vocabulary.json`

1602 unique lowercase words. The secret is always one of them.

### `public_embeddings.npy`

Public embedding matrix, shape `(1602, 2560)`, dtype `float32`. Row `i`
corresponds to `vocabulary[i]`.

Solutions may use **only the public embeddings shipped in the dataset**.

> ⚠️ The judge decides which word is closer using **its own, separate semantic
> representation**. Optimizing against the public embeddings alone is therefore
> the central difficulty of the task.

---

## 4. Environment limits

- **Time:** at most 5 minutes total for start-up, preparation and every game.
- **Internet:** none.
- **Solution:** `solution.ipynb`, at most 1 MB.

Permitted libraries:

```
numpy
torch
sentence-transformers
```

**No pretrained models.** The only permitted inputs are:

```
dataset/vocabulary.json
dataset/public_embeddings.npy
```

---

## 5. Scoring

Each game allows at most 30 turns. A game scores by the turn on which the secret
is found:

$$Score = 1.0 - 0.02 \times \max(0, t - 10)$$

| turn found | score |
|---|---|
| 1–10 | 1.00 |
| 11 | 0.98 |
| 12 | 0.96 |
| 15 | 0.90 |
| 20 | 0.80 |
| 25 | 0.70 |
| 30 | 0.60 |
| not found | 0.00 |

The final score is the mean over all games, scaled to 100:

$$FinalScore = Mean(GameScore) \times 100$$

So the system must not only find the answer but find it **early**.

---

## 6. Suggested directions

You are free to design any algorithm over the public embeddings. Some starting
points:

- **Nearest neighbour** — use cosine similarity to find semantically close words.
- **Candidate search** — keep a candidate set and narrow it after each verdict.
- **Adaptive search** — pick the next word from the full comparison history.
- **Cluster-based search** — group the vocabulary and search region by region.
- **Hybrid** — combine similarity, winner history, and exploration.

> ⚠️ There is **no labelled training set**. The algorithm must work from the
> public embeddings plus whatever the judge reveals during play.

---

## 7. Submission format

A single file:

```
solution.ipynb
```

The notebook must contain the `PublicEmbeddingPlayer` implementation and all
logic needed to talk to the judge. No answer file or submission CSV.

### Requirements

- The filename must be exactly `solution.ipynb`.
- At most **1 MB**.
- Read and write over the judge's JSON protocol.
- Every proposed `new_word` must be in `dataset/vocabulary.json`.
- Handle up to 30 turns per game.
- `PublicEmbeddingPlayer` is constructed fresh at the start of each game.
- All games run inside a single program execution.

---

## 8. Local testing

```
python local_test.py solution.ipynb --limit 5
```

The local judge scores with the **public** embeddings, so its score is indicative
only and does not predict the real judge.

---

## 9. Submitting

1. Edit `PublicEmbeddingPlayer` in `solution.ipynb`.
2. Run the whole notebook to check it works.
3. Optionally run a local test as above.
4. Save `solution.ipynb`.
5. Zip it:

```
solution.ipynb
↓
solution.zip
```

6. Upload `solution.zip` to the contest system.

### Notes

- Submit exactly **one** `.zip`.
- It must contain `solution.ipynb`.
- Do not rename the notebook.
- Keep it under **1 MB**.
- Do not add `print(...)` to stdout — the judge expects protocol JSON there.
  Send diagnostics to stderr with `print(..., file=sys.stderr)`.
