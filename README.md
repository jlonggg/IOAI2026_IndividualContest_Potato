# 🥔 Potato — Semantic Word Guessing (IOAI 2026)

The judge holds a secret word from a fixed 1602-word vocabulary. Each turn it
answers exactly **one** question: of the two words on the table, which is closer
in meaning to the secret? The winner stays, I propose a new word to challenge it.
Thirty turns, maximum.

```
Score(game) = 1.0 - 0.02 * max(0, t - 10)      loss = 0
FinalScore  = mean(Score) * 100
```

**Public score: 73.870 / 100.**

The difficulty is not asking clever questions. I am given
`public_embeddings.npy` (1602×2560); the judge grades with a **private table from
a different model** (1602×4096). Every inference I make runs on a map that is not
the map the judge is using — so the real problem is *modelling that mismatch*,
not running a binary search.

📄 **[Method write-up →](https://claude.ai/code/artifact/70ff24e6-4cea-474e-9d34-075994af03ef)**

---

## Layout

```
.
├── solution.ipynb    the submission — the whole method is in the "YOUR SOLUTION" cell
├── data/
│   ├── vocabulary.json         1602 words
│   ├── public_embeddings.npy   1602×2560, the only table the solution may read
│   ├── test_public.json        public secrets for smoke tests
│   └── private/                THE REAL JUDGE TABLE — measurement only, see "Scope"
├── src/
│   ├── local_test.py           official local grader (scores with public embeddings)
│   ├── sim.py, real.py         in-process harness: sim = simulator, real = the true judge
│   ├── verify_nb.py            scores the cell that is ACTUALLY in the notebook
│   └── write_solution.py       writes a body.py into the solution cell
└── docs/
    └── RULE.md                 the official task statement
```

---

## Method

Five mechanisms across four layers, all in one numpy cell, no dependency beyond
`numpy`.

### REPRESENTATION — two geometries, and a committee

From the same embedding table I build **two** similarity matrices:

| | |
|---|---|
| `raw` | plain cosine |
| `cen` | subtract the vocabulary mean vector, renormalize — removes the shared "hub" direction |

For each geometry, precomputed once at start-up:

- `LOG_RANK[g][i, c]` = `log1p(rank of c within i's own neighbour list)`
- `HUBNESS[g][i]` = z-scored mean similarity to its 10 nearest neighbours

### UPDATE — soft Bayes, nothing is ever eliminated

Each verdict is a constraint with an unknown inside it: if `x` is the secret then
`sim(x, winner) > sim(x, loser)`. Evaluated as one vector over all 1602 words:

```python
margin = sim[winner] - sim[loser]          # vector of length 1602

normal verdict:  log_post -= logaddexp(0, -margin / T)   # = log σ(margin/T)
"same" verdict:  log_post -= abs(margin) / T
```

This is a logistic (Bradley–Terry) likelihood. **There is no hard elimination.**
A contradicting word is penalized, not deleted, so a noisy verdict costs a little
probability mass instead of costing the game.

### PRIOR — reverse-rank, hubness, committee

```python
bias(g) = 0.3 * LOG_RANK[g][:, champion] + 0.3 * HUBNESS[g]
scores  = log_post + bias(primary) + 0.5 * bias(other)
```

- `LOG_RANK[:, champion]` enters with a **positive** weight, so a candidate that
  does *not* count the champion among its near neighbours scores higher
  (correlation −0.68 with similarity-to-champion). This attacks the exact failure
  of plain nearest-neighbour play: circling inside one cluster, swapping one
  synonym for another, narrowing nothing.
- `HUBNESS` prefers central words — they split the candidate set better than
  peripheral ones.
- The last term is a **committee**: half the same bias computed in the *other*
  geometry. A two-view ensemble on the prior side only; the posterior is untouched.

All three terms have magnitude around 2, while `log_post` accumulates into the
tens within a few turns. The prior steers the opening and then **stands aside**
on its own as evidence arrives. No decay schedule, no extra parameter.

### SELECTION — one-step lookahead over reachable mass

For the first 16 turns, and while the time budget holds, `argmax` is replaced by
a value function scored over the top-300 candidates:

```
value(a) = P(a is the secret)
         + E_verdict[ mass inside the top-(turns remaining - 1) ]
```

For each candidate `a`, the probability the judge rules for `a` over the champion
is `Σ_x posterior[x] · σ(margin_a[x] / T)`. The two possible answers produce two
hypothetical posteriors, and I measure **how much mass lands among the words I
still have turns left to name**.

This is deliberately *not* entropy. Entropy rewards splitting mass evenly, but
the observed failure is a secret still sitting around rank 75 on turn 30 — mass
that never **concentrated**. The objective optimizes the quantity that is
actually broken. The first term, `P(a is the secret)`, is an endogenous lottery
ticket: same probability units, not a new knob.

### CALIBRATION — the only thing that crosses games

A game that ends on turn `t < 30` means the last word proposed **was** the
secret. So every verdict in that game becomes a **labelled** sample of the margin
at the true secret — something unavailable during play. Collect them, and once
150 samples exist, fit by MLE over a 10-point grid:

```
(geometry, T) = argmax  Σ log σ(margin / T)
```

A 120-game suite yields roughly 2000 labelled samples to estimate exactly **two**
parameters: the temperature, and which geometry currently matches the judge
better. This is the only **legal** route to `T` — it reads nothing but judge
feedback observed at run time.

---

## Reproducing

```bash
# official local grader, public embeddings only (local score ≠ real score)
python src/local_test.py solution.ipynb --limit 20

# score the notebook on disk against the real judge table
python src/verify_nb.py

# swap in a different strategy: edit a body.py, write it into the solution cell
python src/write_solution.py body.py
```

To run the notebook directly, point it at the data:

```bash
POTATO_DATA_DIR=$PWD/data jupyter nbconvert --to notebook --execute solution.ipynb
```

`verify_nb.py` converts the notebook the way the grader does and runs the class
that **comes out of it**, never a `body.py` sitting on disk. Measuring one thing
and submitting another is the failure this repo is built to prevent.

### Two measurement traps worth knowing

**The local column is not the real column.** The local grader uses the public
embeddings as the judge, so it removes the one thing that defines this task and
grades an easier problem. The local number is systematically optimistic and is
not comparable to the official one. Read rank from it, never absolute value.

**The planner's time budget is global.** The solution cell sets `START_TIME` when
it is exec'd and switches the planner off once `TIME_BUDGET = 200s` is spent. One
suite is one contest run, so `verify_nb.py` re-execs the cell
for **every** suite. Sharing one exec lets the first suite eat the budget, and
every suite after it silently measures the greedy fallback while claiming to
measure the submitted player.

---

## Scope

`data/private/` holds the judge's table and the secret lists, published by the
organisers after the contest
([HuggingFace](https://huggingface.co/datasets/IOAI-official/ioai-2026-potato),
CC-BY-4.0). It is used **only as a measuring instrument**. Nothing from it enters
the notebook: the submission reads `vocabulary.json` and `public_embeddings.npy`
and nothing else, exactly as the rules require.

The two `.npy` tables (~41 MB) are not committed. Fetch them with:

```bash
huggingface-cli download IOAI-official/ioai-2026-potato --repo-type dataset --local-dir data
```
