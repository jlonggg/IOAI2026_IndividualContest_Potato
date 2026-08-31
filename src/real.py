"""THE REAL JUDGE.

private_embeddings.npy is published by the organisers in the official HF
dataset (IOAI-official/ioai-2026-potato, CC-BY-4.0).  It is the exact table the
judge scores with, and secrets_leaderboard_a/b.json are the exact secret lists.

Used here ONLY as a measurement instrument.  Nothing from these files may enter
solution.ipynb -- the contest allows dataset/vocabulary.json and
dataset/public_embeddings.npy only.

Rule for using it: tune on A, confirm on B (and on uniform draws).  A is the
live leaderboard we already have a real score for, so it doubles as the
calibration check for the harness itself.
"""
import json, numpy as np
from pathlib import Path
import sim
from sim import words, w2i, N, l2

_CACHE = Path.home() / ".cache/huggingface/hub/datasets--IOAI-official--ioai-2026-potato/snapshots/122716fc56a212e58b1756158bdeb4c2ea2da5e6"
D = _CACHE if (_CACHE / "private/private_embeddings.npy").exists() else Path(__file__).resolve().parent.parent / "data"

PRIV = np.load(D / "private/private_embeddings.npy").astype(np.float32)
JUDGE = l2(PRIV) @ l2(PRIV).T          # judge's true similarity matrix
PUB = sim.l2(sim.E) @ sim.l2(sim.E).T  # what the player sees

A = json.load(open(D / "private/secrets_leaderboard_a.json"))
B = json.load(open(D / "private/secrets_leaderboard_b.json"))
TP = json.load(open(sim.D / "test_public.json"))


def uniform(seed, n=120):
    rng = np.random.default_rng(seed)
    return [words[i] for i in rng.choice(N, n, replace=False)]


def run(make_player, secrets=A):
    return sim.suite(make_player, judge=JUDGE, secrets=secrets)


def detail(make_player, secrets=A):
    """per-game turn (None = lost), in secret order."""
    return [sim.play(make_player, w2i[s.casefold()], JUDGE) for s in secrets]


def report(name, r):
    print(f"{name:34s} score={r['score']:6.2f}  wins={r['wins']:3d}/{r['n']}  "
          f"median={r['median']}", flush=True)
