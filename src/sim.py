"""Fast in-process Potato simulator with a judge/player embedding mismatch.

Judge always uses the true public embeddings. The player gets a distorted copy,
which is the only local proxy we have for "judge uses a different model".
"""
import json, os, sys, numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
D = BASE.parent / "data"
words = json.load(open(D / "vocabulary.json"))
E = np.load(D / "public_embeddings.npy").astype(np.float32)
SECRETS = json.load(open(D / "test_public.json"))
w2i = {w.casefold(): i for i, w in enumerate(words)}
N = len(words)


def l2(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


JUDGE = l2(E) @ l2(E).T   # judge's ground truth


def distort(seed, kind, amount):
    """Produce the player's view of the embeddings."""
    if amount == 0:
        return E.copy()
    rng = np.random.default_rng(seed)
    X = E.copy()
    if kind == "gauss":
        X += rng.normal(0, amount * E.std(), E.shape).astype(np.float32)
    elif kind == "drop":          # keep a random fraction of dimensions
        keep = rng.random(E.shape[1]) > amount
        X = X[:, keep]
    elif kind == "rot":           # random rotation mixed in at strength `amount`
        d = E.shape[1]
        A = rng.normal(0, 1, (d, d)).astype(np.float32)
        Q, _ = np.linalg.qr(A)
        X = (1 - amount) * X + amount * (X @ Q)
    return X


def play(make_player, secret_idx, judge=JUDGE):
    p = make_player()
    w1, w2 = w2i["lamp"], w2i["potato"]
    for turn in range(1, 31):
        a, b = float(judge[secret_idx, w1]), float(judge[secret_idx, w2])
        if abs(a - b) <= 1e-12:
            win, verdict = w1, "same"
        elif a > b:
            win, verdict = w1, "first"
        else:
            win, verdict = w2, "second"
        prop = p.respond({"turn": turn, "winner_word": words[win], "verdict": verdict,
                          "word1": words[w1], "word2": words[w2]})
        j = w2i[prop.casefold()]
        if j == secret_idx:
            return turn
        w1, w2 = win, j
    return None


def suite(make_player, judge=JUDGE, secrets=None):
    secrets = secrets or SECRETS
    total, wins, turns = 0.0, 0, []
    for s in secrets:
        t = play(make_player, w2i[s.casefold()], judge)
        if t is not None:
            wins += 1
            turns.append(t)
            total += 1.0 - 0.02 * max(0, t - 10)
    return dict(score=100 * total / len(secrets), wins=wins, n=len(secrets),
                median=float(np.median(turns)) if turns else None)
