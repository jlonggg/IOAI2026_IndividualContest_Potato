"""Score the class that is ACTUALLY IN solution.ipynb against the real judge.

Traps 2, 3 and 6 in CONTEXT are all the same failure: measure one thing, submit
another.  This closes it by converting the notebook exactly as the grader does
and running the class that comes out, not the one in body_final.py.

The same trap has a second mouth: the solution cell sets `START_TIME` when it is
exec'd and its planner switches itself off once `TIME_BUDGET` is spent.  A suite
is one contest run, so the cell is re-exec'd for EVERY suite.  Sharing one exec
across suites lets the first suite eat the budget, and every suite after it then
measures the greedy fallback while claiming to measure the submitted player.
"""
import json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import real, sim

NB = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / 'solution.ipynb')

with tempfile.TemporaryDirectory() as d:
    subprocess.run([sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'python',
                    NB, '--output', 'nb', '--output-dir', d],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    text = Path(d, 'nb.py').read_text()

start = text.index('# ===================== YOUR SOLUTION STARTS HERE')
end = text.index('# ====================== YOUR SOLUTION ENDS HERE')
cell = text[start:end]
assert cell.count('class PublicEmbeddingPlayer') == 1


def fresh_player_class():
    """One exec == one contest run, with its own time budget."""
    g = dict(words=sim.words, word_to_index=sim.w2i, similarities=real.PUB,
             normalized=sim.l2(sim.E), embeddings=sim.E, np=np)
    exec(compile(cell, 'solution-cell', 'exec'), g)
    return g['PublicEmbeddingPlayer']


# A contest run is 120 games, so FRESH is 12 separate runs of 120 -- not one
# run of 1440, which would spend the budget in the first eighth.
SUITES = ([('A (live leaderboard)', [real.A]), ('B (final ranking)', [real.B])]
          + [('FRESH 1440 unseen', [real.uniform(s) for s in range(21, 33)])])

for tag, runs in SUITES:
    t0, score, wins, n = time.time(), 0.0, 0, 0
    for secrets in runs:
        Player = fresh_player_class()
        r = sim.suite(lambda: Player(), judge=real.JUDGE, secrets=secrets)
        score += r['score'] * r['n']; wins += r['wins']; n += r['n']
    print('  %-22s score %6.2f   wins %4d/%4d   [%.1fs for %d games]'
          % (tag, score / n, wins, n, time.time() - t0, n), flush=True)
