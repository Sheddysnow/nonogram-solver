[![Nonogram Solver](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Sheddysnow/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Sheddysnow/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram Solver

A solver for the make.fun "Build the best nonogram solver" bounty. One
program, `main.ts` (Node 22, standard library only), that solves all 10
nonogram puzzles of a set in one run, well inside the 60-second wall budget.

## How it works

- **Exact phase:** each row and column is solved exactly by a
  forward/backward dynamic program over its block placements (prefix sums
  make the range checks O(1)), iterated to a fixpoint. Then full probing:
  every unknown cell is tried both ways, and the cells both trials agree on
  are forced. Then depth-first search, branching on the most decisive cell
  of the most constrained line (placement-count probabilities pick the cell
  and its majority value first).
- **Annealing phase:** for the large puzzles the exact search cannot finish
  in budget, deterministic simulated annealing over block-shift moves (rows
  stay valid by construction; the energy is the columns' block-sequence
  edit distance), with occasional whole-row resampling as jump moves and
  reheating from the best grid on stalls.
- Deterministic: fixed iteration order, a seeded PRNG, no wall clock. Work
  is budgeted in line solves and annealing moves, never in time, so two
  runs produce byte-identical output.

## Input and output

Reads `/input/<id>/puzzle.txt` (width, height, then row and column clue
block lengths) and writes `/output/<id>/solution.txt` (`#` filled,
`.` empty, one line per row). For local runs the directories can be
overridden with `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR`.

## Run

```sh
node main.ts
```

## Local grade (from the kit directory)

```sh
node cli/makefun.mjs grade-local --kit . --bot <repository> --driver process
```

## Licence

MIT — see `LICENSE`.
