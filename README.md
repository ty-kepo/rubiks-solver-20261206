# Rubik's Cube solver

[![make.fun · rubiks-cube-solver-01-run-20261206](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/ty-kepo/rubiks-solver-20261206/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/ty-kepo/rubiks-solver-20261206/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)

A near-optimal Rubik's Cube solver for the make.fun bounty, written from
scratch in TypeScript (Node 22, standard library only). It reads the 10
scrambled cubes from `/input/<id>/cube.txt` and writes a short move string
for each to `/output/<id>/solution.txt`, in one run.

Bounty: [Build the best Rubik's Cube solver](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)

## Approach

- **Cubie model from geometry.** Corners and edges are placed by 3D
  coordinates; the six quarter turns are derived by rotating layers of
  cubies, so the move tables follow from the cube's geometry rather than
  from a copied table.
- **Two-phase search, pushed toward optimality.** Phase 1 drives the cube
  into the subgroup `<U, D, R2, F2, L2, B2>`; phase 2 finishes inside it.
  Instead of stopping at the first pair of phases, the search enumerates
  phase-1 solutions level by level and finishes subgroup states in order
  of their estimated total length, keeping the shortest complete
  solution. Exact breadth-first pruning tables (twist/slice, flip/slice,
  twist/flip for phase 1; corner and edge permutation against slice
  permutation for phase 2) plus a joint corner-permutation/twist
  distance, a corner/slice distance, and two six-edge projection
  distances keep the enumeration small; corner and edge coordinates are
  derived lazily, only for nodes the cheap phase-1 bound lets through.
  Phase 2 is meet-in-the-middle: a breadth-first table holds every
  subgroup state within seven moves of solved, and a cache of exact
  phase-2 distances beyond the table makes repeat leaves decode their
  finish directly.
- **Target-bound improvement over 144 walks.** Twelve views of the cube
  (three choices of the phase-1 axis, each also inverted and mirrored),
  each combined with a short pre-move sequence of U/D turns, share one
  incumbent. The improvement search aims two moves below the incumbent
  rather than one — the tighter bound prunes harder, so its trees are
  several times smaller — and loosens by one when every walk completes
  the target without improving. Walks advance breadth-first by effective
  level through the shallow levels; past them, a walk that already
  produced a leaf estimating below the incumbent earns its deep levels
  ahead of the breadth-first order. A walk that exhausts every level
  that could beat the target proves no solution at the target exists.
- **Deterministic node budget.** The search budgets counted nodes, never
  the wall clock, so two executions write byte-identical outputs. The
  budget is spent in eight passes weighted by each cube's headroom and
  the score a one-move improvement would gain, and is sized to finish
  the whole set well inside the 60-second wall.

## Layout

- `main.ts` — the solver (entrypoint; `node main.ts`).
- `LICENSE` — MIT.
