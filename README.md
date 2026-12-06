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
  phase-1 solutions by increasing length and finishes each subgroup state
  with an optimal phase 2, keeping the shortest complete solution. Exact
  breadth-first pruning tables (twist/slice, flip/slice, twist/flip for
  phase 1; corner and edge permutation against slice permutation for
  phase 2) plus a joint corner-permutation/twist distance, a corner/slice
  distance, and two six-edge projection distances keep the enumeration
  small. Phase 2 is meet-in-the-middle: a breadth-first table holds every
  subgroup state within seven moves of solved, so finishing a leaf only
  searches the moves before the table takes over.
- **Views and pre-moves.** Twelve views of the cube (three choices of the
  phase-1 axis, each also inverted and mirrored) share one incumbent,
  each combined with a short pre-move sequence of U/D turns that shifts
  which phase-1 length the winning decomposition sits at. Walks advance
  in lockstep by effective level, and a walk that exhausts every level
  that could beat the incumbent proves it optimal.
- **Deterministic node budget.** The search budgets counted nodes, never
  the wall clock, so two executions write byte-identical outputs. The
  budget is spent in two passes — evenly first, then on the cubes with
  the most headroom left — and is sized to finish the whole set well
  inside the 60-second wall.

## Layout

- `main.ts` — the solver (entrypoint; `node main.ts`).
- `LICENSE` — MIT.
