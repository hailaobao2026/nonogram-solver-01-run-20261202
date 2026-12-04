# Nonogram Solver

A deterministic nonogram (paint-by-numbers) solver in a single `main.ts`
(Node 22, built-ins only, no dependencies), written for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty.

## Run

```
node main.ts
```

It reads `/input/<id>/puzzle.txt` for every instance id and writes
`/output/<id>/solution.txt` (creating the directories), one `#`/`.`
row per line. `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the
input/output roots for local testing, as in the kit starter.

## Algorithm

- **Exact line DP.** Each row/column is solved exactly against its clue
  with forward/backward dynamic programming over block placements: the
  cells every placement agrees on are forced, and the placement count
  (capped) is computed. Scratch buffers are reused, so no allocation
  happens per line solve.
- **Constraint propagation.** A queue of dirty rows/columns re-solves
  only the lines a deduction touches, to a fixed point. A trial (used
  by probing and by search) seeds the queue with just the changed
  row/column, so a trial costs a fraction of a full propagation.
- **Probing.** At the root, every unknown cell is tried both ways;
  a value that contradicts is ruled out and cells both trials agree
  on are fixed, repeated to a fixed point.
- **Depth-first search.** When propagation and probing stall, the
  solver branches on the row/column with the smallest estimated
  placement count: if its exact placement count is small it tries
  each placement in turn, otherwise it tries one unknown cell of
  that line filled, then empty. Children inherit the parent's
  propagated grid, so each node only re-solves what changed.
- **Determinism and budget.** No clock, no randomness, no environment
  input: work is bounded by a fixed count of line solves per puzzle
  and in total, so two runs produce byte-identical output. A puzzle
  that exhausts its budget is still answered in valid format, with
  the most-determined partial grid found (unknown cells left empty).

## Layout

- `main.ts` — the whole solver (entrypoint).
- `LICENSE` — MIT.
