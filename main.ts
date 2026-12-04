// Nonogram solver: exact line DP + constraint propagation (seeded, so a
// trial only re-solves the lines it touches) + probing + depth-first
// search branching on the line with the fewest remaining placements.
// Deterministic: no clock, no randomness; work is bounded by a fixed
// count of line solves, so two runs produce identical bytes.
// Node 22, built-ins only, erasable TypeScript syntax only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget, counted in line solves (never in wall time).
const PER_PUZZLE_LINE_BUDGET = 100000;
const PROBE_MAX_DEPTH = 0;
const TOTAL_LINE_BUDGET = 200000;
const COUNT_CAP = 100000;
const PLACEMENT_BRANCH_LIMIT = 256;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };
type Work = { used: number; totalUsed: number; exhausted: boolean; softLimit: number };

// Reusable scratch for the line DP, sized for the largest line/clue.
type Scratch = {
  fillPref: Int32Array;
  emptyPref: Int32Array;
  pref: Uint8Array;
  suff: Uint8Array;
  cnt: Float64Array;
  fillMark: Int32Array;
  forced: Int8Array;
  rowBuf: Int8Array;
  colBuf: Int8Array;
};

function makeScratch(maxL: number, maxK: number): Scratch {
  const w = (maxK + 2) * (maxL + 2);
  return {
    fillPref: new Int32Array(maxL + 1),
    emptyPref: new Int32Array(maxL + 1),
    pref: new Uint8Array(w),
    suff: new Uint8Array(w),
    cnt: new Float64Array(w),
    fillMark: new Int32Array(maxL + 2),
    forced: new Int8Array(maxL),
    rowBuf: new Int8Array(maxL),
    colBuf: new Int8Array(maxL),
  };
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/).map(Number);
  const width = parts[0]!;
  const height = parts[1]!;
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// Analyse one line against its clue, using scratch buffers.
// Returns null when no placement fits the known cells; otherwise the
// forced values (in scratch.forced, valid until the next call) and the
// placement count (capped; only computed when needCount is true).
function analyseLine(
  line: Int8Array, lineLen: number, clue: number[], sc: Scratch, needCount: boolean,
): { forced: Int8Array; count: number } | null {
  const L = lineLen;
  const k = clue.length;
  const { fillPref, emptyPref, pref, suff, cnt, fillMark, forced } = sc;
  for (let i = 0; i < L; i++) {
    fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFill = (a: number, b: number): boolean => fillPref[b]! - fillPref[a]! === 0;
  const noEmpty = (a: number, b: number): boolean => emptyPref[b]! - emptyPref[a]! === 0;

  const W1 = L + 1;
  for (let i = 0; i <= L; i++) {
    const v = noFill(0, i) ? 1 : 0;
    pref[i] = v;
    cnt[i] = v;
  }
  // Boundary cells the DP loops never write: no block fits in an empty prefix.
  for (let j = 1; j <= k; j++) {
    pref[j * W1] = 0;
    cnt[j * W1] = 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      let ways = 0;
      if (line[i - 1] !== FILLED && pref[base + i - 1]) {
        ok = 1;
        if (needCount) ways += cnt[base + i - 1]!;
      }
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (pref[s]) {
            ok = 1;
            if (needCount) ways += cnt[s]!;
          }
        } else if (s >= 1 && line[s - 1] !== FILLED && pref[prev + s - 1]) {
          ok = 1;
          if (needCount) ways += cnt[prev + s - 1]!;
        }
      }
      pref[base + i] = ok;
      if (needCount) cnt[base + i] = ways > COUNT_CAP ? COUNT_CAP : ways;
    }
  }
  if (!pref[k * W1 + L]) return null;
  const totalCount = needCount ? cnt[k * W1 + L]! : 0;

  const W2 = L + 1;
  for (let i = 0; i <= L; i++) suff[k * W2 + i] = noFill(i, L) ? 1 : 0;
  // Boundary cells the DP loops never write: blocks cannot fit past the end.
  for (let j = 0; j < k; j++) suff[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && suff[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (suff[k * W2 + e]) ok = 1;
        } else if (e < L && line[e] !== FILLED && suff[next + e + 1]) ok = 1;
      }
      suff[base + i] = ok;
    }
  }

  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      const left = j === 0 ? !!pref[s] : s >= 1 && line[s - 1] !== FILLED && !!pref[j * W1 + s - 1];
      if (!left) continue;
      const right =
        j === k - 1 ? !!suff[k * W2 + e] : e < L && line[e] !== FILLED && !!suff[(j + 1) * W2 + e + 1];
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    // The diff-array prefix sum must advance on every cell, known or not.
    run += fillMark[c]!;
    if (line[c] !== UNKNOWN) {
      forced[c] = line[c]!;
      continue;
    }
    const canFill = run > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (pref[j * W1 + c] && suff[j * W2 + c + 1]) {
        canEmpty = true;
        break;
      }
    }
    if (!canFill && !canEmpty) return null;
    forced[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return { forced, count: totalCount };
}

// Cheap upper estimate of a line's placement count: distribute the slack
// among the k+1 gaps (binomial, capped). Ignores known cells, so it only
// ranks lines for branching, never decides correctness.
function estimateCount(lineLen: number, clue: number[]): number {
  let sum = 0;
  for (const b of clue) sum += b;
  const slack = lineLen - sum - (clue.length - 1);
  if (slack < 0) return 0;
  const n = slack + clue.length;
  const r = Math.min(clue.length, slack);
  let res = 1;
  for (let i = 1; i <= r; i++) {
    res = (res * (n - r + i)) / i;
    if (res > COUNT_CAP) return COUNT_CAP;
  }
  return Math.floor(res);
}

function lineIsComplete(grid: Int8Array, off: number, step: number, n: number, clue: number[]): boolean {
  let run = 0;
  let bi = 0;
  for (let i = 0; i < n; i++) {
    const v = grid[off + i * step]!;
    if (v === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// Propagate line constraints to a fixed point. Mutates grid.
// seedRows/seedCols (Uint8Array flags) restrict the initial queue to the
// lines a trial changed; without them every line is seeded.
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
function propagate(
  p: Puzzle, grid: Int8Array, work: Work, sc: Scratch,
  seedRows?: Uint8Array, seedCols?: Uint8Array,
): string {
  const W = p.width;
  const H = p.height;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const queue: number[] = [];
  const inQueue = new Uint8Array(H + W);
  const enqueue = (id: number): void => {
    if (!inQueue[id]) {
      inQueue[id] = 1;
      queue.push(id);
    }
  };
  if (seedRows) {
    for (let y = 0; y < H; y++) if (seedRows[y]) { rowDirty[y] = 1; enqueue(y); }
    for (let x = 0; x < W; x++) if (seedCols![x]) { colDirty[x] = 1; enqueue(H + x); }
  } else {
    for (let y = 0; y < H; y++) { rowDirty[y] = 1; enqueue(y); }
    for (let x = 0; x < W; x++) { colDirty[x] = 1; enqueue(H + x); }
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++]!;
    inQueue[id] = 0;
    if (id < H) {
      const y = id;
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        sc.rowBuf[x] = grid[y * W + x]!;
        if (sc.rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work.used++;
      work.totalUsed++;
      if (work.used > PER_PUZZLE_LINE_BUDGET || work.totalUsed > TOTAL_LINE_BUDGET) {
        work.exhausted = true;
        return 'budget';
      }
      if (work.used > work.softLimit) return 'budget';
      const res = analyseLine(sc.rowBuf, W, p.rows[y]!, sc, false);
      if (res === null) return 'contradiction';
      for (let x = 0; x < W; x++) {
        const v = res.forced[x]!;
        if (v !== UNKNOWN && v !== sc.rowBuf[x]) {
          grid[y * W + x] = v;
          if (!colDirty[x]) {
            colDirty[x] = 1;
            enqueue(H + x);
          }
        }
      }
    } else {
      const x = id - H;
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        sc.colBuf[y] = grid[y * W + x]!;
        if (sc.colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work.used++;
      work.totalUsed++;
      if (work.used > PER_PUZZLE_LINE_BUDGET || work.totalUsed > TOTAL_LINE_BUDGET) {
        work.exhausted = true;
        return 'budget';
      }
      if (work.used > work.softLimit) return 'budget';
      const res = analyseLine(sc.colBuf, H, p.cols[x]!, sc, false);
      if (res === null) return 'contradiction';
      for (let y = 0; y < H; y++) {
        const v = res.forced[y]!;
        if (v !== UNKNOWN && v !== sc.colBuf[y]) {
          grid[y * W + x] = v;
          if (!rowDirty[y]) {
            rowDirty[y] = 1;
            enqueue(y);
          }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  for (let y = 0; y < H; y++) if (!lineIsComplete(grid, y * W, 1, W, p.rows[y]!)) return 'contradiction';
  for (let x = 0; x < W; x++) if (!lineIsComplete(grid, x, W, H, p.cols[x]!)) return 'contradiction';
  return 'solved';
}

// Enumerate every placement of a line consistent with the known cells.
// Prefix sums make each feasibility check O(1); a gap before a block may
// not contain a FILLED cell (and growing the gap only makes that worse,
// so the loop breaks), and the blocks still to place must be long enough
// to cover every FILLED cell left. Returns false when the recursion
// exceeds ENUM_CALL_LIMIT, in which case the caller falls back to
// branching on a single cell instead.
const ENUM_CALL_LIMIT = 50000;
function enumerateLine(line: Int8Array, clue: number[], out: Int8Array[]): boolean {
  const L = line.length;
  const k = clue.length;
  const fillPref = new Int32Array(L + 1);
  const emptyPref = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFill = (a: number, b: number): boolean => fillPref[b]! - fillPref[a]! === 0;
  const noEmpty = (a: number, b: number): boolean => emptyPref[b]! - emptyPref[a]! === 0;
  const suffixLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixLen[j] = suffixLen[j + 1]! + clue[j]!;
  const cur = new Int8Array(L).fill(EMPTY);
  let calls = 0;
  let aborted = false;
  const rec = (j: number, pos: number): void => {
    if (aborted) return;
    if (++calls > ENUM_CALL_LIMIT) {
      aborted = true;
      return;
    }
    if (j === k) {
      // pos may be L+1 when the last block ends exactly at the line's end.
      if (!noFill(Math.min(pos, L), L)) return;
      for (let i = 0; i < L; i++) if (line[i] !== UNKNOWN && line[i] !== cur[i]) return;
      out.push(cur.slice());
      return;
    }
    // The separator cell before this block must not be FILLED.
    if (j > 0 && line[pos - 1] === FILLED) return;
    // Remaining blocks must cover every FILLED cell still ahead.
    if (suffixLen[j]! < fillPref[L]! - fillPref[Math.min(pos, L)]!) return;
    const len = clue[j]!;
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
    for (let s = pos; s + len + rest <= L; s++) {
      if (!noFill(pos, s)) break;
      if (!noEmpty(s, s + len)) continue;
      for (let c = s; c < s + len; c++) cur[c] = FILLED;
      rec(j + 1, s + len + 1);
      for (let c = s; c < s + len; c++) cur[c] = EMPTY;
      if (aborted) return;
    }
  };
  rec(0, 0);
  return !aborted;
}

// Probing: try the most-constrained unknown cells both ways (seeded
// propagation on a copy); a value that contradicts is ruled out, and
// cells both trials agree on are fixed. One call spends at most
// PROBE_CALL_BUDGET line solves, so a hard puzzle cannot eat the whole
// budget here. Mutates grid. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget' (budget = soft cap hit; deductions kept).
function probe(p: Puzzle, grid: Int8Array, work: Work, sc: Scratch): string {
  const W = p.width;
  const H = p.height;
  work.softLimit = PER_PUZZLE_LINE_BUDGET;
  const seedR = new Uint8Array(H);
  const seedC = new Uint8Array(W);
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  let result: string = 'stuck';
  for (let pass = 0; pass < 10; pass++) {
    // Rank unknown cells by the tighter of their row/column unknown counts.
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      rowUnk[y] = n;
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      colUnk[x] = n;
    }
    const cands: number[] = [];
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] === UNKNOWN) cands.push(cell);
    }
    if (cands.length === 0) { result = 'stuck'; break; }
    cands.sort((a, b) => {
      const ka = Math.min(rowUnk[(a / W) | 0]!, colUnk[a % W]!);
      const kb = Math.min(rowUnk[(b / W) | 0]!, colUnk[b % W]!);
      return ka - kb || a - b;
    });
    const take = cands;
    let moved = false;
    for (const cell of take) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.used > work.softLimit || work.exhausted) { result = 'stuck'; break; }
      const y = (cell / W) | 0;
      const x = cell % W;
      seedR.fill(0);
      seedC.fill(0);
      seedR[y] = 1;
      seedC[x] = 1;
      const trialA = grid.slice();
      trialA[cell] = FILLED;
      const statusA = propagate(p, trialA, work, sc, seedR, seedC);
      if (work.exhausted) { result = 'budget'; break; }
      const trialB = grid.slice();
      trialB[cell] = EMPTY;
      const statusB = propagate(p, trialB, work, sc, seedR, seedC);
      if (work.exhausted) { result = 'budget'; break; }
      if (statusA === 'solved') { grid.set(trialA); result = 'solved'; break; }
      if (statusB === 'solved' && statusA === 'contradiction') { grid.set(trialB); result = 'solved'; break; }
      if (statusA === 'contradiction' && statusB === 'contradiction') { result = 'contradiction'; break; }
      if (statusA === 'contradiction') { grid.set(trialB); moved = true; continue; }
      if (statusB === 'contradiction') { grid.set(trialA); moved = true; continue; }
      if (statusA === 'budget' || statusB === 'budget') continue;
      let agreed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
          grid[i] = trialA[i]!;
          agreed = true;
        }
      }
      if (agreed) moved = true;
    }
    if (result === 'solved' || result === 'contradiction' || result === 'budget') break;
    if (!moved) { result = 'stuck'; break; }
    const st = propagate(p, grid, work, sc);
    if (st === 'solved') { result = 'solved'; break; }
    if (st === 'contradiction') { result = 'contradiction'; break; }
    if (st === 'budget') { result = work.exhausted ? 'budget' : 'stuck'; break; }
  }
  work.softLimit = PER_PUZZLE_LINE_BUDGET;
  return result;
}

function solvePuzzle(p: Puzzle, work: Work, sc: Scratch): Int8Array | null {
  const W = p.width;
  const H = p.height;
  let fallback: Int8Array | null = null;
  const noteFallback = (grid: Int8Array): void => {
    if (fallback === null) {
      fallback = grid.slice();
      return;
    }
    let a = 0;
    let b = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) a++;
      if (fallback[i] !== UNKNOWN) b++;
    }
    if (a > b) fallback = grid.slice();
  };
  const seedR = new Uint8Array(H);
  const seedC = new Uint8Array(W);
  const visit = (grid: Int8Array, seedRows?: Uint8Array, seedCols?: Uint8Array, depth: number = 0): Int8Array | null => {
    work.softLimit = PER_PUZZLE_LINE_BUDGET;
    if (work.exhausted) return null;
    let status = propagate(p, grid, work, sc, seedRows, seedCols);
    if (status === 'solved') return grid;
    if (status === 'budget') return null;
    if (status === 'contradiction') return null;
    if (depth <= PROBE_MAX_DEPTH) {
      status = probe(p, grid, work, sc);
      if (status === 'solved') return grid;
      if (status === 'contradiction') return null;
      if (status === 'budget') return null;
    }
    noteFallback(grid);
    // Branch on the line with the smallest exact placement count, among
    // the lines with the fewest unknown cells (cheap to rank, exact to pick).
    type Cand = { isRow: boolean; index: number; unknown: number; est: number };
    const cands: Cand[] = [];
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
      if (unknown > 0) cands.push({ isRow: true, index: y, unknown, est: estimateCount(W, p.rows[y]!) });
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
      if (unknown > 0) cands.push({ isRow: false, index: x, unknown, est: estimateCount(H, p.cols[x]!) });
    }
    if (cands.length === 0) return null;
    cands.sort((a, b) => a.unknown - b.unknown || a.est - b.est || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
    let bestRow = -1;
    let bestCol = -1;
    let bestCount = Infinity;
    let bestUnknown = 0;
    const top = cands.slice(0, 6);
    for (const cand of top) {
      const len = cand.isRow ? W : H;
      const ln = new Int8Array(len);
      if (cand.isRow) for (let x = 0; x < W; x++) ln[x] = grid[cand.index * W + x]!;
      else for (let y = 0; y < H; y++) ln[y] = grid[y * W + cand.index]!;
      const res = analyseLine(ln, len, cand.isRow ? p.rows[cand.index]! : p.cols[cand.index]!, sc, true);
      if (res === null) return null;
      if (res.count < bestCount) {
        bestCount = res.count;
        bestRow = cand.isRow ? cand.index : -1;
        bestCol = cand.isRow ? -1 : cand.index;
        bestUnknown = cand.unknown;
        if (res.count <= 2) break;
      }
    }
    if (bestRow < 0 && bestCol < 0) return null;
    const isRow = bestRow >= 0;
    const idx = isRow ? bestRow : bestCol;
    const clue = isRow ? p.rows[idx]! : p.cols[idx]!;
    const lineLen = isRow ? W : H;
    const line = new Int8Array(lineLen);
    if (isRow) for (let x = 0; x < W; x++) line[x] = grid[idx * W + x]!;
    else for (let y = 0; y < H; y++) line[y] = grid[y * W + idx]!;
    const exact = analyseLine(line, lineLen, clue, sc, true);
    if (exact === null) return null;
    if (exact.count <= PLACEMENT_BRANCH_LIMIT) {
      const placements: Int8Array[] = [];
      if (enumerateLine(line, clue, placements)) {
        for (const place of placements) {
        const child = grid.slice();
        seedR.fill(0);
        seedC.fill(0);
        if (isRow) {
          seedR[idx] = 1;
          for (let x = 0; x < W; x++) {
            child[idx * W + x] = place[x]!;
            seedC[x] = 1;
          }
        } else {
          seedC[idx] = 1;
          for (let y = 0; y < H; y++) {
            child[y * W + idx] = place[y]!;
            seedR[y] = 1;
          }
        }
        const found = visit(child, seedR, seedC, depth + 1);
        if (found !== null) return found;
        if (work.exhausted) return null;
        }
        return null;
      }
    }
    // Too many placements (or enumeration aborted): branch on one unknown cell of that line.
    let cell = -1;
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[idx * W + x] === UNKNOWN) { cell = idx * W + x; break; }
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + idx] === UNKNOWN) { cell = y * W + idx; break; }
    }
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const child = grid.slice();
      child[cell] = v;
      seedR.fill(0);
      seedC.fill(0);
      seedR[(cell / W) | 0] = 1;
      seedC[cell % W] = 1;
      const found = visit(child, seedR, seedC, depth + 1);
      if (found !== null) return found;
      if (work.exhausted) return null;
    }
    return null;
  };
  const solved = visit(new Int8Array(W * H));
  if (solved !== null) return solved;
  const out = fallback ?? new Int8Array(W * H);
  const result = new Int8Array(out.length);
  for (let i = 0; i < out.length; i++) result[i] = out[i] === FILLED ? FILLED : EMPTY;
  return result;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const work: Work = { used: 0, totalUsed: 0, exhausted: false, softLimit: PER_PUZZLE_LINE_BUDGET };
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
  const sc = makeScratch(Math.max(puzzle.width, puzzle.height), maxK);
  work.used = 0;
  work.exhausted = false;
  const grid = solvePuzzle(puzzle, work, sc);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid!));
}
