// Nonogram solver.
// Exact phase: line solving by forward/backward DP over each row/column
// (prefix sums give O(1) range checks) to a fixpoint; full probing (every
// unknown cell tried both ways, the cells both trials agree on are forced);
// depth-first search branching on the most decisive cell of the most
// constrained line. Annealing phase (for the large puzzles the exact search
// cannot finish): deterministic simulated annealing over block-shift moves
// (rows stay valid by construction, energy is the columns' block-sequence
// edit distance), plus occasional whole-row resampling as jump moves.
// Deterministic throughout: fixed iteration order, a seeded PRNG (never
// Math.random), no wall clock. Work is budgeted in line solves and in
// annealing moves, never in time, so two runs agree.
// Node 22, stdlib only. Input /input/<id>/puzzle.txt, output /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Work budgets (safety nets so a pathological puzzle can never run the
// whole set past its wall budget).
const WORK_PER_PUZZLE = 100000;
const WORK_TOTAL = 1000000;
const ANNEAL_MOVES_PER_PUZZLE = 800000;
const ANNEAL_MOVES_TOTAL = 3200000;

function parsePuzzle(text: string): { w: number; h: number; rows: number[][]; cols: number[][] } {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const parts = lines[0]!.split(/\s+/).map(Number);
  const w = parts[0]!;
  const h = parts[1]!;
  const parseClue = (line: string): number[] => {
    const nums = line.split(/\s+/).map(Number);
    if (nums.length === 1 && nums[0] === 0) return [];
    return nums;
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(parseClue(lines[1 + r]!));
  for (let c = 0; c < w; c++) cols.push(parseClue(lines[1 + h + c]!));
  return { w, h, rows, cols };
}

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

interface Work {
  n: number;
  limit: number;
  out: boolean;
  nodes: number;
}

interface Bufs {
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  changed: number[];
  scratchA: Int8Array;
  scratchB: Int8Array;
  fCount: Float64Array;
  bCount: Float64Array;
}

function makeBufs(pz: Puzzle): Bufs {
  const maxL = Math.max(pz.w, pz.h);
  let maxK = 0;
  for (const c of [...pz.rows, ...pz.cols]) if (c.length > maxK) maxK = c.length;
  return {
    rowBuf: new Int8Array(pz.w),
    rowOut: new Int8Array(pz.w),
    colBuf: new Int8Array(pz.h),
    colOut: new Int8Array(pz.h),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    emptyBefore: new Int32Array(maxL + 1),
    filledBefore: new Int32Array(maxL + 1),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    changed: [],
    scratchA: new Int8Array(pz.w * pz.h),
    scratchB: new Int8Array(pz.w * pz.h),
    fCount: new Float64Array((maxK + 1) * (maxL + 1) * 2),
    bCount: new Float64Array((maxK + 1) * (maxL + 1) * 2),
  };
}

// One line solved exactly: `line` (-1/0/1) against `clue`; writes the cells
// every consistent placement agrees on into `out`. Returns false when no
// placement fits. fwd[j][i]: blocks 0..j-1 fit in [0, i); bwd[j][i]: blocks
// j..k-1 fit in [i, L). Prefix sums make the range checks O(1).
// Scratch arrays in `bufs` are reused across calls.
function solveLine(line: Int8Array, clue: number[], out: Int8Array, work: Work, bufs: Bufs): boolean {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = bufs;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
  const W1 = L + 1;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  canEmpty.fill(0, 0, L);
  fillMark.fill(0, 0, L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  work.n++;
  if (work.n > work.limit) work.out = true;
  return true;
}

// Line solving to a fixpoint on `grid` (changed in place), from the dirty
// lines given (all of them by default). Returns 'solved' | 'stuck' |
// 'contradiction'. `bufs.changed` lists every cell this call set.
function lineSolve(pz: Puzzle, grid: Int8Array, work: Work, dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null, bufs: Bufs): string {
  const { w: W, h: H, rows, cols } = pz;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const { rowBuf, rowOut, colBuf, colOut } = bufs;
  bufs.changed.length = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (work.out) return 'stuck';
      if (!solveLine(rowBuf, rows[y]!, rowOut, work, bufs)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          bufs.changed.push(y * W + x);
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (work.out) return 'stuck';
      if (!solveLine(colBuf, cols[x]!, colOut, work, bufs)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          bufs.changed.push(y * W + x);
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(pz, grid) ? 'solved' : 'contradiction';
}

function lineClue(cells: Int8Array | number[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(pz: Puzzle, grid: Int8Array): boolean {
  const { w: W, h: H, rows, cols } = pz;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

// Line solving with one cell set, on a reusable scratch grid: the scratch
// grid, its status, and the cells the trial's cascade set.
function trial(pz: Puzzle, grid: Int8Array, cell: number, value: number, work: Work, bufs: Bufs, scratch: Int8Array): { grid: Int8Array; status: string; changed: number[] } {
  scratch.set(grid);
  scratch[cell] = value;
  const dr = new Uint8Array(pz.h);
  const dc = new Uint8Array(pz.w);
  dr[Math.floor(cell / pz.w)] = 1;
  dc[cell % pz.w] = 1;
  const status = lineSolve(pz, scratch, work, dr, dc, bufs);
  return { grid: scratch, status, changed: bufs.changed.slice() };
}

// Probing on `grid` (changed in place): line solving, then each unknown cell
// tried filled and empty; a value that contradicts is ruled out, the cells
// both trials agree on are set, repeating until a full pass moves nothing.
// Each pass probes only the PROBE_CELLS most constrained unknown cells
// (those on the lines with the fewest unknown cells), so a pass that cannot
// move anything stays cheap and the search keeps its budget.
const PROBE_CELLS = 600;
function probe(pz: Puzzle, grid: Int8Array, work: Work, bufs: Bufs): string {
  let r = lineSolve(pz, grid, work, null, null, bufs);
  if (r !== 'stuck' || work.out) return r;
  for (let moved = true; moved;) {
    moved = false;
    // Order lines by fewest unknown cells, collect their unknown cells.
    const { w: W, h: H } = pz;
    const lineIds: number[] = [];
    for (let id = 0; id < H + W; id++) lineIds.push(id);
    lineIds.sort((a, b) => lineUnknownCount(grid, pz, a) - lineUnknownCount(grid, pz, b));
    const cells: number[] = [];
    for (const id of lineIds) {
      if (cells.length >= PROBE_CELLS) break;
      if (id < H) {
        for (let c = 0; c < W && cells.length < PROBE_CELLS; c++) {
          if (grid[id * W + c] === UNKNOWN) cells.push(id * W + c);
        }
      } else {
        const cc = id - H;
        for (let rr = 0; rr < H && cells.length < PROBE_CELLS; rr++) {
          if (grid[rr * W + cc] === UNKNOWN) cells.push(rr * W + cc);
        }
      }
    }
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.out) return 'stuck';
      const a = trial(pz, grid, cell, FILLED, work, bufs, bufs.scratchA);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(pz, grid, cell, EMPTY, work, bufs, bufs.scratchB);
      if (work.out) return 'stuck';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (const i of a.changed) {
          if (grid[i] === UNKNOWN && b.grid[i] !== UNKNOWN && b.grid[i] === a.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(pz, grid, work, null, null, bufs);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Per-cell probability of being filled, over all placements of the line
// consistent with known cells (placement counts, capped). Used to pick the
// most decisive branch cell and to try its majority value first.
function lineCellProbs(clue: number[], known: Int8Array, bufs: Bufs): Float64Array {
  const n = known.length;
  const k = clue.length;
  const stride = k + 1;
  const CAP = 1000000;
  const f = bufs.fCount;
  const b = bufs.bCount;
  f.fill(0, 0, (n + 1) * stride * 2);
  f[0] = 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      for (let t = 0; t < 2; t++) {
        const cur = f[(i * stride + j) * 2 + t]!;
        if (cur === 0) continue;
        if (known[i] !== FILLED) {
          const idx = ((i + 1) * stride + j) * 2;
          const s = f[idx]! + cur;
          f[idx] = s > CAP ? CAP : s;
        }
        if (t === 0 && j < k) {
          const L = clue[j]!;
          if (i + L <= n) {
            let ok = true;
            for (let c = i; c < i + L; c++) if (known[c] === EMPTY) { ok = false; break; }
            if (ok) {
              const idx = ((i + L) * stride + j + 1) * 2 + 1;
              const s = f[idx]! + cur;
              f[idx] = s > CAP ? CAP : s;
            }
          }
        }
      }
    }
  }
  b.fill(0, 0, (n + 1) * stride * 2);
  b[(n * stride + k) * 2] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      if (known[i] !== FILLED) {
        const s = b[((i + 1) * stride + j) * 2]! + b[((i + 1) * stride + j) * 2 + 1]!;
        b[(i * stride + j) * 2] = s > CAP ? CAP : s;
      }
      if (j < k) {
        const L = clue[j]!;
        if (i + L <= n) {
          let ok = true;
          for (let c = i; c < i + L; c++) if (known[c] === EMPTY) { ok = false; break; }
          if (ok) {
            if (i + L === n) {
              if (j + 1 === k) b[(i * stride + j) * 2 + 1] = 1;
            } else {
              b[(i * stride + j) * 2 + 1] = b[((i + L) * stride + j + 1) * 2]!;
            }
          }
        }
      }
    }
  }
  const probs = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    let emptyCnt = 0;
    let filledCnt = 0;
    if (known[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        const pre = f[(c * stride + j) * 2]! + f[(c * stride + j) * 2 + 1]!;
        const suf = b[((c + 1) * stride + j) * 2]! + b[((c + 1) * stride + j) * 2 + 1]!;
        emptyCnt += pre * suf;
        if (emptyCnt > CAP) { emptyCnt = CAP; break; }
      }
    }
    if (known[c] !== EMPTY) {
      for (let j = 0; j < k; j++) {
        const L = clue[j]!;
        for (let s = c - L + 1; s <= c; s++) {
          if (s < 0 || s + L > n) continue;
          if (!f[(s * stride + j) * 2]) continue;
          let ok = true;
          for (let cc = s; cc < s + L; cc++) if (known[cc] === EMPTY) { ok = false; break; }
          if (!ok) continue;
          const e = s + L;
          const suf = e === n ? (j + 1 === k ? 1 : 0) : b[(e * stride + j + 1) * 2]!;
          filledCnt += f[(s * stride + j) * 2]! * suf;
          if (filledCnt > CAP) { filledCnt = CAP; break; }
        }
        if (filledCnt > CAP) break;
      }
    }
    const total = emptyCnt + filledCnt;
    probs[c] = total > 0 ? filledCnt / total : 0.5;
  }
  return probs;
}

function lineUnknownCount(grid: Int8Array, pz: Puzzle, id: number): number {
  const { w, h } = pz;
  let cnt = 0;
  if (id < h) {
    for (let c = 0; c < w; c++) if (grid[id * w + c] === UNKNOWN) cnt++;
  } else {
    const c = id - h;
    for (let r = 0; r < h; r++) if (grid[r * w + c] === UNKNOWN) cnt++;
  }
  return cnt;
}

function lineKnown(grid: Int8Array, pz: Puzzle, id: number): Int8Array {
  const { w, h } = pz;
  if (id < h) {
    const known = new Int8Array(w);
    for (let c = 0; c < w; c++) known[c] = grid[id * w + c]!;
    return known;
  }
  const known = new Int8Array(h);
  const c = id - h;
  for (let r = 0; r < h; r++) known[r] = grid[r * w + c]!;
  return known;
}

// Depth-first search for one solution. The root node is settled by probing;
// deeper nodes by line solving from the branched cell's row and column only,
// so each node is cheap and the tree can be explored deeply.
function search(pz: Puzzle, grid: Int8Array, work: Work, bufs: Bufs, depth: number, dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null): boolean {
  if (work.out) return false;
  work.nodes++;
  const status = depth === 0
    ? probe(pz, grid, work, bufs)
    : lineSolve(pz, grid, work, dirtyRows, dirtyCols, bufs);
  if (work.out || status === 'contradiction') return false;
  if (status === 'solved') return true;
  // Branch on the most decisive unknown cell of the most constrained line
  // (fewest unknown cells), trying its majority value first.
  const { w, h } = pz;
  let bestId = -1;
  let bestUnknown = Infinity;
  for (let id = 0; id < h + w; id++) {
    const u = lineUnknownCount(grid, pz, id);
    if (u > 0 && u < bestUnknown) { bestUnknown = u; bestId = id; }
  }
  if (bestId === -1) return false;
  const clue = bestId < h ? pz.rows[bestId]! : pz.cols[bestId - h]!;
  const known = lineKnown(grid, pz, bestId);
  const probs = lineCellProbs(clue, known, bufs);
  let cell = -1;
  let cellProb = 0.5;
  let bestDecisive = -1;
  for (let i = 0; i < known.length; i++) {
    if (known[i] !== UNKNOWN) continue;
    const d = Math.abs(probs[i]! - 0.5);
    if (d > bestDecisive) {
      bestDecisive = d;
      cellProb = probs[i]!;
      cell = bestId < h ? bestId * w + i : i * w + (bestId - h);
    }
  }
  if (cell < 0) return false;
  const order = cellProb >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  const cr = Math.floor(cell / w);
  const cc = cell % w;
  for (const v of order) {
    const g = grid.slice();
    g[cell] = v;
    const dr = new Uint8Array(h);
    const dc = new Uint8Array(w);
    dr[cr] = 1;
    dc[cc] = 1;
    if (search(pz, g, work, bufs, depth + 1, dr, dc)) {
      grid.set(g);
      return true;
    }
    if (work.out) return false;
  }
  return false;
}

// --- Simulated annealing fallback ---

// Deterministic PRNG (xorshift32). Never Math.random: two runs must agree.
function xorshift(seed: number): () => number {
  let s = seed >>> 0;
  if (s === 0) s = 1;
  return () => {
    s ^= (s << 13) >>> 0;
    s ^= s >>> 17;
    s ^= (s << 5) >>> 0;
    s >>>= 0;
    return s / 4294967296;
  };
}

const tmpBlocks: number[] = [];
const edp0 = new Int32Array(128);
const edp1 = new Int32Array(128);

// Cost of one line (row idx if isRow, else column idx) against its clue:
// the block-sequence edit distance between the line's actual block lengths
// and the clue (insert/delete a block costs its length, substitute costs
// the length difference). 0 exactly when the line satisfies its clue.
function lineCostScan(grid: Int8Array, pz: Puzzle, isRow: boolean, idx: number): number {
  const n = isRow ? pz.w : pz.h;
  const clue = isRow ? pz.rows[idx]! : pz.cols[idx]!;
  tmpBlocks.length = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    const v = isRow ? grid[idx * pz.w + i]! : grid[i * pz.w + idx]!;
    if (v === FILLED) run++;
    else if (run > 0) { tmpBlocks.push(run); run = 0; }
  }
  if (run > 0) tmpBlocks.push(run);
  const m = tmpBlocks.length;
  const k = clue.length;
  let prev = edp0;
  let curr = edp1;
  let s = 0;
  for (let j = 0; j <= k; j++) { prev[j] = s; s += clue[j]!; }
  for (let i = 1; i <= m; i++) {
    curr[0] = prev[0]! + tmpBlocks[i - 1]!;
    for (let j = 1; j <= k; j++) {
      const del = prev[j]! + tmpBlocks[i - 1]!;
      const ins = curr[j - 1]! + clue[j - 1]!;
      const sub = prev[j - 1]! + Math.abs(tmpBlocks[i - 1]! - clue[j - 1]!);
      let best = del < ins ? del : ins;
      if (sub < best) best = sub;
      curr[j] = best;
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[k]!;
}

// One random placement of a row consistent with its clue: distribute the
// slack over the k+1 gaps (seeded RNG).
function randomRowPlacement(clue: number[], n: number, rnd: () => number): Int8Array {
  const out = new Int8Array(n);
  const k = clue.length;
  if (k === 0) return out;
  let sum = 0;
  for (const b of clue) sum += b;
  const slack = n - sum - (k - 1);
  const cuts: number[] = [];
  for (let i = 0; i < k; i++) cuts.push(Math.floor(rnd() * (slack + 1)));
  cuts.sort((a, b) => a - b);
  let pos = 0;
  let prev = 0;
  for (let j = 0; j < k; j++) {
    pos += cuts[j]! - prev;
    prev = cuts[j]!;
    for (let t = 0; t < clue[j]!; t++) out[pos++] = FILLED;
    if (j < k - 1) pos += 1;
  }
  return out;
}

// Deterministic seed from the puzzle's clues.
function puzzleSeed(pz: Puzzle): number {
  let s = 2166136261;
  const mix = (v: number): void => {
    s ^= v & 0xff;
    s = Math.imul(s, 16777619) >>> 0;
    s ^= (v >> 8) & 0xff;
    s = Math.imul(s, 16777619) >>> 0;
  };
  mix(pz.w);
  mix(pz.h);
  for (const clue of [...pz.rows, ...pz.cols]) for (const b of clue) mix(b);
  return s >>> 0;
}

const runS: number[] = [];
const runE: number[] = [];
const chCols: number[] = [];
const chCosts: number[] = [];
const oldRowBuf = new Int8Array(256);

// Simulated annealing over block-shift moves: rows stay valid by
// construction (a block slides one cell left/right), so the energy is the
// columns' block-sequence edit distance only. Occasional whole-row
// resampling acts as a jump move. Returns a solved grid, or null.
function anneal(pz: Puzzle, moveBudget: number): Int8Array | null {
  const { w: W, h: H } = pz;
  const rnd = xorshift(puzzleSeed(pz));
  const grid = new Int8Array(W * H);
  for (let r = 0; r < H; r++) {
    const p = randomRowPlacement(pz.rows[r]!, W, rnd);
    for (let c = 0; c < W; c++) grid[r * W + c] = p[c]!;
  }
  const colCost = new Int32Array(W);
  let energy = 0;
  for (let c = 0; c < W; c++) { colCost[c] = lineCostScan(grid, pz, false, c); energy += colCost[c]!; }
  if (energy === 0) return grid;
  const best = new Int8Array(W * H);
  best.set(grid);
  let bestEnergy = energy;
  const STALL = 150000;
  const HEAT = 200000;
  const T0 = 2.5;
  const TMIN = 0.02;
  let heatStart = 0;
  let sinceImprove = 0;
  let reheats = 0;
  for (let move = 0; move < moveBudget; move++) {
    if (energy === 0) return grid;
    const heatPos = move - heatStart;
    const frac = heatPos >= HEAT ? 1 : heatPos / HEAT;
    const temp = T0 * (1 - frac) * (1 - frac) + TMIN;
    if (rnd() < 0.05) {
      // Jump move: resample a whole row's placement.
      const r = Math.floor(rnd() * H);
      const np = randomRowPlacement(pz.rows[r]!, W, rnd);
      oldRowBuf.set(grid.subarray(r * W, (r + 1) * W));
      chCols.length = 0;
      chCosts.length = 0;
      let oldSum = 0;
      let newSum = 0;
      for (let c = 0; c < W; c++) {
        if (oldRowBuf[c] === np[c]) continue;
        grid[r * W + c] = np[c]!;
        chCols.push(c);
        oldSum += colCost[c]!;
      }
      if (chCols.length === 0) continue;
      for (const c of chCols) {
        const nc = lineCostScan(grid, pz, false, c);
        chCosts.push(nc);
        newSum += nc;
      }
      const dE = newSum - oldSum;
      if (dE <= 0 || rnd() < Math.exp(-dE / temp)) {
        for (let i = 0; i < chCols.length; i++) colCost[chCols[i]!] = chCosts[i]!;
        energy += dE;
        if (energy < bestEnergy) { bestEnergy = energy; best.set(grid); sinceImprove = 0; }
        else sinceImprove++;
      } else {
        for (let c = 0; c < W; c++) grid[r * W + c] = oldRowBuf[c]!;
        sinceImprove++;
      }
    } else {
      // Block-shift move: slide one block of a random row by one cell.
      const r = Math.floor(rnd() * H);
      runS.length = 0;
      runE.length = 0;
      let s = -1;
      for (let c = 0; c < W; c++) {
        if (grid[r * W + c] === FILLED) {
          if (s < 0) s = c;
        } else if (s >= 0) {
          runS.push(s);
          runE.push(c - 1);
          s = -1;
        }
      }
      if (s >= 0) { runS.push(s); runE.push(W - 1); }
      if (runS.length === 0) continue;
      const j = Math.floor(rnd() * runS.length);
      const bs = runS[j]!;
      const be = runE[j]!;
      const dir = rnd() < 0.5 ? -1 : 1;
      let cA = -1;
      let cB = -1;
      if (dir === 1) {
        if (be + 1 >= W) continue;
        if (be + 2 < W && grid[r * W + be + 2] === FILLED) continue;
        cA = bs;
        cB = be + 1;
      } else {
        if (bs - 1 < 0) continue;
        if (bs - 2 >= 0 && grid[r * W + bs - 2] === FILLED) continue;
        cA = be;
        cB = bs - 1;
      }
      grid[r * W + cA] = EMPTY;
      grid[r * W + cB] = FILLED;
      const newA = lineCostScan(grid, pz, false, cA);
      const newB = lineCostScan(grid, pz, false, cB);
      const dE = (newA + newB) - (colCost[cA]! + colCost[cB]!);
      if (dE <= 0 || rnd() < Math.exp(-dE / temp)) {
        colCost[cA] = newA;
        colCost[cB] = newB;
        energy += dE;
        if (energy < bestEnergy) { bestEnergy = energy; best.set(grid); sinceImprove = 0; }
        else sinceImprove++;
      } else {
        grid[r * W + cA] = FILLED;
        grid[r * W + cB] = EMPTY;
        sinceImprove++;
      }
    }
    if (sinceImprove > STALL) {
      if (reheats >= 5) break;
      reheats++;
      grid.set(best);
      energy = bestEnergy;
      for (let c = 0; c < W; c++) colCost[c] = lineCostScan(grid, pz, false, c);
      heatStart = move + 1;
      sinceImprove = 0;
    }
  }
  if (energy === 0) return grid;
  if (bestEnergy === 0) return best;
  if (process.env.NONO_DEBUG) console.error('DEBUG anneal bestEnergy=' + bestEnergy + ' finalEnergy=' + energy);
  return null;
}

function solvePuzzle(pz: Puzzle, work: Work, annealMoves: number): Int8Array {
  const grid = new Int8Array(pz.w * pz.h).fill(UNKNOWN);
  const bufs = makeBufs(pz);
  const ok = search(pz, grid, work, bufs, 0, null, null);
  if (process.env.NONO_DEBUG) {
    let unk = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
    console.error('DEBUG exact work=' + work.n + ' nodes=' + work.nodes + ' ok=' + ok + ' unknownLeft=' + unk);
  }
  if (ok) return grid;
  const solved = anneal(pz, annealMoves);
  if (solved !== null && verify(pz, solved)) {
    if (process.env.NONO_DEBUG) console.error('DEBUG anneal solved');
    return solved;
  }
  if (process.env.NONO_DEBUG) console.error('DEBUG anneal failed');
  // Neither phase solved it (a solution is guaranteed to exist): answer
  // with the partial grid, unknowns empty, so the run still writes a
  // well-formed file for every instance instead of timing out.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const totalWork = { n: 0, limit: WORK_TOTAL, out: false };
let annealUsed = 0;
for (const id of readdirSync(I).sort()) {
  const pz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const remaining = WORK_TOTAL - totalWork.n;
  const work: Work = { n: 0, limit: Math.min(WORK_PER_PUZZLE, Math.max(1, remaining)), out: false, nodes: 0 };
  const movesLeft = ANNEAL_MOVES_TOTAL - annealUsed;
  const moves = Math.min(ANNEAL_MOVES_PER_PUZZLE, Math.max(0, movesLeft));
  const grid = solvePuzzle(pz, work, moves);
  totalWork.n += work.n;
  annealUsed += moves;
  if (totalWork.n >= WORK_TOTAL) totalWork.out = true;
  const rows: string[] = [];
  for (let r = 0; r < pz.h; r++) {
    let line = '';
    for (let c = 0; c < pz.w; c++) line += grid[r * pz.w + c] === FILLED ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
