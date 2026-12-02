// Nonogram solver (v2 entry).
//
// Two-phase design. Primary: a belief-propagation + line-branching DFS
// solver (ported from a dev prototype): exact line DP to a fixpoint, BP
// decimation of cells with belief >= 0.999, then a DFS that branches on the
// line with the fewest placements, trying placements in BP order and
// extracting forced cells from the survivors. Secondary (fallback): the v1
// solver's approach — line solving + probing + cell DFS, then deterministic
// simulated annealing — run with small budgets when the primary aborts.
// Every puzzle always gets a well-formed answer file.
//
// Stall guard (measured, not guessed): on the puzzles the primary cannot
// solve, BP decimation leaves ~3000-3900 of ~4500 cells unknown after two
// rounds, while every solvable large puzzle tested leaves at most 971
// unknown after two rounds and at most 894 at DFS entry. So the primary
// aborts to the fallback when more than 2000 cells are still unknown after
// two decimation rounds, or at DFS entry. A per-puzzle work budget
// (line solves + BP marginals + placement counts) and a node cap back it up.
// Deterministic throughout: fixed iteration order, a seeded PRNG (never
// Math.random), no wall clock. Work is budgeted in counts, never in time,
// so two runs agree.
// Node 22, stdlib only. Input /input/<id>/puzzle.txt, output
// /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Prototype cell encoding (kept separate from v1's): 0 unknown, 1 filled,
// 2 empty. The output writer only tests `=== 1`, so both encodings share it.
const P_UNKNOWN = 0;
const P_FILLED = 1;
const P_EMPTY = 2;

// Primary solver budgets (stall guard).
const PROTO_WORK_PER_PUZZLE = 1500000;
const PROTO_MAX_NODES = 1500;
const PROTO_PLACE_CAP = 8;
const PROTO_UNKNOWN_LIMIT = 2000;
const PROTO_SWEEPS = 60;
const PROTO_DAMP = 0.5;
const PROTO_REFRESH = 10;

// Fallback (v1 approach) budgets, deliberately small: on the puzzles the
// primary aborts on, v1's exact phase and annealing have never solved one,
// so the fallback is a cheap second chance, not a second full run.
const FB_WORK_PER_PUZZLE = 25000;
const FB_WORK_TOTAL = 200000;
const FB_ANNEAL_PER_PUZZLE = 100000;
const FB_ANNEAL_TOTAL = 400000;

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

// --- Simulated annealing fallback (v1 approach) ---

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
  return null;
}

function solvePuzzleFallback(pz: Puzzle, work: Work, annealMoves: number): Int8Array {
  const grid = new Int8Array(pz.w * pz.h).fill(UNKNOWN);
  const bufs = makeBufs(pz);
  const ok = search(pz, grid, work, bufs, 0, null, null);
  if (ok) return grid;
  const solved = anneal(pz, annealMoves);
  if (solved !== null && verify(pz, solved)) return solved;
  // Neither phase solved it (a solution is guaranteed to exist): answer
  // with the partial grid, unknowns empty, so the run still writes a
  // well-formed file for every instance instead of timing out.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

// --- Primary solver: prototype core (ported faithfully) ---
// Cell encoding here: 0 unknown, 1 filled, 2 empty.

// Exact DP line solver. Returns the cells every consistent placement
// agrees on (as [index, 1|2] pairs), or contradiction when none fits.
function protoSolveLine(clues: number[], cells: Int8Array, n: number): { contradiction: boolean; forced: Array<[number, number]> } {
  const k = clues.length;
  const W_ = k + 1;
  const F = new Uint8Array((n + 1) * W_);
  const B = new Uint8Array((n + 1) * W_);
  const prefE = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i]! + (cells[i] === 2 ? 1 : 0);
  const blockFits = (s: number, len: number): boolean => prefE[s + len]! - prefE[s]! === 0;
  F[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      if (!F[pos * W_ + b]) continue;
      if (pos < n && cells[pos] !== 1) F[(pos + 1) * W_ + b] = 1;
      if (b < k) {
        const len = clues[b]!;
        if (pos + len <= n && blockFits(pos, len)) {
          if (pos + len === n) F[n * W_ + (b + 1)] = 1;
          else if (cells[pos + len] !== 1) F[(pos + len + 1) * W_ + (b + 1)] = 1;
        }
      }
    }
  }
  if (!F[n * W_ + k]) return { contradiction: true, forced: [] };
  B[n * W_ + k] = 1;
  for (let pos = n; pos >= 0; pos--) {
    for (let b = k; b >= 0; b--) {
      if (!B[pos * W_ + b]) continue;
      if (pos > 0 && cells[pos - 1] !== 1) B[(pos - 1) * W_ + b] = 1;
      if (b > 0) {
        const len = clues[b - 1]!;
        if (pos === n) {
          const s1 = n - len;
          if (s1 >= 0 && blockFits(s1, len)) B[s1 * W_ + (b - 1)] = 1;
          const s2 = n - len - 1;
          if (s2 >= 0 && cells[n - 1] !== 1 && blockFits(s2, len)) B[s2 * W_ + (b - 1)] = 1;
        } else {
          const s = pos - len - 1;
          if (s >= 0 && cells[pos - 1] !== 1 && blockFits(s, len)) B[s * W_ + (b - 1)] = 1;
        }
      }
    }
  }
  const forced: Array<[number, number]> = [];
  for (let i = 0; i < n; i++) {
    if (cells[i] !== 0) continue;
    let canEmpty = false, canFill = false;
    for (let b = 0; b <= k && !(canEmpty && canFill); b++) {
      if (F[i * W_ + b] && B[(i + 1) * W_ + b]) canEmpty = true;
      if (b < k) {
        const len = clues[b]!;
        const s = i - len;
        if (s >= 0 && F[s * W_ + b] && blockFits(s, len) && B[(i + 1) * W_ + (b + 1)]) canEmpty = true;
      }
      if (b < k) {
        const len = clues[b]!;
        const sMin = Math.max(0, i - len + 1);
        const sMax = Math.min(i, n - len);
        for (let s = sMin; s <= sMax; s++) {
          if (!F[s * W_ + b] || !blockFits(s, len)) continue;
          const np = s + len === n ? n : s + len + 1;
          if (s + len < n && cells[s + len] === 1) continue;
          if (B[np * W_ + (b + 1)]) { canFill = true; break; }
        }
      }
    }
    if (!canEmpty && !canFill) return { contradiction: true, forced: [] };
    if (canFill && !canEmpty) forced.push([i, 1]);
    else if (canEmpty && !canFill) forced.push([i, 2]);
  }
  return { contradiction: false, forced };
}

// Weighted forward-backward: per-cell probability of being filled, given
// fixed cells and priors. Null when no placement fits the fixed cells.
function protoLineMarginals(clues: number[], fixed: Int8Array, priors: Float64Array, n: number): Float64Array | null {
  const k = clues.length;
  const W_ = k + 1;
  const A = new Float64Array((n + 1) * W_);
  const B = new Float64Array((n + 1) * W_);
  const wF = new Float64Array(n), wE = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (fixed[i] === 1) { wF[i] = 1; wE[i] = 0; }
    else if (fixed[i] === 2) { wF[i] = 0; wE[i] = 1; }
    else { let p = priors[i]!; if (p < 0.01) p = 0.01; if (p > 0.99) p = 0.99; wF[i] = p; wE[i] = 1 - p; }
  }
  const blockW = (s: number, len: number): number => { let w = 1; for (let j = s; j < s + len; j++) { w *= wF[j]!; if (w === 0) break; } return w; };
  A[0] = 1;
  for (let pos = 0; pos <= n; pos++) for (let b = 0; b <= k; b++) {
    const a = A[pos * W_ + b]!; if (a === 0) continue;
    if (pos < n && wE[pos]! > 0) A[(pos + 1) * W_ + b] += a * wE[pos]!;
    if (b < k) {
      const len = clues[b]!;
      if (pos + len <= n) {
        const w = blockW(pos, len);
        if (w > 0) {
          if (pos + len === n) A[n * W_ + b + 1] += a * w;
          else if (wE[pos + len]! > 0) A[(pos + len + 1) * W_ + b + 1] += a * w * wE[pos + len]!;
        }
      }
    }
  }
  const Z = A[n * W_ + k]!;
  if (Z === 0) return null;
  B[n * W_ + k] = 1;
  for (let pos = n; pos >= 0; pos--) for (let b = k; b >= 0; b--) {
    const bv = B[pos * W_ + b]!; if (bv === 0) continue;
    if (pos > 0 && wE[pos - 1]! > 0) B[(pos - 1) * W_ + b] += bv * wE[pos - 1]!;
    if (b > 0) {
      const len = clues[b - 1]!;
      if (pos === n) {
        const s1 = n - len;
        if (s1 >= 0) { const w = blockW(s1, len); if (w > 0) B[s1 * W_ + b - 1] += bv * w; }
        const s2 = n - len - 1;
        if (s2 >= 0 && wE[n - 1]! > 0) { const w = blockW(s2, len); if (w > 0) B[s2 * W_ + b - 1] += bv * w * wE[n - 1]!; }
      } else {
        const s = pos - len - 1;
        if (s >= 0 && wE[pos - 1]! > 0) { const w = blockW(s, len); if (w > 0) B[s * W_ + b - 1] += bv * w * wE[pos - 1]!; }
      }
    }
  }
  const marg = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (fixed[i] !== 0) { marg[i] = fixed[i] === 1 ? 1 : 0; continue; }
    let s = 0;
    for (let b = 0; b < k; b++) {
      const len = clues[b]!;
      const sMin = Math.max(0, i - len + 1), sMax = Math.min(i, n - len);
      for (let st = sMin; st <= sMax; st++) {
        const a = A[st * W_ + b]!; if (a === 0) continue;
        const w = blockW(st, len); if (w === 0) continue;
        const np = st + len === n ? n : st + len + 1;
        if (st + len < n && wE[st + len] === 0) continue;
        const bv = B[np * W_ + b + 1]!; if (bv === 0) continue;
        s += a * w * (st + len === n ? 1 : wE[st + len]!) * bv;
      }
    }
    marg[i] = Math.min(1, Math.max(0, s / Z));
  }
  return marg;
}

// Count placements consistent with fixed cells, capped at cap (early exit).
function protoCountPlacements(clues: number[], cells: Int8Array, n: number, cap: number): number {
  const k = clues.length;
  const W_ = k + 1;
  const F = new Float64Array((n + 1) * W_);
  F[0] = 1;
  for (let pos = 0; pos <= n; pos++) for (let b = 0; b <= k; b++) {
    const a = F[pos * W_ + b]!; if (a === 0) continue;
    if (pos < n && cells[pos] !== 1) F[(pos + 1) * W_ + b] = Math.min(cap, F[(pos + 1) * W_ + b]! + a);
    if (b < k) {
      const len = clues[b]!;
      if (pos + len <= n) {
        let ok = true;
        for (let i = pos; i < pos + len; i++) if (cells[i] === 2) { ok = false; break; }
        if (ok) {
          if (pos + len === n) F[n * W_ + b + 1] = Math.min(cap, F[n * W_ + b + 1]! + a);
          else if (cells[pos + len] !== 1) F[(pos + len + 1) * W_ + b + 1] = Math.min(cap, F[(pos + len + 1) * W_ + b + 1]! + a);
        }
      }
    }
  }
  return Math.min(cap, F[n * W_ + k]!);
}

// Enumerate placements consistent with fixed cells, up to cap of them.
function protoEnumeratePlacements(clues: number[], cells: Int8Array, n: number, cap: number): Int8Array[] {
  const res: Int8Array[] = [];
  const cur = new Int8Array(n);
  function rec(pos: number, b: number): void {
    if (res.length >= cap) return;
    if (b === clues.length) {
      for (let i = pos; i < n; i++) { if (cells[i] === 1) return; cur[i] = 2; }
      res.push(cur.slice());
      return;
    }
    if (pos < n && cells[pos] !== 1) { cur[pos] = 2; rec(pos + 1, b); }
    const len = clues[b]!;
    if (pos + len <= n) {
      let ok = true;
      for (let i = pos; i < pos + len; i++) if (cells[i] === 2) { ok = false; break; }
      if (ok && (pos + len === n || cells[pos + len] !== 1)) {
        for (let i = pos; i < pos + len; i++) cur[i] = 1;
        const np = pos + len === n ? n : pos + len + 1;
        if (pos + len < n) cur[pos + len] = 2;
        rec(np, b + 1);
      }
    }
  }
  rec(0, 0);
  return res;
}

function protoLineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function protoVerifyGrid(pz: Puzzle, grid: Int8Array): boolean {
  const { w: W, h: H, rows, cols } = pz;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(protoLineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(protoLineClue(col), cols[x]!)) return false;
  }
  return true;
}

// --- Primary solver: prototype port (BP + line-branching DFS) ---

class BudgetAbort extends Error {
  constructor() { super('budget'); }
}

interface ProtoMsgs {
  R2C: Float64Array;
  C2R: Float64Array;
}

interface ProtoResult {
  status: string;
  nodes: number;
  rounds: number;
  unknown?: number;
}

class ProtoSolver {
  pz: Puzzle;
  W: number;
  H: number;
  grid: Int8Array;
  nodes: number;
  maxNodes: number;
  sweeps: number;
  damp: number;
  refresh: number;
  work: number;
  workLimit: number;
  B: Float64Array | null;
  msgs: ProtoMsgs | null;

  constructor(pz: Puzzle) {
    this.pz = pz;
    this.W = pz.w;
    this.H = pz.h;
    this.grid = new Int8Array(pz.w * pz.h);
    this.nodes = 0;
    this.maxNodes = PROTO_MAX_NODES;
    this.sweeps = PROTO_SWEEPS;
    this.damp = PROTO_DAMP;
    this.refresh = PROTO_REFRESH;
    this.work = 0;
    this.workLimit = PROTO_WORK_PER_PUZZLE;
    this.B = null;
    this.msgs = null;
  }

  propagate(): string {
    const W = this.W; const H = this.H; const { rows, cols } = this.pz;
    const grid = this.grid;
    const rowBuf = new Int8Array(W), colBuf = new Int8Array(H);
    const qr: number[] = [...Array(H).keys()], qc: number[] = [...Array(W).keys()];
    const inR = new Uint8Array(H).fill(1), inC = new Uint8Array(W).fill(1);
    while (qr.length || qc.length) {
      while (qr.length) {
        const r = qr.pop()!;
        inR[r] = 0;
        for (let i = 0; i < W; i++) rowBuf[i] = grid[r * W + i]!;
        this.work++;
        const res = protoSolveLine(rows[r]!, rowBuf, W);
        if (res.contradiction) return 'contradiction';
        for (const [i, v] of res.forced) {
          const g = r * W + i;
          if (grid[g] === 0) { grid[g] = v; if (!inC[i]) { inC[i] = 1; qc.push(i); } }
        }
      }
      while (qc.length) {
        const c = qc.pop()!;
        inC[c] = 0;
        for (let i = 0; i < H; i++) colBuf[i] = grid[i * W + c]!;
        this.work++;
        const res = protoSolveLine(cols[c]!, colBuf, H);
        if (res.contradiction) return 'contradiction';
        for (const [i, v] of res.forced) {
          const g = i * W + c;
          if (grid[g] === 0) { grid[g] = v; if (!inR[i]) { inR[i] = 1; qr.push(i); } }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return 'stuck';
    return protoVerifyGrid(this.pz, grid) ? 'solved' : 'contradiction';
  }

  countUnknown(): number {
    let u = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === 0) u++;
    return u;
  }

  runBP(maxSweeps: number, damp: number, initMsgs: ProtoMsgs | null): { B: Float64Array; msgs: ProtoMsgs } | null {
    const W = this.W; const H = this.H; const { rows, cols } = this.pz;
    const N = W * H, grid = this.grid;
    let R2C = initMsgs ? initMsgs.R2C.slice() : new Float64Array(N).fill(0.5);
    let C2R = initMsgs ? initMsgs.C2R.slice() : new Float64Array(N).fill(0.5);
    const clamp = (x: number, lo = 1e-4, hi = 1 - 1e-4): number => Math.min(hi, Math.max(lo, x));
    const divide = (marg: number, prior: number): number => {
      const m = clamp(marg, 1e-6, 1 - 1e-6), pr = clamp(prior, 1e-4, 1 - 1e-4);
      const o = (m / (1 - m)) / (pr / (1 - pr));
      return clamp(o / (1 + o));
    };
    const rowPri = new Float64Array(W), colPri = new Float64Array(H);
    const rowFix = new Int8Array(W), colFix = new Int8Array(H);
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      if (this.work > this.workLimit) throw new BudgetAbort();
      let maxChange = 0;
      const newR = new Float64Array(N), newC = new Float64Array(N);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { rowPri[x] = C2R[y * W + x]!; rowFix[x] = grid[y * W + x]!; }
        this.work++;
        const m = protoLineMarginals(rows[y]!, rowFix, rowPri, W);
        if (!m) return null;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          newR[i] = grid[i] !== 0 ? (grid[i] === 1 ? 1 : 0) : divide(m[x]!, C2R[i]!);
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { colPri[y] = R2C[y * W + x]!; colFix[y] = grid[y * W + x]!; }
        this.work++;
        const m = protoLineMarginals(cols[x]!, colFix, colPri, H);
        if (!m) return null;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          newC[i] = grid[i] !== 0 ? (grid[i] === 1 ? 1 : 0) : divide(m[y]!, R2C[i]!);
        }
      }
      for (let i = 0; i < N; i++) {
        if (grid[i] !== 0) { R2C[i] = grid[i] === 1 ? 1 : 0; C2R[i] = grid[i] === 1 ? 1 : 0; continue; }
        const r = damp * newR[i]! + (1 - damp) * R2C[i]!;
        const c = damp * newC[i]! + (1 - damp) * C2R[i]!;
        const d = Math.max(Math.abs(r - R2C[i]!), Math.abs(c - C2R[i]!));
        if (d > maxChange) maxChange = d;
        R2C[i] = r; C2R[i] = c;
      }
      if (maxChange < 5e-4) break;
    }
    const B = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      if (grid[i] !== 0) { B[i] = grid[i] === 1 ? 1 : 0; continue; }
      const o = (R2C[i]! / (1 - R2C[i]!)) * (C2R[i]! / (1 - C2R[i]!));
      B[i] = clamp(o / (1 + o), 1e-6, 1 - 1e-6);
    }
    return { B, msgs: { R2C, C2R } };
  }

  lineDFS(msgs: ProtoMsgs | null): boolean {
    if (this.work > this.workLimit) throw new BudgetAbort();
    const st = this.propagate();
    if (st === 'solved') return true;
    if (st === 'contradiction') return false;
    if (++this.nodes > this.maxNodes) throw new BudgetAbort();
    // Refresh beliefs with a warm-started BP run so placement ordering reflects
    // the decisions made on the path to this node.
    if (this.refresh > 0) {
      const r = this.runBP(this.refresh, 0.5, msgs || this.msgs);
      if (r) { this.B = r.B; msgs = r.msgs; }
    }
    const W = this.W; const H = this.H; const { rows, cols } = this.pz;
    const grid = this.grid;
    const buf = new Int8Array(Math.max(W, H));
    const cands: Array<[number, boolean, number]> = [];
    for (let y = 0; y < H; y++) {
      let u = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) u++;
      if (u > 0) cands.push([u, true, y]);
    }
    for (let x = 0; x < W; x++) {
      let u = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) u++;
      if (u > 0) cands.push([u, false, x]);
    }
    if (cands.length === 0) return false;
    cands.sort((a, b) => a[0] - b[0] || (a[1] === b[1] ? a[2] - b[2] : a[1] ? -1 : 1));
    let best: { isRow: boolean; idx: number; count: number; n: number; clues: number[] } | null = null;
    for (const [u, isRow, idx] of cands.slice(0, 8)) {
      const n = isRow ? W : H;
      const clues = isRow ? rows[idx]! : cols[idx]!;
      for (let i = 0; i < n; i++) buf[i] = isRow ? grid[idx * W + i]! : grid[i * W + idx]!;
      this.work++;
      const c = protoCountPlacements(clues, buf, n, 20001);
      if (c <= 1) continue;
      if (best === null || c < best.count) best = { isRow, idx, count: c, n, clues };
    }
    if (!best) return false;
    if (best.count > 20000) return false;
    for (let i = 0; i < best.n; i++) buf[i] = best.isRow ? grid[best.idx * W + i]! : grid[i * W + best.idx]!;
    const placements = protoEnumeratePlacements(best.clues, buf, best.n, 20000);
    this.work += placements.length;
    if (this.B) {
      const B = this.B;
      placements.sort((a, b) => {
        let la = 0, lb = 0;
        for (let j = 0; j < best.n; j++) {
          const g = best.isRow ? best.idx * W + j : j * W + best.idx;
          if (grid[g] !== 0) continue;
          const p = Math.min(0.999, Math.max(0.001, B[g]!));
          la += a[j] === 1 ? Math.log(p) : Math.log(1 - p);
          lb += b[j] === 1 ? Math.log(p) : Math.log(1 - p);
        }
        return lb - la;
      });
    }
    // Cap the placements tried per node: on the puzzles the search struggles
    // with, lines have very many placements and trying them all makes each
    // node cost a fortune; the correct placement is ranked first by BP on
    // every solvable puzzle tested, so the cap never binds there. When it
    // does bind, skip the forced-cell step (agreement over a subset is not
    // a proof) and just recurse on the survivors.
    const truncated = placements.length > PROTO_PLACE_CAP;
    if (truncated) placements.length = PROTO_PLACE_CAP;
    const save = grid.slice();
    const survivors: Int8Array[] = [];
    for (const pl of placements) {
      grid.set(save);
      for (let j = 0; j < best.n; j++) {
        const g = best.isRow ? best.idx * W + j : j * W + best.idx;
        if (grid[g] === 0) grid[g] = pl[j]!;
      }
      const s2 = this.propagate();
      if (s2 === 'solved') return true;
      if (s2 === 'contradiction') continue;
      survivors.push(pl);
    }
    grid.set(save);
    if (survivors.length === 0) return false;
    const forced: Array<[number, number]> = [];
    if (!truncated) {
      for (let j = 0; j < best.n; j++) {
        const g = best.isRow ? best.idx * W + j : j * W + best.idx;
        if (grid[g] !== 0) continue;
        const v = survivors[0]![j]!;
        let all = true;
        for (let s = 1; s < survivors.length; s++) if (survivors[s]![j] !== v) { all = false; break; }
        if (all) forced.push([g, v]);
      }
    }
    for (const [g, v] of forced) grid[g] = v;
    const s3 = this.propagate();
    if (s3 === 'solved') return true;
    if (s3 === 'contradiction') { grid.set(save); return false; }
    for (const pl of survivors) {
      grid.set(save);
      for (const [g, v] of forced) grid[g] = v;
      for (let j = 0; j < best.n; j++) {
        const g = best.isRow ? best.idx * W + j : j * W + best.idx;
        if (grid[g] === 0) grid[g] = pl[j]!;
      }
      if (this.lineDFS(msgs)) return true;
    }
    grid.set(save);
    return false;
  }

  solve(): ProtoResult {
    let status = this.propagate();
    if (status !== 'stuck') return { status, nodes: 0, rounds: 0 };
    let rounds = 0;
    while (true) {
      rounds++;
      const bpRes = this.runBP(this.sweeps, this.damp, null);
      if (!bpRes) return { status: 'contradiction', rounds, nodes: this.nodes };
      const B = bpRes.B;
      this.B = B; this.msgs = bpRes.msgs;
      const cands: Array<[number, number, number]> = [];
      for (let i = 0; i < B.length; i++) if (this.grid[i] === 0) cands.push([Math.max(B[i]!, 1 - B[i]!), i, B[i]! > 0.5 ? 1 : 2]);
      cands.sort((a, b) => b[0] - a[0]);
      const batch = cands.filter(c => c[0] >= 0.999);
      if (batch.length === 0) break;
      for (const [, i, v] of batch) this.grid[i] = v;
      status = this.propagate();
      if (status === 'contradiction') return { status, rounds, nodes: this.nodes };
      if (status === 'solved') return { status: 'solved', rounds, nodes: this.nodes };
      // Stall guard: after two decimation rounds a solvable puzzle has at
      // most ~1000 cells still unknown; a hopeless one still has ~4400.
      // Abort now rather than grinding a DFS that cannot finish.
      if (rounds >= 2 && this.countUnknown() > PROTO_UNKNOWN_LIMIT) throw new BudgetAbort();
      if (rounds > 40) return { status: 'stuck-rounds', rounds, nodes: this.nodes, unknown: this.countUnknown() };
    }
    if (this.countUnknown() > PROTO_UNKNOWN_LIMIT) throw new BudgetAbort();
    const ok = this.lineDFS(this.msgs);
    return { status: ok ? 'solved' : 'stuck-dfs', rounds, nodes: this.nodes, unknown: this.countUnknown() };
  }
}

// --- Main loop ---

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const fbTotalWork = { n: 0, limit: FB_WORK_TOTAL, out: false };
let fbAnnealUsed = 0;
for (const id of readdirSync(I).sort()) {
  const pz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  let grid: Int8Array | null = null;
  try {
    const proto = new ProtoSolver(pz);
    const res = proto.solve();
    if (res.status === 'solved' && protoVerifyGrid(pz, proto.grid)) grid = proto.grid;
  } catch {
    // Primary aborted (stall guard) or failed: fall through to the fallback.
  }
  if (grid === null) {
    const remaining = FB_WORK_TOTAL - fbTotalWork.n;
    const work: Work = { n: 0, limit: Math.min(FB_WORK_PER_PUZZLE, Math.max(1, remaining)), out: false, nodes: 0 };
    const movesLeft = FB_ANNEAL_TOTAL - fbAnnealUsed;
    const moves = Math.min(FB_ANNEAL_PER_PUZZLE, Math.max(0, movesLeft));
    grid = solvePuzzleFallback(pz, work, moves);
    fbTotalWork.n += work.n;
    fbAnnealUsed += moves;
    if (fbTotalWork.n >= FB_WORK_TOTAL) fbTotalWork.out = true;
  }
  const rows: string[] = [];
  for (let r = 0; r < pz.h; r++) {
    let line = '';
    for (let c = 0; c < pz.w; c++) line += grid[r * pz.w + c] === FILLED ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
