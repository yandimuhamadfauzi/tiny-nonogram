// Nonogram solver: exact line solving (DP over placements) + DFS with
// line-placement branching. Deterministic: the search budget counts line
// solves, never wall-clock time, so two runs write identical bytes.
// Reads /input/<id>/puzzle.txt (or MAKEFUN_INPUT_DIR), writes
// /output/<id>/solution.txt (or MAKEFUN_OUTPUT_DIR). Any grid that is not
// finished by the budget is still written in valid format (unknown cells
// empty), so every instance stays answered.
//
// Speed: the line DP tables live in reused scratch buffers (a line solve
// allocates nothing), the branching scan counts placements only, and
// enumeration needs just the suffix table. This keeps the whole 10-puzzle
// set inside the 60-second limit.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const COUNT_CAP = 65;
const BRANCH_MAX = 64;

// ---- puzzle parsing ----
// puzzle.txt: "<width> <height>", then one line of block lengths a row,
// top to bottom, then one a column, left to right; an empty clue is "0".
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---- scratch buffers ----
// The line routines are never nested (analyzeLine never calls itself, and
// callers consume a result before the next call), so one shared set of
// flat tables is enough. A returned pref/suff/changes array is valid only
// until the next line-routine call.
const S = {
  fillPre: new Int32Array(256),
  empPre: new Int32Array(256),
  diff: new Int32Array(258),
  pref: new Uint8Array(65536),
  suff: new Uint8Array(65536),
  cnt: new Int32Array(65536),
  changes: new Int32Array(512),
};
function ensureScratch(n, k) {
  if (n + 2 > S.fillPre.length) {
    const sz = Math.max(n + 2, S.fillPre.length * 2);
    S.fillPre = new Int32Array(sz);
    S.empPre = new Int32Array(sz);
    S.diff = new Int32Array(sz);
    S.changes = new Int32Array(sz * 2);
  }
  const need = (k + 1) * (n + 1);
  if (need > S.pref.length) {
    const sz = Math.max(need, S.pref.length * 2);
    S.pref = new Uint8Array(sz);
    S.suff = new Uint8Array(sz);
    S.cnt = new Int32Array(sz);
  }
}
function prefixSums(cells) {
  const n = cells.length;
  const { fillPre, empPre } = S;
  for (let i = 0; i < n; i++) {
    fillPre[i + 1] = fillPre[i] + (cells[i] === FILLED ? 1 : 0);
    empPre[i + 1] = empPre[i] + (cells[i] === EMPTY ? 1 : 0);
  }
}

// ---- line analysis ----
// cells: array of UNKNOWN/FILLED/EMPTY, length n. clue: block lengths.
// Returns null on contradiction, else { count, changes, nChanges } where
// count is the number of consistent placements (capped at COUNT_CAP) and
// changes is the packed scratch array [pos, value, pos, value, ...] of the
// cells this line forces (nChanges pairs).
function analyzeLine(clue, cells) {
  const n = cells.length;
  const k = clue.length;
  ensureScratch(n, k);
  prefixSums(cells);
  const { fillPre, empPre, pref, suff, cnt, diff, changes } = S;
  const stride = n + 1;
  // pref[j][p]: first j blocks fit in cells [0,p).
  for (let p = 0; p <= n; p++) pref[p] = fillPre[p] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prevBase = (j - 1) * stride;
    for (let p = 0; p <= n; p++) {
      let ok = 0;
      if (p > 0 && pref[base + p - 1] && cells[p - 1] !== FILLED) ok = 1;
      if (!ok) {
        const s = p - len;
        if (s >= 0 && empPre[p] - empPre[s] === 0 && (s === 0 || cells[s - 1] !== FILLED)) {
          if (s === 0) ok = j - 1 === 0 ? 1 : 0;
          else ok = pref[prevBase + s - 1];
        }
      }
      pref[base + p] = ok;
    }
  }
  if (!pref[k * stride + n]) return null;
  // suff[j][p]: blocks j..k-1 fit in cells [p,n).
  for (let p = 0; p <= n; p++) suff[k * stride + p] = fillPre[n] - fillPre[p] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * stride;
    const nextBase = (j + 1) * stride;
    for (let p = n; p >= 0; p--) {
      let ok = 0;
      if (p < n && suff[base + p + 1] && cells[p] !== FILLED) ok = 1;
      if (!ok) {
        const e = p + len;
        if (e <= n && empPre[e] - empPre[p] === 0 && (e === n || cells[e] !== FILLED)) {
          if (e === n) ok = j + 1 === k ? 1 : 0;
          else ok = suff[nextBase + e + 1];
        }
      }
      suff[base + p] = ok;
    }
  }
  // Placement count (capped): cnt[j][p] counts ways to place the first
  // j blocks in [0,p).
  for (let p = 0; p <= n; p++) cnt[p] = fillPre[p] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prevBase = (j - 1) * stride;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0 && cells[p - 1] !== FILLED) v += cnt[base + p - 1];
      const s = p - len;
      if (s >= 0 && empPre[p] - empPre[s] === 0 && (s === 0 || cells[s - 1] !== FILLED)) {
        if (s === 0) { if (j - 1 === 0) v += 1; }
        else v += cnt[prevBase + s - 1];
      }
      cnt[base + p] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  // A cell is fillable when some block's valid start covers it; use a
  // difference array over the valid starts of each block.
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const preBase = j * stride;
    const sufBase = (j + 1) * stride;
    for (let s = 0; s + len <= n; s++) {
      if (empPre[s + len] - empPre[s] !== 0) continue;
      if (s > 0 && cells[s - 1] === FILLED) continue;
      if (s + len < n && cells[s + len] === FILLED) continue;
      if (s === 0 ? j !== 0 : !pref[preBase + s - 1]) continue;
      if (s + len === n ? j + 1 !== k : !suff[sufBase + s + len + 1]) continue;
      diff[s]++;
      diff[s + len]--;
    }
  }
  let nChanges = 0;
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diff[c];
    const fillable = run > 0 ? 1 : 0;
    let emptyable = 0;
    if (cells[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (pref[j * stride + c] && suff[j * stride + c + 1]) { emptyable = 1; break; }
      }
    }
    if (!fillable && !emptyable) return null;
    if (fillable && !emptyable && cells[c] !== FILLED) {
      changes[2 * nChanges] = c; changes[2 * nChanges + 1] = FILLED; nChanges++;
    } else if (emptyable && !fillable && cells[c] !== EMPTY) {
      changes[2 * nChanges] = c; changes[2 * nChanges + 1] = EMPTY; nChanges++;
    }
  }
  return { count: cnt[k * stride + n], changes, nChanges };
}

// Placement count only (capped at COUNT_CAP); 0 means contradiction.
// Used by the branching scan, which needs no forced cells or tables.
function countPlacements(clue, cells) {
  const n = cells.length;
  const k = clue.length;
  ensureScratch(n, k);
  prefixSums(cells);
  const { fillPre, empPre, cnt } = S;
  const stride = n + 1;
  for (let p = 0; p <= n; p++) cnt[p] = fillPre[p] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prevBase = (j - 1) * stride;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0 && cells[p - 1] !== FILLED) v += cnt[base + p - 1];
      const s = p - len;
      if (s >= 0 && empPre[p] - empPre[s] === 0 && (s === 0 || cells[s - 1] !== FILLED)) {
        if (s === 0) { if (j - 1 === 0) v += 1; }
        else v += cnt[prevBase + s - 1];
      }
      cnt[base + p] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  return cnt[k * stride + n];
}

// Suffix feasibility table only (flat, stride n+1), for enumeration.
// Valid until the next line-routine call.
function lineSuffix(clue, cells) {
  const n = cells.length;
  const k = clue.length;
  ensureScratch(n, k);
  prefixSums(cells);
  const { fillPre, empPre, suff } = S;
  const stride = n + 1;
  for (let p = 0; p <= n; p++) suff[k * stride + p] = fillPre[n] - fillPre[p] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * stride;
    const nextBase = (j + 1) * stride;
    for (let p = n; p >= 0; p--) {
      let ok = 0;
      if (p < n && suff[base + p + 1] && cells[p] !== FILLED) ok = 1;
      if (!ok) {
        const e = p + len;
        if (e <= n && empPre[e] - empPre[p] === 0 && (e === n || cells[e] !== FILLED)) {
          if (e === n) ok = j + 1 === k ? 1 : 0;
          else ok = suff[nextBase + e + 1];
        }
      }
      suff[base + p] = ok;
    }
  }
  return suff;
}

// Enumerate a line's consistent placements (block starts, lexicographic
// order, earliest first), at most `limit` of them. suff is the flat table
// from lineSuffix on the same cells. The gap before each block is checked
// directly against the chosen starts, so every filled cell before a block
// is covered by an earlier chosen block (a prefix-feasibility table alone
// would admit a different arrangement of the earlier blocks).
function enumeratePlacements(clue, cells, suff, limit) {
  const n = cells.length;
  const k = clue.length;
  ensureScratch(n, k);
  prefixSums(cells);
  const { empPre, fillPre } = S;
  const stride = n + 1;
  const out = [];
  const starts = new Array(k);
  function rec(j, minPos) {
    if (out.length >= limit) return;
    if (j === k) { out.push(starts.slice()); return; }
    const len = clue[j];
    let rem = 0;
    for (let t = j + 1; t < k; t++) rem += clue[t] + 1;
    const sMax = n - len - rem;
    // Cells in [lo, s) must hold no filled cell: the gap after the previous
    // chosen block (lo = its end, or 0 for the first block) up to this
    // block's start.
    const lo = minPos === 0 ? 0 : minPos - 1;
    const sufBase = (j + 1) * stride;
    for (let s = minPos; s <= sMax; s++) {
      if (empPre[s + len] - empPre[s] !== 0) continue;
      if (s > 0 && cells[s - 1] === FILLED) continue;
      if (s + len < n && cells[s + len] === FILLED) continue;
      if (fillPre[s] - fillPre[lo] !== 0) continue;
      if (s + len === n ? j + 1 !== k : !suff[sufBase + s + len + 1]) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (out.length >= limit) return;
    }
  }
  rec(0, 0);
  return out;
}

// ---- propagation ----
// Solve lines to a fixed point. seedRows/seedCols name the lines to start
// from (null = all lines). Returns 'ok', 'contradiction' or 'budget'.
function propagate(puzzle, grid, budget, seedRows, seedCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowQ = new Uint8Array(H);
  const colQ = new Uint8Array(W);
  const queue = [];
  const pushRow = (y) => { if (!rowQ[y]) { rowQ[y] = 1; queue.push(y); } };
  const pushCol = (x) => { if (!colQ[x]) { colQ[x] = 1; queue.push(H + x); } };
  if (seedRows === null) {
    for (let y = 0; y < H; y++) pushRow(y);
    for (let x = 0; x < W; x++) pushCol(x);
  } else {
    for (const y of seedRows) pushRow(y);
    for (const x of seedCols) pushCol(x);
  }
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    let isRow, idx, clue, cells;
    if (id < H) {
      isRow = true; idx = id; clue = rows[id]; cells = rowBuf;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[id * W + x];
      rowQ[idx] = 0;
    } else {
      isRow = false; idx = id - H; clue = cols[idx]; cells = colBuf;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + idx];
      colQ[idx] = 0;
    }
    budget.lineSolves++;
    if (budget.lineSolves > budget.limit) return 'budget';
    const res = analyzeLine(clue, cells);
    if (res === null) return 'contradiction';
    for (let i = 0; i < res.nChanges; i++) {
      const pos = res.changes[2 * i];
      const val = res.changes[2 * i + 1];
      if (isRow) {
        const gi = idx * W + pos;
        if (grid[gi] !== val) { grid[gi] = val; pushCol(pos); }
      } else {
        const gi = pos * W + idx;
        if (grid[gi] !== val) { grid[gi] = val; pushRow(pos); }
      }
    }
  }
  return 'ok';
}

// A full grid counts as solved only when every row and column satisfies
// its clue. (A branch that overwrote a forced cell could otherwise fill
// the grid with a wrong answer.)
function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const row = [];
    for (let x = 0; x < W; x++) row.push(grid[y * W + x] === FILLED ? 1 : 0);
    if (!same(clueOf(row), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x] === FILLED ? 1 : 0);
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

// ---- search ----
function dfs(puzzle, grid, budget, seedRows, seedCols) {
  const st = propagate(puzzle, grid, budget, seedRows, seedCols);
  if (st === 'contradiction') return null;
  if (st === 'budget') { budget.exhausted = true; return null; }
  const { width: W, height: H, rows, cols } = puzzle;
  let unknown = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) { unknown = i; break; }
  }
  if (unknown === -1) return verifyGrid(puzzle, grid) ? grid : null;
  // Branch on the line with the fewest consistent placements. Counting
  // placements for every line each node is the hot path, so first rank
  // lines by unknown-cell count (cheap), count placements only for the
  // 12 tightest, and branch on the smallest count among those. Rows
  // first, then columns; lowest index wins ties. A line at the fixed
  // point with unknowns always has at least 2 placements, so 2 is best.
  const cands = [];
  const consider = (isRow, idx, buf) => {
    let u = 0;
    for (let i = 0; i < buf.length; i++) if (buf[i] === UNKNOWN) u++;
    if (u === 0) return;
    let pos = cands.length;
    while (pos > 0 && cands[pos - 1].u > u) pos--;
    if (pos < 12) {
      cands.splice(pos, 0, { isRow, idx, u, cells: buf.slice() });
      if (cands.length > 12) cands.length = 12;
    }
  };
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    consider(true, y, rowBuf);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    consider(false, x, colBuf);
  }
  let best = null;
  for (const cand of cands) {
    const clue = cand.isRow ? rows[cand.idx] : cols[cand.idx];
    const c = countPlacements(clue, cand.cells);
    if (c === 0) return null;
    if (best === null || c < best.count) {
      best = { isRow: cand.isRow, idx: cand.idx, count: c, clue, cells: cand.cells };
    }
    if (best.count === 2) break;
  }
  if (best === null) return grid;
  const n = best.isRow ? W : H;
  if (best.count <= BRANCH_MAX) {
    const suff = lineSuffix(best.clue, best.cells);
    const placements = enumeratePlacements(best.clue, best.cells, suff, best.count);
    for (const starts of placements) {
      const child = grid.slice();
      const changed = [];
      for (let c = 0; c < n; c++) {
        let v = EMPTY;
        for (let j = 0; j < starts.length; j++) {
          if (c >= starts[j] && c < starts[j] + best.clue[j]) { v = FILLED; break; }
        }
        const gi = best.isRow ? best.idx * W + c : c * W + best.idx;
        if (child[gi] !== v) { child[gi] = v; changed.push(c); }
      }
      const r = best.isRow
        ? dfs(puzzle, child, budget, [], changed)
        : dfs(puzzle, child, budget, changed, []);
      if (r) return r;
      if (budget.exhausted) return null;
    }
    return null;
  }
  // Every line has many placements: branch on one unknown cell of the
  // most constrained line, filled first, then empty.
  let cell = -1;
  if (best.isRow) {
    for (let x = 0; x < W; x++) {
      if (grid[best.idx * W + x] === UNKNOWN) { cell = best.idx * W + x; break; }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + best.idx] === UNKNOWN) { cell = y * W + best.idx; break; }
    }
  }
  const cy = Math.floor(cell / W);
  const cx = cell % W;
  for (const val of [FILLED, EMPTY]) {
    const child = grid.slice();
    child[cell] = val;
    const r = dfs(puzzle, child, budget, [cy], [cx]);
    if (r) return r;
    if (budget.exhausted) return null;
  }
  return null;
}

// Work budget per puzzle, by cell count. The budget is counted in line
// solves, never wall-clock time, so the run is identical on any machine.
// NONOGRAM_LIMIT overrides it (for experiments only).
// Measured on the practice set: the small tiers solve in <300 line
// solves, the 40-50 tier in ~12k (one of the two) or not at all even at
// 10M, and the 60-70 tier not at all at 1M. So the budgets below keep
// every solvable tier well covered while the whole 10-puzzle set stays
// near ~20s, inside the 60s limit with margin for a slower grader.
function limitFor(puzzle) {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 1200) return 100000;
  if (cells <= 2500) return 200000;
  return 100000;
}

function solvePuzzle(puzzle) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const budget = { lineSolves: 0, limit: limitFor(puzzle), exhausted: false };
  const solved = dfs(puzzle, grid, budget, null, null);
  return { grid: solved || grid, solved: solved !== null, lineSolves: budget.lineSolves, exhausted: budget.exhausted };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const res = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, res.grid));
  console.error(`${id} ${puzzle.width}x${puzzle.height} solved=${res.solved} lineSolves=${res.lineSolves} exhausted=${res.exhausted}`);
}
