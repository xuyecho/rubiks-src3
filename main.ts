// Rubik's cube solver: two-phase search (twist x slice, flip x slice,
// twist x flip phase-1 projections; perm x slice2 phase-2 tables),
// branch-and-bound over split depths on the cube and its inverse, plus
// window re-solve polishing. Deterministic node budgets; no clock reads.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';

// ---- cubie model (faces U R F D L B; corners URF UFL ULB UBR DFR DLF DBL DRB;
// edges UR UF UL UB DR DF DL DB FR FL BL BR) ----
const B = [ // basic quarter turns: [cp, co, ep, eo]
  [[3,0,1,2,4,5,6,7],[0,0,0,0,0,0,0,0],[3,0,1,2,4,5,6,7,8,9,10,11],[0,0,0,0,0,0,0,0,0,0,0,0]],
  [[4,1,2,0,7,5,6,3],[2,0,0,1,1,0,0,2],[8,1,2,3,11,5,6,7,4,9,10,0],[0,0,0,0,0,0,0,0,0,0,0,0]],
  [[1,5,2,3,0,4,6,7],[1,2,0,0,2,1,0,0],[0,9,2,3,4,8,6,7,1,5,10,11],[0,1,0,0,0,1,0,0,1,1,0,0]],
  [[0,1,2,3,5,6,7,4],[0,0,0,0,0,0,0,0],[0,1,2,3,5,6,7,4,8,9,10,11],[0,0,0,0,0,0,0,0,0,0,0,0]],
  [[0,2,6,3,4,1,5,7],[0,1,2,0,0,2,1,0],[0,1,10,3,4,5,9,7,8,2,6,11],[0,0,0,0,0,0,0,0,0,0,0,0]],
  [[0,1,3,7,4,5,2,6],[0,0,1,2,0,0,2,1],[0,1,2,11,4,5,6,10,8,9,3,7],[0,0,0,1,0,0,0,1,0,0,1,1]],
];
const ID = () => ({ cp: [0,1,2,3,4,5,6,7], co: [0,0,0,0,0,0,0,0], ep: [0,1,2,3,4,5,6,7,8,9,10,11], eo: [0,0,0,0,0,0,0,0,0,0,0,0] });
function mul(a, b) { // state a after move/state b
  const r = { cp: new Array(8), co: new Array(8), ep: new Array(12), eo: new Array(12) };
  for (let i = 0; i < 8; i++) { const j = b.cp[i]; r.cp[i] = a.cp[j]; r.co[i] = (a.co[j] + b.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = b.ep[i]; r.ep[i] = a.ep[j]; r.eo[i] = (a.eo[j] + b.eo[i]) & 1; }
  return r;
}
const MV = []; // 18 moves: face*3 + power (0 quarter, 1 half, 2 counter)
for (let f = 0; f < 6; f++) {
  const q = { cp: B[f][0], co: B[f][1], ep: B[f][2], eo: B[f][3] };
  const h = mul(q, q), c = mul(h, q);
  MV.push(q, h, c);
}
function invCube(s) {
  const r = ID();
  for (let i = 0; i < 8; i++) { r.cp[s.cp[i]] = i; r.co[s.cp[i]] = (3 - s.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { r.ep[s.ep[i]] = i; r.eo[s.ep[i]] = s.eo[i]; }
  return r;
}
const invMove = (m) => (m - (m % 3)) + [2, 1, 0][m % 3];

// ---- facelets -> cubie ----
const CF = [[8,9,20],[6,18,38],[0,36,47],[2,45,11],[29,26,15],[27,44,24],[33,53,42],[35,17,51]];
const EF = [[5,10],[7,19],[3,37],[1,46],[32,16],[28,25],[30,43],[34,52],[23,12],[21,41],[50,39],[48,14]];
const CC = ['URF','UFL','ULB','UBR','DFR','DLF','DBL','DRB'];
const EC = ['UR','UF','UL','UB','DR','DF','DL','DB','FR','FL','BL','BR'];
function fromFacelets(s) {
  const c = ID();
  for (let i = 0; i < 8; i++) {
    let o = 0; while (s[CF[i][o]] !== 'U' && s[CF[i][o]] !== 'D') o++;
    c.cp[i] = CC.indexOf(s[CF[i][o]] + s[CF[i][(o + 1) % 3]] + s[CF[i][(o + 2) % 3]]);
    c.co[i] = o;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]], b = s[EF[i][1]];
    let j = EC.indexOf(a + b), o = 0;
    if (j < 0) { j = EC.indexOf(b + a); o = 1; }
    c.ep[i] = j; c.eo[i] = o;
  }
  return c;
}

// ---- coordinates ----
const CB = []; for (let n = 0; n <= 12; n++) { CB.push([]); for (let k = 0; k <= 4; k++) CB[n].push(k === 0 ? 1 : n < k ? 0 : CB[n-1][k-1] + CB[n-1][k]); }
const encTwist = (co) => { let v = 0; for (let i = 0; i < 7; i++) v = v * 3 + co[i]; return v; };
const encFlip = (eo) => { let v = 0; for (let i = 0; i < 11; i++) v = v * 2 + eo[i]; return v; };
function encSlice(ep) {
  const p = []; for (let i = 0; i < 12; i++) if (ep[i] >= 8) p.push(i);
  return CB[p[0]][1] + CB[p[1]][2] + CB[p[2]][3] + CB[p[3]][4];
}
function encPerm(a, n) { // Lehmer code of a[0..n-1]
  let v = 0; for (let i = 0; i < n - 1; i++) { let c = 0; for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++; v = v * (n - i) + c; }
  return v;
}
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function decPerm(v, n) {
  const a = [], used = new Array(n).fill(false);
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; let c = (v / f) | 0; v -= c * f; let k = -1; while (c >= 0) { k++; if (!used[k]) c--; } used[k] = true; a.push(k); }
  return a;
}
function repCube(kind, v) { // representative cubie state for one coordinate value
  const s = ID();
  if (kind === 0) { let x = v, sum = 0; for (let i = 6; i >= 0; i--) { s.co[i] = x % 3; sum += s.co[i]; x = (x / 3) | 0; } s.co[7] = (3 - (sum % 3)) % 3; }
  else if (kind === 1) { let x = v, sum = 0; for (let i = 10; i >= 0; i--) { s.eo[i] = x & 1; sum += s.eo[i]; x >>= 1; } s.eo[11] = sum & 1; }
  else if (kind === 2) { // slice: unrank combination; slice edges in order, UD edges fill in order
    let x = v; const p = [];
    for (let k = 4; k >= 1; k--) { let n = k - 1; while (CB[n + 1][k] <= x) n++; p.push(n); x -= CB[n][k]; }
    p.reverse(); let e = 0, u = 0;
    for (let i = 0; i < 12; i++) s.ep[i] = (e < 4 && p[e] === i) ? 8 + e++ : u++;
  }
  else if (kind === 3) s.cp = decPerm(v, 8);
  else if (kind === 4) { const p = decPerm(v, 8); for (let i = 0; i < 8; i++) s.ep[i] = p[i]; }
  else { const p = decPerm(v, 4); for (let i = 0; i < 4; i++) s.ep[8 + i] = 8 + p[i]; }
  return s;
}
const encOf = [(s) => encTwist(s.co), (s) => encFlip(s.eo), (s) => encSlice(s.ep), (s) => encPerm(s.cp, 8),
  (s) => encPerm(s.ep.slice(0, 8), 8), (s) => encPerm(s.ep.slice(8).map((x) => x - 8), 4)];
const SIZES = [2187, 2048, 495, 40320, 40320, 24];
const moveTab = [];
for (let k = 0; k < 6; k++) {
  const t = new Int32Array(SIZES[k] * 18);
  for (let v = 0; v < SIZES[k]; v++) { const s = repCube(k, v); for (let m = 0; m < 18; m++) t[v * 18 + m] = encOf[k](mul(s, MV[m])); }
  moveTab.push(t);
}
const [twM, flM, slM, cpM, epM, s2M] = moveTab;

// ---- pruning tables (BFS over coordinate products, packed index a*nB+b) ----
function bfsP(nB, sources, tA, tB, moves) {
  const size = (tA.length / 18) * nB, d = new Uint8Array(size).fill(255), q = new Int32Array(size);
  let qh = 0, qt = 0;
  for (const s of sources) { d[s] = 0; q[qt++] = s; }
  while (qh < qt) {
    const cur = q[qh++], nd = d[cur] + 1, a = (cur / nB) | 0, b = cur - a * nB, ab = a * 18, bb = b * 18;
    for (let i = 0; i < moves.length; i++) { const m = moves[i], n = tA[ab + m] * nB + tB[bb + m]; if (d[n] === 255) { d[n] = nd; q[qt++] = n; } }
  }
  return d;
}
const ALL = [...Array(18).keys()];
const P2M = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16]; // phase-2 moves: U U2 U' R2 F2 D D2 D' L2 B2
const prTS = bfsP(495, [494], twM, slM, ALL);
const prFS = bfsP(495, [494], flM, slM, ALL);
const prTF = bfsP(2048, [0], twM, flM, ALL);
const prC2 = bfsP(24, [0], cpM, s2M, P2M);
const prE2 = bfsP(24, [0], epM, s2M, P2M);

// ---- search ----
let nodes = 0, cap = 0, spentTotal = 0, lastComplete = false;
const path1 = [], path2 = [];
let curState = null, sol2 = null, bestNow = 0, bestMoves = null;
const AX = [0, 1, 2, 0, 1, 2]; // axis per face
function okMove(m, last) {
  if (last < 0) return true;
  const f = (m / 3) | 0, lf = (last / 3) | 0;
  return f !== lf && !(AX[f] === AX[lf] && f > lf);
}
const AL1 = [], AL2 = []; // allowed moves per last move (index last+1)
for (let l = -1; l < 18; l++) { AL1.push(ALL.filter((m) => okMove(m, l))); AL2.push(P2M.filter((m) => okMove(m, l))); }
function dfs2(cp, ep, s2, rem, last) {
  const p = Math.max(prC2[cp * 24 + s2], prE2[ep * 24 + s2]);
  if (p > rem) return false;
  if (rem === 0) return true;
  const list = AL2[last + 1];
  for (let i = 0; i < list.length; i++) {
    const m = list[i];
    if (++nodes > cap) return false;
    path2.push(m);
    if (dfs2(cpM[cp * 18 + m], epM[ep * 18 + m], s2M[s2 * 18 + m], rem - 1, m)) return true;
    path2.pop();
    if (nodes > cap) return false;
  }
  return false;
}
function ida2(cp, ep, s2, limit) { // phase-2 solution of length <= limit; sets sol2
  const lb = Math.max(prC2[cp * 24 + s2], prE2[ep * 24 + s2]);
  for (let d = lb; d <= limit; d++) {
    path2.length = 0;
    if (dfs2(cp, ep, s2, d, -1)) { sol2 = path2.slice(); return true; }
    if (nodes > cap) return false;
  }
  return false;
}
function onP1(d1) { // phase-1 endpoint reached: try to finish within bestNow
  let s = curState;
  for (let i = 0; i < path1.length; i++) s = mul(s, MV[path1[i]]);
  const cp = encPerm(s.cp, 8), ep = encPerm(s.ep.slice(0, 8), 8), s2 = encPerm(s.ep.slice(8).map((x) => x - 8), 4);
  const lb2 = Math.max(prC2[cp * 24 + s2], prE2[ep * 24 + s2]);
  if (d1 + lb2 >= bestNow) return;
  if (ida2(cp, ep, s2, bestNow - 1 - d1)) { bestNow = d1 + sol2.length; bestMoves = path1.concat(sol2); }
}
function dfs1(tw, fl, sl, rem, last, d1) {
  const p = Math.max(prTS[tw * 495 + sl], prFS[fl * 495 + sl], prTF[tw * 2048 + fl]);
  if (p > rem) return;
  if (rem === 0) { onP1(d1); return; }
  const list = AL1[last + 1];
  for (let i = 0; i < list.length; i++) {
    const m = list[i];
    if (++nodes > cap) return;
    path1.push(m);
    dfs1(twM[tw * 18 + m], flM[fl * 18 + m], slM[sl * 18 + m], rem - 1, m, d1);
    path1.pop();
    if (nodes > cap) return;
  }
}
function rootCoords(state) {
  const tw = encTwist(state.co), fl = encFlip(state.eo), sl = encSlice(state.ep);
  return { tw, fl, sl, lb1: Math.max(prTS[tw * 495 + sl], prFS[fl * 495 + sl], prTF[tw * 2048 + fl]) };
}
function attempt(frame, target, nodeCap) { // B&B for a solution shorter than target on one frame
  nodes = 0; cap = nodeCap; bestNow = target; bestMoves = null; curState = frame.state;
  for (let d1 = frame.lb1; d1 < bestNow && nodes <= cap; d1++) { path1.length = 0; dfs1(frame.tw, frame.fl, frame.sl, d1, -1, d1); }
  spentTotal += nodes; lastComplete = nodes <= cap;
  return bestMoves;
}
function makeSolver(state) {
  const inv = invCube(state);
  const frames = [{ state, ...rootCoords(state) }, { state: inv, ...rootCoords(inv) }];
  return { frames, lb: Math.min(frames[0].lb1, frames[1].lb1), best: Infinity, sol: null, fdone: [false, false], nextFi: 0 };
}
function tryFrame(cs, fi, nodeCap) {
  const before = cs.best;
  const r = attempt(cs.frames[fi], cs.best === Infinity ? 24 : cs.best, nodeCap);
  if (lastComplete) cs.fdone[fi] = true;
  if (r) { const sol = fi ? r.map(invMove).reverse() : r; if (sol.length < cs.best) { cs.best = sol.length; cs.sol = sol; } }
  return cs.best < before;
}
function simplify(sol) { // merge adjacent same-face moves (powers in quarter turns)
  const st = [];
  for (const m of sol) {
    const f = (m / 3) | 0, q = (m % 3) + 1;
    if (st.length && st[st.length - 1][0] === f) { const s = (st[st.length - 1][1] + q) % 4; if (s === 0) st.pop(); else st[st.length - 1][1] = s; }
    else st.push([f, q]);
  }
  return st.map(([f, q]) => f * 3 + q - 1);
}
function polish(cs, capW) { // re-solve short windows of the incumbent; splice if shorter
  let improved = true;
  while (improved && spentTotal < BUDGET) {
    improved = false;
    cs.sol = simplify(cs.sol); cs.best = cs.sol.length;
    const sol = cs.sol;
    outer:
    for (const w of [8, 10, 12]) {
      for (let i = 0; i + w <= sol.length; i += 2) {
        if (spentTotal >= BUDGET) break outer;
        let wst = ID();
        for (let k = 0; k < w; k++) wst = mul(wst, MV[sol[i + k]]);
        const X = invCube(wst), Xi = invCube(X);
        const fr = [{ state: X, ...rootCoords(X) }, { state: Xi, ...rootCoords(Xi) }];
        for (let fi = 0; fi < 2; fi++) {
          const r = attempt(fr[fi], w, capW);
          if (r && r.length < w) {
            const q = fi ? r.map(invMove).reverse() : r;
            cs.sol = simplify(sol.slice(0, i).concat(q, sol.slice(i + w)));
            cs.best = cs.sol.length; improved = true;
            break outer;
          }
        }
      }
    }
  }
}

// ---- main ----
const BUDGET = 340000000; // total node budget across the set (calibrated by grade-local runs)
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input'; // env vars stand in for the mounts outside the sandbox
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const solvers = ids.map((id) => makeSolver(fromFacelets(readFileSync(I + '/' + id + '/cube.txt', 'utf8').trim())));
for (const cs of solvers) { tryFrame(cs, 0, 400000); tryFrame(cs, 1, 400000); }
for (const chunk of [2000000, 8000000, 32000000, 128000000, 512000000]) {
  if (spentTotal >= BUDGET) break;
  const open = solvers.filter((c) => c.sol && !(c.fdone[0] && c.fdone[1]) && c.best > c.lb);
  if (!open.length) break;
  open.sort((a, b) => b.best - a.best);
  for (const cs of open) {
    if (spentTotal >= BUDGET) break;
    let fi = cs.nextFi; cs.nextFi ^= 1;
    if (cs.fdone[fi]) fi ^= 1;
    tryFrame(cs, fi, chunk);
  }
}
for (const cs of solvers) if (!cs.sol) { tryFrame(cs, 0, 50000000); if (!cs.sol) tryFrame(cs, 1, 50000000); }
for (const cs of [...solvers].sort((a, b) => b.best - a.best)) if (cs.sol) polish(cs, 150000);
for (let i = 0; i < ids.length; i++) {
  const sol = solvers[i].sol;
  mkdirSync(O + '/' + ids[i], { recursive: true });
  writeFileSync(O + '/' + ids[i] + '/solution.txt', sol.map((m) => 'URFDLB'[(m / 3) | 0] + ['', '2', "'"][m % 3]).join(' ') + '\n');
}
