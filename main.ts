// Rubik's Cube solver for rubiks-cube-solver-01-run-20261206.
//
// Strategy: Kociemba-style two-phase search pushed to (near) optimality.
// Phase 1 drives the cube into the subgroup <U, D, R2, F2, L2, B2>; phase 2
// finishes inside it. The search runs many walks: twelve views of the cube
// (three choices of the phase-1 axis, each also inverted and mirrored),
// each combined with a short pre-move sequence of U/D turns that shifts
// which phase-1 length the winning decomposition sits at. Every walk
// enumerates phase-1 solutions by increasing length; subgroup states are
// gathered into batches and finished in order of their phase-2 lower
// bound with a meet-in-the-middle phase 2 (a breadth-first table of every
// subgroup state within seven moves of solved), keeping the shortest
// complete solution seen. Enumeration nodes are pruned by exact
// breadth-first distances of projections (twist/slice, flip/slice,
// twist/flip, the joint corner-permutation/twist distance, corner/slice,
// and two six-edge projections). Walks advance in lockstep by effective
// level, and a walk that exhausts every level that could beat the
// incumbent proves it optimal. The node budget is spent in two passes:
// evenly first, then on the cubes with the most headroom left.
//
// The work budget is counted in search nodes, never in wall-clock time, so
// two executions write identical bytes. Node 22, standard library only.
//
// Input:  /input/<id>/cube.txt   (54-letter facelet string, faces U R F D L B)
// Output: /output/<id>/solution.txt (space-separated half-turn-metric moves)

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ------------------------------------------------------------------ geometry
// Cubies are placed by 3D coordinates (x toward R, y toward U, z toward F).
// Corner and edge names list their sticker faces in slot order; slot 0 of a
// corner is its U/D sticker, slot 0 of an edge its primary sticker.
const CORNERS = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGES = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const NORMAL = [
  [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1],
]; // U R F D L B

function faceIndex(letter) {
  return FACES.indexOf(letter);
}

function posVec(name) {
  const v = [0, 0, 0];
  for (const ch of name) {
    const n = NORMAL[faceIndex(ch)];
    v[0] += n[0]; v[1] += n[1]; v[2] += n[2];
  }
  return v;
}

const CORNER_POS = CORNERS.map(posVec);
const EDGE_POS = EDGES.map(posVec);

function posKey(v) {
  return (v[0] + 1) * 9 + (v[1] + 1) * 3 + (v[2] + 1);
}

const CORNER_AT = new Map(CORNER_POS.map((v, i) => [posKey(v), i]));
const EDGE_AT = new Map(EDGE_POS.map((v, i) => [posKey(v), i]));

// Rotate a vector by a quarter turn about a coordinate axis.
// dir +1 is +90 degrees (right-hand rule), dir -1 is -90 degrees.
function rotVec(v, axis, dir) {
  const [x, y, z] = v;
  if (axis === 0) return dir > 0 ? [x, -z, y] : [x, z, -y];
  if (axis === 1) return dir > 0 ? [z, y, -x] : [-z, y, x];
  return dir > 0 ? [-y, x, z] : [y, -x, z];
}

function sameVec(a, b) {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}

// A geometric cube state: per position, the cubie id and the current
// direction of each of its stickers (in the cubie's own slot order).
function solvedGeo() {
  return {
    corners: CORNERS.map((name, id) => ({
      id,
      dirs: [...name].map((ch) => NORMAL[faceIndex(ch)]),
    })),
    edges: EDGES.map((name, id) => ({
      id,
      dirs: [...name].map((ch) => NORMAL[faceIndex(ch)]),
    })),
  };
}

const FACE_AXIS = [1, 0, 2, 1, 0, 2]; // U R F D L B
const FACE_SIGN = [1, 1, 1, -1, -1, -1];

// Clockwise quarter turn of a face, seen from outside the cube.
function geoTurn(geo, face) {
  const axis = FACE_AXIS[face];
  const sign = FACE_SIGN[face];
  const dir = -sign; // -90 degrees about the outward normal
  const turnLayer = (items, positions, at) => {
    const out = new Array(items.length);
    for (let p = 0; p < items.length; p++) {
      const v = positions[p];
      if (v[axis] !== sign) {
        out[p] = items[p];
        continue;
      }
      const np = at.get(posKey(rotVec(v, axis, dir)));
      out[np] = { id: items[p].id, dirs: items[p].dirs.map((d) => rotVec(d, axis, dir)) };
    }
    return out;
  };
  return {
    corners: turnLayer(geo.corners, CORNER_POS, CORNER_AT),
    edges: turnLayer(geo.edges, EDGE_POS, EDGE_AT),
  };
}

// Read a geometric state back as cubie arrays (cp, co, ep, eo).
function readCubie(geo) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let p = 0; p < 8; p++) {
    const cubie = geo.corners[p];
    cp[p] = cubie.id;
    co[p] = 0;
    for (let n = 0; n < 3; n++) {
      if (sameVec(cubie.dirs[0], NORMAL[faceIndex(CORNERS[p][n])])) co[p] = n;
    }
  }
  for (let p = 0; p < 12; p++) {
    const cubie = geo.edges[p];
    ep[p] = cubie.id;
    eo[p] = sameVec(cubie.dirs[0], NORMAL[faceIndex(EDGES[p][0])]) ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

function geoFromCubie(cube) {
  return {
    corners: CORNER_POS.map((_, p) => ({
      id: cube.cp[p],
      dirs: [0, 1, 2].map((k) => NORMAL[faceIndex(CORNERS[p][(k + cube.co[p]) % 3])]),
    })),
    edges: EDGE_POS.map((_, p) => ({
      id: cube.ep[p],
      dirs: [0, 1].map((k) => NORMAL[faceIndex(EDGES[p][(k + cube.eo[p]) % 2])]),
    })),
  };
}

// Rotate the whole cube (a change of viewpoint, not a move).
function rotateCubie(cube, axis, dir) {
  const geo = geoFromCubie(cube);
  const spin = (items, positions, at) => {
    const out = new Array(items.length);
    for (let p = 0; p < items.length; p++) {
      const np = at.get(posKey(rotVec(positions[p], axis, dir)));
      out[np] = { id: items[p].id, dirs: items[p].dirs.map((d) => rotVec(d, axis, dir)) };
    }
    return out;
  };
  return readCubie({
    corners: spin(geo.corners, CORNER_POS, CORNER_AT),
    edges: spin(geo.edges, EDGE_POS, EDGE_AT),
  });
}

// Mirror view by conjugation: relabel cubies and positions through the
// R-L mid-plane reflection (x -> -x). The solved cube maps to itself and
// a move maps to its mirror image (R and L swap, turn direction flips),
// so solutions found in the mirrored view convert back exactly.
const MIRROR_CORNER = CORNER_POS.map((pos) => CORNER_AT.get(posKey([-pos[0], pos[1], pos[2]])));
const MIRROR_EDGE = EDGE_POS.map((pos) => EDGE_AT.get(posKey([-pos[0], pos[1], pos[2]])));

function reflectCubie(cube) {
  const out = { cp: new Array(8), co: new Array(8), ep: new Array(12), eo: new Array(12) };
  for (let p = 0; p < 8; p++) {
    out.cp[p] = MIRROR_CORNER[cube.cp[MIRROR_CORNER[p]]];
    // Reflection reverses twist direction, so corner orientation negates.
    out.co[p] = (3 - cube.co[MIRROR_CORNER[p]]) % 3;
  }
  for (let p = 0; p < 12; p++) {
    out.ep[p] = MIRROR_EDGE[cube.ep[MIRROR_EDGE[p]]];
    out.eo[p] = cube.eo[MIRROR_EDGE[p]];
  }
  return out;
}

// Rotation view by conjugation with the whole-cube rotation state: the
// solved cube maps to itself and a move maps to the turn of its rotated
// face, so solutions convert back exactly.
function rotateViewCubie(cube, axis, dir) {
  const identity = {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
  const r = rotateCubie(identity, axis, dir);
  return compose(compose(inverseCubie(r), cube), r);
}

const MIRROR_FACE = [0, 4, 2, 3, 1, 5]; // U R F D L B -> U L F D R B

function mirrorMove(m) {
  return MIRROR_FACE[FACE_OF[m]] * 3 + (2 - (m % 3));
}

function faceAfterRotation(face, axis, dir) {
  const n = rotVec(NORMAL[face], axis, dir);
  for (let f = 0; f < 6; f++) if (sameVec(n, NORMAL[f])) return f;
  return face;
}

// ------------------------------------------------------------------- cubies
const IDENTITY = {
  cp: [0, 1, 2, 3, 4, 5, 6, 7],
  co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

// Compose a cube with a cubie permutation (a move): the cubie that ends at
// position `to` is the one the permutation brings from `perm.cp[to]`.
function compose(cube, perm) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let to = 0; to < 8; to++) {
    const from = perm.cp[to];
    cp[to] = cube.cp[from];
    co[to] = (cube.co[from] + perm.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = perm.ep[to];
    ep[to] = cube.ep[from];
    eo[to] = (cube.eo[from] + perm.eo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

function composeCorners(cp, co, perm) {
  const ncp = new Array(8);
  const nco = new Array(8);
  for (let to = 0; to < 8; to++) {
    const from = perm.cp[to];
    ncp[to] = cp[from];
    nco[to] = (co[from] + perm.co[to]) % 3;
  }
  return [ncp, nco];
}

function composeEdges(ep, eo, perm) {
  const nep = new Array(12);
  const neo = new Array(12);
  for (let to = 0; to < 12; to++) {
    const from = perm.ep[to];
    nep[to] = ep[from];
    neo[to] = (eo[from] + perm.eo[to]) % 2;
  }
  return [nep, neo];
}

// The six quarter turns, derived from the geometry above.
const QUARTER = [];
for (let f = 0; f < 6; f++) QUARTER.push(readCubie(geoTurn(solvedGeo(), f)));

// All 18 moves: index = face * 3 + power (0 quarter, 1 half, 2 counter).
const MOVES = [];
for (let f = 0; f < 6; f++) {
  let perm = IDENTITY;
  for (let power = 0; power < 3; power++) {
    perm = compose(perm, QUARTER[f]);
    MOVES.push(perm);
  }
}

const FACE_OF = new Uint8Array(18);
for (let m = 0; m < 18; m++) FACE_OF[m] = (m / 3) | 0;

// Phase-2 moves: U, U2, U', D, D2, D', R2, F2, L2, B2.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];

function inverseCubie(cube) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[cube.cp[i]] = i;
    co[cube.cp[i]] = (3 - cube.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[cube.ep[i]] = i;
    eo[cube.ep[i]] = cube.eo[i];
  }
  return { cp, co, ep, eo };
}

// ----------------------------------------------------------------- facelets
// Facelet numbering follows the kit's net: faces U R F D L B, nine each,
// row by row with F at the bottom of U's picture and at the top of D's.
function flet(face, n) {
  return faceIndex(face) * 9 + n - 1;
}

const CORNER_FACELET = [
  [flet('U', 9), flet('R', 1), flet('F', 3)],
  [flet('U', 7), flet('F', 1), flet('L', 3)],
  [flet('U', 1), flet('L', 1), flet('B', 3)],
  [flet('U', 3), flet('B', 1), flet('R', 3)],
  [flet('D', 3), flet('F', 9), flet('R', 7)],
  [flet('D', 1), flet('L', 9), flet('F', 7)],
  [flet('D', 7), flet('B', 9), flet('L', 7)],
  [flet('D', 9), flet('R', 9), flet('B', 7)],
];

const EDGE_FACELET = [
  [flet('U', 6), flet('R', 2)],
  [flet('U', 8), flet('F', 2)],
  [flet('U', 4), flet('L', 2)],
  [flet('U', 2), flet('B', 2)],
  [flet('D', 6), flet('R', 8)],
  [flet('D', 2), flet('F', 8)],
  [flet('D', 4), flet('L', 8)],
  [flet('D', 8), flet('B', 8)],
  [flet('F', 6), flet('R', 4)],
  [flet('F', 4), flet('L', 6)],
  [flet('B', 6), flet('L', 4)],
  [flet('B', 4), flet('R', 6)],
];

function fromFacelets(s) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let p = 0; p < 8; p++) {
    let ori = 0;
    while (s[CORNER_FACELET[p][ori]] !== 'U' && s[CORNER_FACELET[p][ori]] !== 'D') ori++;
    const name = s[CORNER_FACELET[p][ori]] + s[CORNER_FACELET[p][(ori + 1) % 3]] + s[CORNER_FACELET[p][(ori + 2) % 3]];
    cp[p] = CORNERS.indexOf(name);
    co[p] = ori;
  }
  for (let p = 0; p < 12; p++) {
    const a = s[EDGE_FACELET[p][0]];
    const b = s[EDGE_FACELET[p][1]];
    const straight = EDGES.indexOf(a + b);
    if (straight >= 0) {
      ep[p] = straight;
      eo[p] = 0;
    } else {
      ep[p] = EDGES.indexOf(b + a);
      eo[p] = 1;
    }
  }
  return { cp, co, ep, eo };
}

function toFacelets(cube) {
  const out = new Array(54);
  for (let f = 0; f < 6; f++) out[f * 9 + 4] = FACES[f];
  for (let p = 0; p < 8; p++) {
    for (let n = 0; n < 3; n++) out[CORNER_FACELET[p][(n + cube.co[p]) % 3]] = CORNERS[cube.cp[p]][n];
  }
  for (let p = 0; p < 12; p++) {
    for (let n = 0; n < 2; n++) out[EDGE_FACELET[p][(n + cube.eo[p]) % 2]] = EDGES[cube.ep[p]][n];
  }
  return out.join('');
}

// --------------------------------------------------------------- coordinates
// Phase 1 coordinates: corner twist (2187), edge flip (2048) and the UD-slice
// combination (495) — the set of positions holding the four slice edges.
// Phase 2 coordinates: corner permutation (40320), UD-edge permutation
// (40320) and slice-edge permutation (24), meaningful inside the subgroup.

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push(new Array(13).fill(0));
  BINOM[n][0] = 1;
  BINOM[n][n] = 1;
  for (let k = 1; k < n; k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}

function twistOf(co) {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + co[i];
  return t;
}

function coFromTwist(t) {
  const co = new Array(8);
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    co[i] = t % 3;
    sum += co[i];
    t = (t / 3) | 0;
  }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}

function flipOf(eo) {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + eo[i];
  return f;
}

function eoFromFlip(f) {
  const eo = new Array(12);
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    eo[i] = f & 1;
    sum += eo[i];
    f >>= 1;
  }
  eo[11] = sum & 1;
  return eo;
}

function sliceOf(ep) {
  let rank = 0;
  let k = 0;
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) {
      k++;
      rank += BINOM[i][k];
    }
  }
  return rank;
}

const SLICE_SOLVED = sliceOf(IDENTITY.ep); // 494: slice edges in the slice

function epFromSlice(rank) {
  const pos = new Array(4);
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (BINOM[p + 1][k] <= rank) p++;
    pos[k - 1] = p;
    rank -= BINOM[p][k];
  }
  const ep = new Array(12);
  let nextUd = 0;
  let nextSlice = 0;
  for (let i = 0; i < 12; i++) {
    if (nextSlice < 4 && pos[nextSlice] === i) {
      ep[i] = 8 + nextSlice;
      nextSlice++;
    } else {
      ep[i] = nextUd;
      nextUd++;
    }
  }
  return ep;
}

function permRank(perm) {
  const n = perm.length;
  let rank = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (perm[j] < perm[i]) smaller++;
    rank += smaller * FACT[n - 1 - i];
  }
  return rank;
}

function permFromRank(rank, n) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out = new Array(n);
  for (let i = n - 1; i >= 0; i--) {
    const idx = (rank / FACT[i]) | 0;
    rank %= FACT[i];
    out[n - 1 - i] = avail.splice(idx, 1)[0];
  }
  return out;
}

function cornerPermOf(cp) {
  return permRank(cp);
}

function udEdgePermOf(ep) {
  return permRank(ep.slice(0, 8));
}

function slicePermOf(ep) {
  return permRank(ep.slice(8).map((x) => x - 8));
}

// -------------------------------------------------------------- move tables
const twistMove = new Uint16Array(2187 * 18);
const flipMove = new Uint16Array(2048 * 18);
const sliceMove = new Uint16Array(495 * 18);
const cornerMove = new Uint16Array(40320 * 18);
const udEdgeMove = new Uint16Array(40320 * 10);
const slicePermMove = new Uint16Array(24 * 10);

function buildMoveTables() {
  for (let t = 0; t < 2187; t++) {
    const co = coFromTwist(t);
    for (let m = 0; m < 18; m++) {
      twistMove[t * 18 + m] = twistOf(composeCorners(IDENTITY.cp, co, MOVES[m])[1]);
    }
  }
  for (let f = 0; f < 2048; f++) {
    const eo = eoFromFlip(f);
    for (let m = 0; m < 18; m++) {
      flipMove[f * 18 + m] = flipOf(composeEdges(IDENTITY.ep, eo, MOVES[m])[1]);
    }
  }
  for (let s = 0; s < 495; s++) {
    const ep = epFromSlice(s);
    for (let m = 0; m < 18; m++) {
      sliceMove[s * 18 + m] = sliceOf(composeEdges(ep, IDENTITY.eo, MOVES[m])[0]);
    }
  }
  for (let c = 0; c < 40320; c++) {
    const cp = permFromRank(c, 8);
    for (let m = 0; m < 18; m++) {
      cornerMove[c * 18 + m] = cornerPermOf(composeCorners(cp, IDENTITY.co, MOVES[m])[0]);
    }
  }
  for (let e = 0; e < 40320; e++) {
    const ep = permFromRank(e, 8).concat([8, 9, 10, 11]);
    for (let pi = 0; pi < 10; pi++) {
      const moved = composeEdges(ep, IDENTITY.eo, MOVES[P2_MOVES[pi]])[0];
      udEdgeMove[e * 10 + pi] = udEdgePermOf(moved);
    }
  }
  for (let s = 0; s < 24; s++) {
    const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permFromRank(s, 4).map((x) => x + 8));
    for (let pi = 0; pi < 10; pi++) {
      const moved = composeEdges(ep, IDENTITY.eo, MOVES[P2_MOVES[pi]])[0];
      slicePermMove[s * 10 + pi] = slicePermOf(moved);
    }
  }
}

// ------------------------------------------------------------ pruning tables
// Exact distances from breadth-first search: the admissible heuristics that
// make the enumeration below small.
const twistSlicePrune = new Uint8Array(2187 * 495);
const flipSlicePrune = new Uint8Array(2048 * 495);
const twistFlipPrune = new Uint8Array(2187 * 2048);
const cornerSlicePrune = new Uint8Array(40320 * 24);
const udEdgeSlicePrune = new Uint8Array(40320 * 24);

// Lower bounds on the moves still needed from any state, used to prune the
// phase-1 tree by the incumbent: the corner-permutation distance under all
// 18 moves, and the distances of two six-edge position projections.
const cornerDist = new Uint8Array(40320);
const cornerSliceDist = new Uint8Array(40320 * 495);
const cornerTwistDist = new Uint8Array(40320 * 2187);
const edgeDistA = new Uint8Array(665280);
const edgeDistB = new Uint8Array(665280);
const edgeProjMove = new Uint32Array(665280 * 18);

// Where an edge cubie sitting at position p ends up under each move.
const EDGE_POS_MOVE = [];
for (let m = 0; m < 18; m++) {
  const row = new Array(12);
  for (let to = 0; to < 12; to++) row[MOVES[m].ep[to]] = to;
  EDGE_POS_MOVE.push(row);
}

// Rank of six distinct positions p0..p5 (the positions of six tracked
// edges), packed four bits each into one integer.
function edgeProjRank(packed) {
  let rank = 0;
  let used = 0;
  for (let i = 0; i < 6; i++) {
    const p = (packed >> (4 * i)) & 15;
    let below = 0;
    for (let q = 0; q < p; q++) if (used & (1 << q)) below++;
    rank += (p - below) * (FACT[11 - i] / FACT[6]);
    used |= 1 << p;
  }
  return rank;
}

function edgeProjUnrank(rank) {
  let packed = 0;
  let used = 0;
  for (let i = 0; i < 6; i++) {
    const block = FACT[11 - i] / FACT[6];
    let a = (rank / block) | 0;
    rank %= block;
    let p = -1;
    for (let q = 0; q < 12; q++) {
      if (used & (1 << q)) continue;
      if (a === 0) {
        p = q;
        break;
      }
      a--;
    }
    packed |= p << (4 * i);
    used |= 1 << p;
  }
  return packed;
}

function buildEdgeProjTables() {
  for (let rank = 0; rank < 665280; rank++) {
    const packed = edgeProjUnrank(rank);
    const pos = [];
    for (let i = 0; i < 6; i++) pos.push((packed >> (4 * i)) & 15);
    for (let m = 0; m < 18; m++) {
      let next = 0;
      for (let i = 0; i < 6; i++) next |= EDGE_POS_MOVE[m][pos[i]] << (4 * i);
      edgeProjMove[rank * 18 + m] = edgeProjRank(next);
    }
  }
  const bfs = (table, startPacked) => {
    table.fill(255);
    const queue = new Int32Array(665280);
    let head = 0;
    let tail = 0;
    const start = edgeProjRank(startPacked);
    table[start] = 0;
    queue[tail++] = start;
    while (head < tail) {
      const idx = queue[head++];
      const d = table[idx] + 1;
      const base = idx * 18;
      for (let m = 0; m < 18; m++) {
        const nidx = edgeProjMove[base + m];
        if (table[nidx] === 255) {
          table[nidx] = d;
          queue[tail++] = nidx;
        }
      }
    }
  };
  bfs(edgeDistA, 0 | (1 << 4) | (2 << 8) | (3 << 12) | (4 << 16) | (5 << 20));
  bfs(edgeDistB, 6 | (7 << 4) | (8 << 8) | (9 << 12) | (10 << 16) | (11 << 20));
}

function buildCornerDist() {
  cornerDist.fill(255);
  const queue = new Int32Array(40320);
  let head = 0;
  let tail = 0;
  cornerDist[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const idx = queue[head++];
    const d = cornerDist[idx] + 1;
    const base = idx * 18;
    for (let m = 0; m < 18; m++) {
      const nidx = cornerMove[base + m];
      if (cornerDist[nidx] === 255) {
        cornerDist[nidx] = d;
        queue[tail++] = nidx;
      }
    }
  }
}

// Distance of the (corner permutation, slice) projection under all 18
// moves: a joint lower bound that sees corner/slice interaction the
// separate corner and slice bounds miss.
function buildCornerSliceDist() {
  cornerSliceDist.fill(255);
  const queue = new Int32Array(40320 * 495);
  let head = 0;
  let tail = 0;
  cornerSliceDist[SLICE_SOLVED] = 0;
  queue[tail++] = SLICE_SOLVED;
  while (head < tail) {
    const idx = queue[head++];
    const d = cornerSliceDist[idx] + 1;
    const cornerPerm = (idx / 495) | 0;
    const slice = idx % 495;
    const cornerBase = cornerPerm * 18;
    const sliceBase = slice * 18;
    for (let m = 0; m < 18; m++) {
      const nidx = cornerMove[cornerBase + m] * 495 + sliceMove[sliceBase + m];
      if (cornerSliceDist[nidx] === 255) {
        cornerSliceDist[nidx] = d;
        queue[tail++] = nidx;
      }
    }
  }
}

// Distance of the corner subproblem (corner permutation and twist
// jointly) under all 18 moves, capped at 11: states deeper than that
// store 11, still a valid lower bound. Built by scanning the table once
// per depth layer, which needs no queue and keeps the inner loop tight.
// This joint bound is the strongest single component of the search's
// lower bound: it sees corner permutation and orientation together.
function buildCornerTwistDist() {
  cornerTwistDist.fill(255);
  cornerTwistDist[0] = 0;
  const ncpBase = new Int32Array(18);
  for (let d = 0; d < 11; d++) {
    for (let cp = 0; cp < 40320; cp++) {
      const cornerBase = cp * 18;
      for (let m = 0; m < 18; m++) ncpBase[m] = cornerMove[cornerBase + m] * 2187;
      const rowBase = cp * 2187;
      for (let tw = 0; tw < 2187; tw++) {
        if (cornerTwistDist[rowBase + tw] !== d) continue;
        const twistBase = tw * 18;
        for (let m = 0; m < 18; m++) {
          const nidx = ncpBase[m] + twistMove[twistBase + m];
          if (cornerTwistDist[nidx] === 255) cornerTwistDist[nidx] = d + 1;
        }
      }
    }
  }
  for (let i = 0; i < cornerTwistDist.length; i++) {
    if (cornerTwistDist[i] === 255) cornerTwistDist[i] = 11;
  }
}

function buildTwistFlip() {
  twistFlipPrune.fill(255);
  const queue = new Int32Array(2187 * 2048);
  let head = 0;
  let tail = 0;
  twistFlipPrune[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const idx = queue[head++];
    const d = twistFlipPrune[idx] + 1;
    const twist = (idx / 2048) | 0;
    const flip = idx % 2048;
    const twistBase = twist * 18;
    const flipBase = flip * 18;
    for (let m = 0; m < 18; m++) {
      const nidx = twistMove[twistBase + m] * 2048 + flipMove[flipBase + m];
      if (twistFlipPrune[nidx] === 255) {
        twistFlipPrune[nidx] = d;
        queue[tail++] = nidx;
      }
    }
  }
}

function bfsPhase1(table, coordMove, coordCount) {
  table.fill(255);
  const queue = new Int32Array(coordCount * 495);
  let head = 0;
  let tail = 0;
  const start = SLICE_SOLVED;
  table[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const idx = queue[head++];
    const d = table[idx] + 1;
    const coord = (idx / 495) | 0;
    const slice = idx % 495;
    const coordBase = coord * 18;
    const sliceBase = slice * 18;
    for (let m = 0; m < 18; m++) {
      const nidx = coordMove[coordBase + m] * 495 + sliceMove[sliceBase + m];
      if (table[nidx] === 255) {
        table[nidx] = d;
        queue[tail++] = nidx;
      }
    }
  }
}

function bfsPhase2(table, permMove, permStride, permCount, cornerStyle) {
  table.fill(255);
  const queue = new Int32Array(permCount * 24);
  let head = 0;
  let tail = 0;
  table[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const idx = queue[head++];
    const d = table[idx] + 1;
    const perm = (idx / 24) | 0;
    const slicePerm = idx % 24;
    const permBase = perm * permStride;
    const sliceBase = slicePerm * 10;
    for (let pi = 0; pi < 10; pi++) {
      const nextPerm = cornerStyle ? permMove[permBase + P2_MOVES[pi]] : permMove[permBase + pi];
      const nidx = nextPerm * 24 + slicePermMove[sliceBase + pi];
      if (table[nidx] === 255) {
        table[nidx] = d;
        queue[tail++] = nidx;
      }
    }
  }
}

function buildPruningTables() {
  bfsPhase1(twistSlicePrune, twistMove, 2187);
  bfsPhase1(flipSlicePrune, flipMove, 2048);
  buildTwistFlip();
  bfsPhase2(cornerSlicePrune, cornerMove, 18, 40320, true);
  bfsPhase2(udEdgeSlicePrune, udEdgeMove, 10, 40320, false);
  buildCornerDist();
  buildCornerSliceDist();
  buildCornerTwistDist();
  buildEdgeProjTables();
  buildPhase2GoalTable();
}

// The phase-1 heuristic: the largest of the three pairwise exact distances.
function phase1Heuristic(twist, flip, slice) {
  const a = twistSlicePrune[twist * 495 + slice];
  const b = flipSlicePrune[flip * 495 + slice];
  const c = twistFlipPrune[twist * 2048 + flip];
  return Math.max(a, b, c);
}

// ------------------------------------------------------------------- search
// Work is budgeted in counted search nodes. The counter and the incumbent
// below are the only state the search decisions depend on, so the program's
// output is a pure function of its input.

let nodes = 0;
let nodeLimit = Infinity;
let aborted = false;
let best = Infinity;
let bestMoves = null;

const p1Path = new Int8Array(40);
const p2Path = new Int8Array(40);
let p2FoundLen = -1;

// Phase-2 meet-in-the-middle table: every subgroup state within seven
// moves of solved, with a shortest finish encoded as base-10 digits of
// phase-2 move indexes. Stored in an open-addressing hash over typed
// arrays keyed by (cornerPerm, udEdgePerm) with slicePerm packed into the
// value. A dive then only searches the moves before the table takes over,
// which makes rejecting a leaf far cheaper than a plain bounded dive.
const P2_INV = [2, 1, 0, 5, 4, 3, 6, 7, 8, 9];
const P2_GOAL_DEPTH = 7;
let p2GoalKeys = null;
let p2GoalVals = null;
let p2GoalMask = 0;

function p2GoalLookup(cornerPerm, udEdgePerm, slicePerm) {
  const key2 = cornerPerm * 40320 + udEdgePerm;
  let h = ((Math.imul(key2, 2654435761) >>> 0) ^ (slicePerm * 40503)) & p2GoalMask;
  while (true) {
    const k = p2GoalKeys[h];
    if (k === 0) return -1;
    if (k === key2 + 1) {
      const v = p2GoalVals[h];
      if ((v >>> 27) === slicePerm) return v;
    }
    h = (h + 1) & p2GoalMask;
  }
}

function buildPhase2GoalTable() {
  const cap = 1 << 22;
  p2GoalMask = cap - 1;
  p2GoalKeys = new Uint32Array(cap);
  p2GoalVals = new Uint32Array(cap);
  const insert = (key2, val) => {
    const sp = val >>> 27;
    let h = ((Math.imul(key2, 2654435761) >>> 0) ^ (sp * 40503)) & p2GoalMask;
    while (p2GoalKeys[h] !== 0) h = (h + 1) & p2GoalMask;
    p2GoalKeys[h] = key2 + 1;
    p2GoalVals[h] = val;
  };
  insert(0, 0);
  let frontier = [[0, 0, 0]]; // key2, slicePerm, code
  for (let depth = 0; depth < P2_GOAL_DEPTH; depth++) {
    const next = [];
    for (const [key2, sp, code] of frontier) {
      const cp = (key2 / 40320) | 0;
      const ep = key2 % 40320;
      for (let pi = 0; pi < 10; pi++) {
        const ncp = cornerMove[cp * 18 + P2_MOVES[pi]];
        const nep = udEdgeMove[ep * 10 + pi];
        const nsp = slicePermMove[sp * 10 + pi];
        if (p2GoalLookup(ncp, nep, nsp) >= 0) continue;
        const ncode = P2_INV[pi] + 10 * code;
        insert(ncp * 40320 + nep, nsp * 134217728 + ncode * 8 + (depth + 1));
        next.push([ncp * 40320 + nep, nsp, ncode]);
      }
    }
    frontier = next;
  }
}

// A phase-2 finish of a subgroup state within maxLen moves, or -1 when
// none exists. firstFace >= 0 restricts the opening move to that face (used
// to look for a finish whose first move merges with phase 1's last move).
// The dive is complete within its bound and returns the shortest finish:
// nodes within table range of solved are answered by the goal table, and
// the depth-first search above them prunes only nodes that cannot beat
// the best finish found so far.
const p2BestPath = new Int8Array(40);

function phase2Finish(cornerPerm, udEdgePerm, slicePerm, maxLen, firstFace) {
  p2FoundLen = -1;
  diveMITM(0, cornerPerm, udEdgePerm, slicePerm, -1, maxLen, firstFace, maxLen + 1);
  if (p2FoundLen >= 0) {
    for (let i = 0; i < p2FoundLen; i++) p2Path[i] = p2BestPath[i];
  }
  return p2FoundLen;
}

function diveMITM(depth, cornerPerm, udEdgePerm, slicePerm, prevFace, bound, firstFace, bestFound) {
  nodes++;
  if (nodes > nodeLimit) {
    aborted = true;
    return bestFound;
  }
  const remaining = bound - depth;
  if (remaining <= P2_GOAL_DEPTH && !(depth === 0 && firstFace >= 0)) {
    const v = p2GoalLookup(cornerPerm, udEdgePerm, slicePerm);
    if (v < 0) return bestFound;
    const rest = v % 134217728;
    const dist = rest % 8;
    const total = depth + dist;
    if (total < bestFound) {
      let code = (rest / 8) | 0;
      for (let i = 0; i < depth; i++) p2BestPath[i] = p2Path[i];
      for (let i = 0; i < dist; i++) {
        p2BestPath[depth + i] = P2_MOVES[code % 10];
        code = (code / 10) | 0;
      }
      p2FoundLen = total;
      bestFound = total;
    }
    return bestFound;
  }
  const h = Math.max(
    cornerSlicePrune[cornerPerm * 24 + slicePerm],
    udEdgeSlicePrune[udEdgePerm * 24 + slicePerm],
  );
  if (depth + h >= bestFound) return bestFound;
  const order = dfs2.orderStack[depth];
  const childH = dfs2.childHStack[depth];
  let count = 0;
  for (let pi = 0; pi < 10; pi++) {
    const m = P2_MOVES[pi];
    const face = FACE_OF[m];
    if (depth === 0 && firstFace >= 0 && face !== firstFace) continue;
    if (face === prevFace) continue;
    if (prevFace >= 0 && face % 3 === prevFace % 3 && face < prevFace) continue;
    const nSlice = slicePermMove[slicePerm * 10 + pi];
    const ch = Math.max(
      cornerSlicePrune[cornerMove[cornerPerm * 18 + m] * 24 + nSlice],
      udEdgeSlicePrune[udEdgeMove[udEdgePerm * 10 + pi] * 24 + nSlice],
    );
    if (depth + 1 + ch >= bestFound) continue;
    let j = count++;
    while (j > 0 && childH[j - 1] > ch) {
      order[j] = order[j - 1];
      childH[j] = childH[j - 1];
      j--;
    }
    order[j] = pi;
    childH[j] = ch;
  }
  for (let k = 0; k < count; k++) {
    const pi = order[k];
    const m = P2_MOVES[pi];
    p2Path[depth] = m;
    bestFound = diveMITM(depth + 1, cornerMove[cornerPerm * 18 + m], udEdgeMove[udEdgePerm * 10 + pi], slicePermMove[slicePerm * 10 + pi], FACE_OF[m], bound, firstFace, bestFound);
    if (aborted) return bestFound;
  }
  return bestFound;
}

// The shortest phase-2 finish within maxLen. The meet-in-the-middle dive
// already returns the shortest finish inside its bound, so one call is
// exact. Used once per cube for the guaranteed first solution.
function phase2Exact(cornerPerm, udEdgePerm, slicePerm, maxLen) {
  return phase2Finish(cornerPerm, udEdgePerm, slicePerm, maxLen, -1);
}

function dfs2(depth, cornerPerm, udEdgePerm, slicePerm, prevFace, bound, firstFace) {
  nodes++;
  if (nodes > nodeLimit) {
    aborted = true;
    return false;
  }
  if (cornerPerm === 0 && udEdgePerm === 0 && slicePerm === 0) {
    p2FoundLen = depth;
    return true;
  }
  const h = Math.max(
    cornerSlicePrune[cornerPerm * 24 + slicePerm],
    udEdgeSlicePrune[udEdgePerm * 24 + slicePerm],
  );
  if (depth + h > bound) return false;
  // Candidate moves, best child heuristic first (insertion order over at
  // most ten moves, in per-depth scratch arrays).
  const order = dfs2.orderStack[depth];
  const childH = dfs2.childHStack[depth];
  let count = 0;
  for (let pi = 0; pi < 10; pi++) {
    const m = P2_MOVES[pi];
    const face = FACE_OF[m];
    if (depth === 0 && firstFace >= 0 && face !== firstFace) continue;
    if (face === prevFace) continue;
    if (prevFace >= 0 && face % 3 === prevFace % 3 && face < prevFace) continue;
    const nSlice = slicePermMove[slicePerm * 10 + pi];
    const ch = Math.max(
      cornerSlicePrune[cornerMove[cornerPerm * 18 + m] * 24 + nSlice],
      udEdgeSlicePrune[udEdgeMove[udEdgePerm * 10 + pi] * 24 + nSlice],
    );
    if (depth + 1 + ch > bound) continue;
    let j = count++;
    while (j > 0 && childH[j - 1] > ch) {
      order[j] = order[j - 1];
      childH[j] = childH[j - 1];
      j--;
    }
    order[j] = pi;
    childH[j] = ch;
  }
  for (let k = 0; k < count; k++) {
    const pi = order[k];
    const m = P2_MOVES[pi];
    p2Path[depth] = m;
    if (dfs2(depth + 1, cornerMove[cornerPerm * 18 + m], udEdgeMove[udEdgePerm * 10 + pi], slicePermMove[slicePerm * 10 + pi], FACE_OF[m], bound, firstFace)) {
      return true;
    }
    if (aborted) return false;
  }
  return false;
}
dfs2.orderStack = Array.from({ length: 40 }, () => new Int8Array(10));
dfs2.childHStack = Array.from({ length: 40 }, () => new Int8Array(10));

// Merge neighbouring turns of one face (U U2 -> U', U U' -> nothing, ...).
function simplifyMoves(moves) {
  const stack = [];
  for (const m of moves) {
    const face = FACE_OF[m];
    const units = (m % 3) + 1;
    if (stack.length > 0 && stack[stack.length - 1].face === face) {
      const total = (stack.pop().units + units) % 4;
      if (total !== 0) stack.push({ face, units: total });
    } else {
      stack.push({ face, units });
    }
  }
  return stack.map((s) => s.face * 3 + (s.units - 1));
}

// A solution found in a view's coordinates, translated back to the cube as
// given: undo the viewpoint rotation, then undo the inversion if any.
function convertView(moves, view) {
  let out = view.mirror ? moves.map(mirrorMove) : moves;
  out = out.map((m) => view.faceMapInv[FACE_OF[m]] * 3 + (m % 3));
  if (view.inv) {
    out = out.reverse().map((m) => FACE_OF[m] * 3 + (2 - (m % 3)));
  }
  return out;
}

// The strongest lower bound on the moves still needed from a state: the
// phase-1 distance, the corner distance, the joint corner/slice distance,
// and the two edge-projection distances. Every component is an exact
// breadth-first distance of a projection, so the maximum never overestimates.
function totalLB(twist, flip, slice, cornerPerm, edgeA, edgeB) {
  return Math.max(
    phase1Heuristic(twist, flip, slice),
    cornerTwistDist[cornerPerm * 2187 + twist],
    edgeDistA[edgeA],
    edgeDistB[edgeB],
    cornerSliceDist[cornerPerm * 495 + slice],
  );
}

let foundT = false;

// The path in p1Path reaches the subgroup at this depth: finish it with an
// optimal phase 2 that fits the total bound T. Returns true when a complete
// solution within T was found (the incumbent is updated and the search
// unwinds).
function processLeafT(depth, view, T) {
  if (depth === 0) {
    best = 0;
    bestMoves = [];
    foundT = true;
    return true;
  }
  let cubie = view.cubie;
  for (let i = 0; i < depth; i++) cubie = compose(cubie, MOVES[p1Path[i]]);
  const cornerPerm = cornerPermOf(cubie.cp);
  const udEdgePerm = udEdgePermOf(cubie.ep);
  const slicePerm = slicePermOf(cubie.ep);
  const h2 = Math.max(
    cornerSlicePrune[cornerPerm * 24 + slicePerm],
    udEdgeSlicePrune[udEdgePerm * 24 + slicePerm],
  );
  const maxLen2 = T - depth;
  if (h2 > maxLen2) return false;
  const len2 = phase2Exact(cornerPerm, udEdgePerm, slicePerm, maxLen2);
  if (len2 < 0) return false;
  const combined = [];
  for (let i = 0; i < depth; i++) combined.push(p1Path[i]);
  for (let i = 0; i < len2; i++) combined.push(p2Path[i]);
  const cand = simplifyMoves(combined);
  if (cand.length < best) {
    best = cand.length;
    bestMoves = convertView(cand, view);
  }
  if (len2 > 0 && FACE_OF[p2Path[0]] !== FACE_OF[p1Path[depth - 1]]) {
    const len2b = phase2Finish(cornerPerm, udEdgePerm, slicePerm, len2, FACE_OF[p1Path[depth - 1]]);
    if (len2b >= 0) {
      const combined2 = [];
      for (let i = 0; i < depth; i++) combined2.push(p1Path[i]);
      for (let i = 0; i < len2b; i++) combined2.push(p2Path[i]);
      const cand2 = simplifyMoves(combined2);
      if (cand2.length < best) {
        best = cand2.length;
        bestMoves = convertView(cand2, view);
      }
    }
  }
  foundT = true;
  return true;
}

// The improvement search runs many walks. A walk is one view (axis,
// inversion, mirror) of the cube after a short pre-move sequence of U/D
// turns. A solution for the pre-moved cube, prefixed by the pre-moves,
// solves the cube itself, and the pre-moves shift which phase-1 length
// the winning decomposition sits at: a decomposition needing a deep
// phase-1 walk on the plain cube often sits at a shallow level of a
// pre-moved walk, where the walk is far smaller.
//
// Each walk enumerates phase-1 solutions by increasing length. Subgroup
// states met during a level are gathered into batches and finished in
// order of their phase-2 lower bound with meet-in-the-middle dives, so
// the leaves most likely to beat the incumbent get finished first. The
// enumeration is an explicit-stack depth-first walk, so a budget slice
// can stop it mid-level and the next slice resumes where it stopped.
// Nodes are pruned by the phase-1 tables against the level length and by
// the incumbent against the lower bound on the moves still needed (the
// pre-move length minus the one move a boundary merge can save). A walk
// that exhausts every level that could beat the incumbent proves it
// optimal.
const leafEp = new Array(12);

function collectLeaf1(depth, cornerPerm, edgeA, edgeB, walk) {
  const packedA = edgeProjUnrank(edgeA);
  const packedB = edgeProjUnrank(edgeB);
  for (let i = 0; i < 6; i++) {
    leafEp[(packedA >> (4 * i)) & 15] = i;
    leafEp[(packedB >> (4 * i)) & 15] = 6 + i;
  }
  const udEdgePerm = permRank(leafEp.slice(0, 8));
  const slicePerm = permRank(leafEp.slice(8).map((x) => x - 8));
  const h2 = Math.max(
    cornerSlicePrune[cornerPerm * 24 + slicePerm],
    udEdgeSlicePrune[udEdgePerm * 24 + slicePerm],
  );
  if (depth + h2 + walk.offset >= best) return;
  walk.leafBatch.push({
    h2,
    cornerPerm,
    udEdgePerm,
    slicePerm,
    path: Array.from(walk.stack.path.subarray(0, depth)),
  });
  if (walk.leafBatch.length >= 1024 && !aborted) processBatch1(walk, depth);
}

// Finish every gathered leaf against the incumbent. Returns true when the
// whole batch was processed; on a budget abort the unprocessed leaves stay
// gathered and false is returned.
function processBatch1(walk, d1) {
  walk.leafBatch.sort((a, b) => a.h2 - b.h2);
  let idx = 0;
  while (idx < walk.leafBatch.length) {
    if (aborted) break;
    const leaf = walk.leafBatch[idx];
    const maxLen2 = best - d1 - walk.premoveLen;
    if (leaf.h2 > maxLen2) {
      idx++;
      continue;
    }
    const len2 = phase2Finish(leaf.cornerPerm, leaf.udEdgePerm, leaf.slicePerm, maxLen2, -1);
    if (aborted) break;
    if (len2 >= 0) {
      const combined = leaf.path.slice();
      for (let i = 0; i < len2; i++) combined.push(p2Path[i]);
      const cand = simplifyMoves(walk.premove.concat(convertView(combined, walk)));
      if (cand.length < best) {
        best = cand.length;
        bestMoves = cand;
      }
      if (len2 > 0 && d1 > 0 && FACE_OF[p2Path[0]] !== FACE_OF[leaf.path[d1 - 1]]) {
        const len2b = phase2Finish(leaf.cornerPerm, leaf.udEdgePerm, leaf.slicePerm, maxLen2 + 1, FACE_OF[leaf.path[d1 - 1]]);
        if (aborted) break;
        if (len2b >= 0) {
          const combined2 = leaf.path.slice();
          for (let i = 0; i < len2b; i++) combined2.push(p2Path[i]);
          const cand2 = simplifyMoves(walk.premove.concat(convertView(combined2, walk)));
          if (cand2.length < best) {
            best = cand2.length;
            bestMoves = cand2;
          }
        }
      }
    }
    idx++;
  }
  walk.leafBatch = walk.leafBatch.slice(idx);
  return walk.leafBatch.length === 0 && !aborted;
}

function initLevel(walk, d1) {
  walk.levelD1 = d1;
  walk.stackDepth = 0;
  walk.stack = {
    tw: new Uint16Array(40),
    fl: new Uint16Array(40),
    sl: new Uint16Array(40),
    cp: new Uint16Array(40),
    eA: new Uint32Array(40),
    eB: new Uint32Array(40),
    prevFace: new Int8Array(40),
    nextM: new Int8Array(40),
    fresh: new Uint8Array(40),
    path: new Int8Array(40),
  };
  const st = walk.stack;
  st.tw[0] = walk.twist;
  st.fl[0] = walk.flip;
  st.sl[0] = walk.slice;
  st.cp[0] = walk.cornerPerm;
  st.eA[0] = walk.edgeA;
  st.eB[0] = walk.edgeB;
  st.prevFace[0] = -1;
  st.nextM[0] = 0;
  st.fresh[0] = 1;
  walk.leafBatch = [];
}

function enumLevel(walk) {
  const d1 = walk.levelD1;
  if (walk.stackDepth < 0) {
    // The walk finished earlier; only gathered leaves may remain.
    return processBatch1(walk, d1);
  }
  const st = walk.stack;
  let depth = walk.stackDepth;
  while (depth >= 0) {
    if (st.fresh[depth]) {
      nodes++;
      if (nodes > nodeLimit) {
        aborted = true;
        walk.stackDepth = depth;
        return false;
      }
      st.fresh[depth] = 0;
      const tw = st.tw[depth];
      const fl = st.fl[depth];
      const sl = st.sl[depth];
      let h1 = twistSlicePrune[tw * 495 + sl];
      const fs = flipSlicePrune[fl * 495 + sl];
      if (fs > h1) h1 = fs;
      const tf = twistFlipPrune[tw * 2048 + fl];
      if (tf > h1) h1 = tf;
      if (depth + h1 > d1) {
        depth--;
        continue;
      }
      if (depth === d1) {
        collectLeaf1(depth, st.cp[depth], st.eA[depth], st.eB[depth], walk);
        depth--;
        continue;
      }
      let lb = h1;
      const cd = cornerTwistDist[st.cp[depth] * 2187 + tw];
      if (cd > lb) lb = cd;
      const ea = edgeDistA[st.eA[depth]];
      if (ea > lb) lb = ea;
      const eb = edgeDistB[st.eB[depth]];
      if (eb > lb) lb = eb;
      const cs = cornerSliceDist[st.cp[depth] * 495 + sl];
      if (cs > lb) lb = cs;
      if (depth + lb + walk.offset >= best) {
        depth--;
        continue;
      }
    }
    let pushed = false;
    while (st.nextM[depth] < 18) {
      const m = st.nextM[depth]++;
      const face = FACE_OF[m];
      const prevFace = st.prevFace[depth];
      if (face === prevFace) continue;
      if (prevFace >= 0 && face % 3 === prevFace % 3 && face < prevFace) continue;
      st.path[depth] = m;
      const nd = depth + 1;
      st.tw[nd] = twistMove[st.tw[depth] * 18 + m];
      st.fl[nd] = flipMove[st.fl[depth] * 18 + m];
      st.sl[nd] = sliceMove[st.sl[depth] * 18 + m];
      st.cp[nd] = cornerMove[st.cp[depth] * 18 + m];
      st.eA[nd] = edgeProjMove[st.eA[depth] * 18 + m];
      st.eB[nd] = edgeProjMove[st.eB[depth] * 18 + m];
      st.prevFace[nd] = face;
      st.nextM[nd] = 0;
      st.fresh[nd] = 1;
      depth = nd;
      pushed = true;
      break;
    }
    if (!pushed) depth--;
  }
  walk.stackDepth = -1;
  return processBatch1(walk, d1);
}

// The guaranteed first solution: iterative deepening on the phase-1
// heuristic alone finds a shortest phase-1 solution, and an optimal phase 2
// finishes it. Phase 1 never needs more than 12 moves and phase 2 never
// more than 18, so this always answers, and quickly.
function fallbackSolve(view) {
  for (let bound = view.h1; bound <= 12; bound++) {
    foundT = false;
    dfsH1(0, view.twist, view.flip, view.slice, -1, bound, view);
    if (foundT) return;
  }
}

function dfsH1(depth, twist, flip, slice, prevFace, bound, view) {
  nodes++;
  const h1 = phase1Heuristic(twist, flip, slice);
  if (depth + h1 > bound) return;
  if (h1 === 0) {
    processLeafT(depth, view, depth + 20);
    return;
  }
  const s = h1Scratch[depth];
  let count = 0;
  for (let m = 0; m < 18; m++) {
    const face = FACE_OF[m];
    if (face === prevFace) continue;
    if (prevFace >= 0 && face % 3 === prevFace % 3 && face < prevFace) continue;
    const nTwist = twistMove[twist * 18 + m];
    const nFlip = flipMove[flip * 18 + m];
    const nSlice = sliceMove[slice * 18 + m];
    const nH1 = phase1Heuristic(nTwist, nFlip, nSlice);
    if (depth + 1 + nH1 > bound) continue;
    let j = count++;
    while (j > 0 && s.lb[j - 1] > nH1) {
      s.m[j] = s.m[j - 1];
      s.tw[j] = s.tw[j - 1];
      s.fl[j] = s.fl[j - 1];
      s.sl[j] = s.sl[j - 1];
      s.lb[j] = s.lb[j - 1];
      j--;
    }
    s.m[j] = m;
    s.tw[j] = nTwist;
    s.fl[j] = nFlip;
    s.sl[j] = nSlice;
    s.lb[j] = nH1;
  }
  for (let k = 0; k < count; k++) {
    p1Path[depth] = s.m[k];
    dfsH1(depth + 1, s.tw[k], s.fl[k], s.sl[k], FACE_OF[s.m[k]], bound, view);
    if (foundT) return;
  }
}
const h1Scratch = Array.from({ length: 16 }, () => ({
  m: new Int8Array(18),
  tw: new Uint16Array(18),
  fl: new Uint16Array(18),
  sl: new Uint16Array(18),
  lb: new Int8Array(18),
}));

// The improving loop: walks take turns enumerating phase-1 levels of
// increasing length, in order of decreasing effective lower bound (the
// walk's root bound plus its pre-move offset). A walk that exhausts every
// level that could beat the incumbent proves it optimal: a solution in
// any coordinates maps to one in this walk's, through some level below
// the incumbent. Levels resume across budget slices, so no enumeration
// work is repeated.
function improveLoop(state) {
  const ordered = state.ordered;
  const rootLB = state.rootLB;
  while (best > rootLB) {
    // Walks advance in lockstep by effective level (phase-1 length plus
    // pre-move offset): shallow levels of every walk are cheap and find
    // easy improvements first, and the budget flows to deeper levels
    // only as the shallow ones complete. Among walks at the same
    // effective level, the strongest root bound goes first.
    let walk = null;
    for (const w of ordered) {
      if (w.nextD1 + w.offset >= best) {
        w.proven = true;
        state.proven = true;
        break;
      }
      if (
        walk === null ||
        w.nextD1 + w.offset < walk.nextD1 + walk.offset ||
        (w.nextD1 + w.offset === walk.nextD1 + walk.offset && w.effLB > walk.effLB)
      ) {
        walk = w;
      }
    }
    if (state.proven) break;
    if (walk === null) break;
    const remainingBudget = nodeLimit - nodes;
    if (remainingBudget <= 0) return;
    if (walk.levelD1 !== walk.nextD1) initLevel(walk, walk.nextD1);
    const savedLimit = nodeLimit;
    nodeLimit = Math.min(savedLimit, nodes + Math.max(2000000, Math.floor(remainingBudget / 3)));
    aborted = false;
    const done = enumLevel(walk);
    nodeLimit = savedLimit;
    aborted = false;
    if (done) walk.nextD1++;
  }
  if (best <= rootLB) state.proven = true;
}

// --------------------------------------------------------------------- views
const VIEW_DEFS = [
  { axis: -1, dir: 0, inv: false, mirror: false },
  { axis: 0, dir: 1, inv: false, mirror: false },
  { axis: 2, dir: 1, inv: false, mirror: false },
  { axis: -1, dir: 0, inv: true, mirror: false },
  { axis: 0, dir: 1, inv: true, mirror: false },
  { axis: 2, dir: 1, inv: true, mirror: false },
  { axis: -1, dir: 0, inv: false, mirror: true },
  { axis: 0, dir: 1, inv: false, mirror: true },
  { axis: 2, dir: 1, inv: false, mirror: true },
  { axis: -1, dir: 0, inv: true, mirror: true },
  { axis: 0, dir: 1, inv: true, mirror: true },
  { axis: 2, dir: 1, inv: true, mirror: true },
];

function buildViews(cubie) {
  return VIEW_DEFS.map((def) => {
    let c = def.inv ? inverseCubie(cubie) : cubie;
    const faceMapInv = [0, 1, 2, 3, 4, 5];
    if (def.axis >= 0) {
      c = rotateViewCubie(c, def.axis, def.dir);
      for (let f = 0; f < 6; f++) faceMapInv[faceAfterRotation(f, def.axis, def.dir)] = f;
    }
    if (def.mirror) c = reflectCubie(c);
    const twist = twistOf(c.co);
    const flip = flipOf(c.eo);
    const slice = sliceOf(c.ep);
    const h1 = phase1Heuristic(twist, flip, slice);
    const posOfEdge = new Array(12);
    for (let i = 0; i < 12; i++) posOfEdge[c.ep[i]] = i;
    let packedA = 0;
    let packedB = 0;
    for (let i = 0; i < 6; i++) {
      packedA |= posOfEdge[i] << (4 * i);
      packedB |= posOfEdge[6 + i] << (4 * i);
    }
    return {
      cubie: c,
      faceMapInv,
      inv: def.inv,
      mirror: def.mirror,
      twist,
      flip,
      slice,
      h1,
      cornerPerm: cornerPermOf(c.cp),
      edgeA: edgeProjRank(packedA),
      edgeB: edgeProjRank(packedB),
      nextD1: h1,
      levelD1: -1,
      proven: false,
    };
  });
}

// One cube's solver state: its twelve views ordered by lower bound, the
// guaranteed first solution, and the incumbent. The improvement search can
// be resumed across budget slices, which the main loop uses to spend a
// second pass on the cubes with the most headroom left.
// Pre-move sequences: the identity, the six U/D turns, and the nine
// U-turn/D-turn pairs (U and D turns commute, so pairs need no other
// orderings).
const PREMOVES = [[]];
for (const u of [0, 1, 2, 9, 10, 11]) PREMOVES.push([u]);
for (const u of [0, 1, 2]) for (const d of [9, 10, 11]) PREMOVES.push([u, d]);

function makeSolver(cubie) {
  best = Infinity;
  bestMoves = null;
  aborted = false;
  // The guaranteed first solution is never budget-cut: every cube must end
  // with a valid answer however the budget is spent later.
  nodeLimit = Infinity;
  fallbackSolve(buildViews(cubie)[0]);
  aborted = false;
  let rootLB = 0;
  const walks = [];
  for (let pi = 0; pi < PREMOVES.length; pi++) {
    const premove = PREMOVES[pi];
    let premoved = cubie;
    for (const m of premove) premoved = compose(premoved, MOVES[m]);
    const views = buildViews(premoved);
    for (let vi = 0; vi < views.length; vi++) {
      const view = views[vi];
      const lb = totalLB(view.twist, view.flip, view.slice, view.cornerPerm, view.edgeA, view.edgeB);
      if (pi === 0 && lb > rootLB) rootLB = lb;
      const offset = premove.length > 0 ? premove.length - 1 : 0;
      walks.push({
        ...view,
        premove,
        premoveLen: premove.length,
        offset,
        effLB: lb + offset,
        order: pi * 100 + vi,
        nextD1: view.h1,
        levelD1: -1,
        proven: false,
        leafBatch: [],
      });
    }
  }
  const ordered = walks.sort((a, b) => b.effLB - a.effLB || a.premoveLen - b.premoveLen || a.order - b.order);
  return { ordered, rootLB, best, bestMoves, proven: best <= rootLB };
}

function improveSolver(state, budgetSlice) {
  if (state.proven || budgetSlice <= 0) return;
  best = state.best;
  bestMoves = state.bestMoves;
  aborted = false;
  nodeLimit = nodes + budgetSlice;
  improveLoop(state);
  state.best = best;
  state.bestMoves = bestMoves;
}

function solveCube(cubie, budgetSlice) {
  const startNodes = nodes;
  const state = makeSolver(cubie);
  improveSolver(state, budgetSlice - (nodes - startNodes));
  return state.bestMoves;
}

// ---------------------------------------------------------------------- main
const TOTAL_NODES = 50000000;

function moveName(m) {
  return FACES[FACE_OF[m]] + (m % 3 === 0 ? '' : m % 3 === 1 ? '2' : "'");
}

buildMoveTables();
buildPruningTables();

const ids = readdirSync(IN_DIR).sort();
const cubes = ids.map((id) => fromFacelets(readFileSync(join(IN_DIR, id, 'cube.txt'), 'utf8').trim()));

// Two passes over the cubes: the first spends most of the budget evenly,
// the second spends what is left on the cubes whose incumbent still sits
// furthest above its lower bound. Unspent budget from a cube that proves
// its optimum carries over to the next.
const states = cubes.map((cubie) => makeSolver(cubie));
let passRemaining = Math.floor(TOTAL_NODES * 0.6) - nodes;
for (let i = 0; i < states.length; i++) {
  const slice = Math.floor(passRemaining / (states.length - i));
  const before = nodes;
  improveSolver(states[i], slice);
  passRemaining -= nodes - before;
}
const secondPass = states
  .map((state, i) => ({ state, i, headroom: state.best - state.rootLB }))
  .filter((x) => !x.state.proven)
  .sort((a, b) => b.headroom - a.headroom || a.i - b.i);
let remaining = TOTAL_NODES - nodes;
for (let k = 0; k < secondPass.length; k++) {
  const slice = Math.floor(remaining / (secondPass.length - k));
  const before = nodes;
  improveSolver(secondPass[k].state, slice);
  remaining -= nodes - before;
}
for (let i = 0; i < ids.length; i++) {
  mkdirSync(join(OUT_DIR, ids[i]), { recursive: true });
  writeFileSync(join(OUT_DIR, ids[i], 'solution.txt'), (states[i].bestMoves ?? []).map(moveName).join(' ') + '\n');
}
