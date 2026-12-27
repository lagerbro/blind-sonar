export const TILE = 40;
export const COLS = 26;
export const ROWS = 14;
export const N_CELLS = COLS * ROWS;
export const WORLD_W = COLS * TILE;
export const WORLD_H = ROWS * TILE;
const CHUNKS_PER_FACE = 4; // 10px micro-segments on 40px tiles
const INF_DIST = 0xffff;

export function randomSeed() {
  const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  let s = '';
  for (let i = 0; i < 6; i++) s += chars[Math.floor(Math.random() * chars.length)];
  return s;
}

function hashSeed(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function openNeighborCount(grid, c, r) {
  let n = 0;
  if (r > 0 && grid[r - 1][c] !== 1) n++;
  if (r < ROWS - 1 && grid[r + 1][c] !== 1) n++;
  if (c > 0 && grid[r][c - 1] !== 1) n++;
  if (c < COLS - 1 && grid[r][c + 1] !== 1) n++;
  return n;
}

// Reusable scratch queue for fast zero-allocation BFS
const _bfsQ = new Int16Array(N_CELLS);
const _bfsDist = new Int16Array(N_CELLS);

function buildBfsRaw(grid, sc, sr) {
  const dist = new Int16Array(N_CELLS);
  dist.fill(-1);
  const start = sr * COLS + sc;
  dist[start] = 0;
  _bfsQ[0] = start;
  let head = 0, tail = 1;
  while (head < tail) {
    const cur = _bfsQ[head++];
    const r = (cur / COLS) | 0;
    const c = cur - r * COLS;
    const nd = dist[cur] + 1;
    if (c + 1 < COLS && grid[r][c + 1] !== 1 && dist[cur + 1] === -1) { dist[cur + 1] = nd; _bfsQ[tail++] = cur + 1; }
    if (c > 0 && grid[r][c - 1] !== 1 && dist[cur - 1] === -1) { dist[cur - 1] = nd; _bfsQ[tail++] = cur - 1; }
    if (r + 1 < ROWS && grid[r + 1][c] !== 1 && dist[cur + COLS] === -1) { dist[cur + COLS] = nd; _bfsQ[tail++] = cur + COLS; }
    if (r > 0 && grid[r - 1][c] !== 1 && dist[cur - COLS] === -1) { dist[cur - COLS] = nd; _bfsQ[tail++] = cur - COLS; }
  }
  return dist;
}

// Build flat O(1) APSP tables: distTable[a*N + b] & nextHop[a*N + b]
function buildApspTables(gridU8) {
  const distTable = new Uint16Array(N_CELLS * N_CELLS);
  distTable.fill(INF_DIST);
  const nextHop = new Int16Array(N_CELLS * N_CELLS);
  nextHop.fill(-1);

  for (let s = 0; s < N_CELLS; s++) {
    if (gridU8[s] === 1) continue;
    _bfsDist.fill(-1);
    _bfsDist[s] = 0;
    const rowOff = s * N_CELLS;
    distTable[rowOff + s] = 0;
    nextHop[rowOff + s] = s;
    _bfsQ[0] = s;
    let head = 0, tail = 1;

    while (head < tail) {
      const cur = _bfsQ[head++];
      const d = _bfsDist[cur];
      const nd = d + 1;
      const r = (cur / COLS) | 0;
      const c = cur - r * COLS;
      const firstStepBase = cur === s ? -1 : nextHop[rowOff + cur];

      // Expand 4 neighbors (right, left, down, up)
      if (c + 1 < COLS) {
        const nb = cur + 1;
        if (gridU8[nb] !== 1 && _bfsDist[nb] === -1) {
          _bfsDist[nb] = nd;
          distTable[rowOff + nb] = nd;
          nextHop[rowOff + nb] = firstStepBase === -1 ? nb : firstStepBase;
          _bfsQ[tail++] = nb;
        }
      }
      if (c > 0) {
        const nb = cur - 1;
        if (gridU8[nb] !== 1 && _bfsDist[nb] === -1) {
          _bfsDist[nb] = nd;
          distTable[rowOff + nb] = nd;
          nextHop[rowOff + nb] = firstStepBase === -1 ? nb : firstStepBase;
          _bfsQ[tail++] = nb;
        }
      }
      if (r + 1 < ROWS) {
        const nb = cur + COLS;
        if (gridU8[nb] !== 1 && _bfsDist[nb] === -1) {
          _bfsDist[nb] = nd;
          distTable[rowOff + nb] = nd;
          nextHop[rowOff + nb] = firstStepBase === -1 ? nb : firstStepBase;
          _bfsQ[tail++] = nb;
        }
      }
      if (r > 0) {
        const nb = cur - COLS;
        if (gridU8[nb] !== 1 && _bfsDist[nb] === -1) {
          _bfsDist[nb] = nd;
          distTable[rowOff + nb] = nd;
          nextHop[rowOff + nb] = firstStepBase === -1 ? nb : firstStepBase;
          _bfsQ[tail++] = nb;
        }
      }
    }
  }
  return { distTable, nextHop };
}

function generateLayout(index, seed) {
  const rng = mulberry32(hashSeed(`${seed}:S${index}`));
  const grid = Array.from({ length: ROWS }, () => Array(COLS).fill(1));

  // Braided corridor grid WITHOUT guaranteed open perimeter highway
  for (let r = 1; r < ROWS - 1; r++) {
    for (let c = 1; c < COLS - 1; c++) {
      if (r % 2 === 1 && c % 2 === 1) grid[r][c] = 0;
      else if (r % 2 === 1 && rng() < 0.68) grid[r][c] = 0;
      else if (c % 2 === 1 && rng() < 0.62) grid[r][c] = 0;
    }
  }

  // Carve 2-3 small pillar rooms for flanking
  const roomCount = 2 + (rng() < 0.5 ? 1 : 0);
  for (let rm = 0; rm < roomCount; rm++) {
    const rw = 4, rh = 3;
    const rc = 3 + Math.floor(rng() * (COLS - rw - 6));
    const rr = 2 + Math.floor(rng() * (ROWS - rh - 4));
    for (let r = rr; r < rr + rh; r++) {
      for (let c = rc; c < rc + rw; c++) grid[r][c] = 0;
    }
    if (rng() < 0.85) grid[rr + 1][rc + 1 + Math.floor(rng() * 2)] = 1;
  }

  // Remove ~22% interior walls for looping routes
  for (let r = 2; r < ROWS - 2; r++) {
    for (let c = 2; c < COLS - 2; c++) {
      if (grid[r][c] === 1 && rng() < 0.22) grid[r][c] = 0;
    }
  }

  // Break long outer-border runs with ribs while keeping connectivity
  const ribCandidates = [];
  for (let c = 4; c < COLS - 4; c++) {
    if (grid[1][c] === 0 && grid[2][c] === 0) ribCandidates.push([c, 1]);
    if (grid[ROWS - 2][c] === 0 && grid[ROWS - 3][c] === 0) ribCandidates.push([c, ROWS - 2]);
  }
  for (let r = 3; r < ROWS - 3; r++) {
    if (grid[r][1] === 0 && grid[r][2] === 0) ribCandidates.push([1, r]);
    if (grid[r][COLS - 2] === 0 && grid[r][COLS - 3] === 0) ribCandidates.push([COLS - 2, r]);
  }
  for (let i = ribCandidates.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [ribCandidates[i], ribCandidates[j]] = [ribCandidates[j], ribCandidates[i]];
  }
  let ribsPlaced = 0;
  for (let i = 0; i < ribCandidates.length && ribsPlaced < 10; i++) {
    const [c, r] = ribCandidates[i];
    if (grid[r][c] === 1) continue;
    grid[r][c] = 1;
    let seedCell = null;
    for (let rr = 1; rr < ROWS - 1 && !seedCell; rr++) {
      for (let cc = 1; cc < COLS - 1; cc++) {
        if (grid[rr][cc] === 0) { seedCell = [cc, rr]; break; }
      }
    }
    const bfsCheck = seedCell ? buildBfsRaw(grid, seedCell[0], seedCell[1]) : null;
    let ok = !!bfsCheck;
    for (let rr = 1; rr < ROWS - 1 && ok; rr++) {
      for (let cc = 1; cc < COLS - 1; cc++) {
        if (grid[rr][cc] === 0 && bfsCheck[rr * COLS + cc] < 0) { ok = false; break; }
      }
    }
    if (ok) ribsPlaced++;
    else grid[r][c] = 0;
  }

  // Open interior dead-ends
  for (let pass = 0; pass < 2; pass++) {
    for (let r = 2; r < ROWS - 2; r++) {
      for (let c = 2; c < COLS - 2; c++) {
        if (grid[r][c] === 0 && openNeighborCount(grid, c, r) <= 1) {
          const wn = [];
          if (r > 1 && grid[r - 1][c] === 1) wn.push([c, r - 1]);
          if (r < ROWS - 2 && grid[r + 1][c] === 1) wn.push([c, r + 1]);
          if (c > 1 && grid[r][c - 1] === 1) wn.push([c - 1, r]);
          if (c < COLS - 2 && grid[r][c + 1] === 1) wn.push([c + 1, r]);
          if (wn.length) {
            const pick = wn[Math.floor(rng() * wn.length)];
            grid[pick[1]][pick[0]] = 0;
          }
        }
      }
    }
  }

  // Largest connected component guarantees valid spawns for every seed
  const candidates = [];
  for (let r = 1; r < ROWS - 1; r++) {
    for (let c = 1; c < COLS - 1; c++) {
      if (grid[r][c] === 0) candidates.push([c, r]);
    }
  }
  const seenComp = new Uint8Array(N_CELLS);
  let mainComp = [];
  for (let i = 0; i < candidates.length; i++) {
    const p = candidates[i];
    const idx = p[1] * COLS + p[0];
    if (seenComp[idx]) continue;
    const bf = buildBfsRaw(grid, p[0], p[1]);
    const comp = [];
    for (let j = 0; j < candidates.length; j++) {
      const q = candidates[j];
      const qIdx = q[1] * COLS + q[0];
      if (bf[qIdx] >= 0) { seenComp[qIdx] = 1; comp.push(q); }
    }
    if (comp.length > mainComp.length) mainComp = comp;
  }
  const goodStarts = mainComp.filter((p) => openNeighborCount(grid, p[0], p[1]) >= 2);
  const startPool = goodStarts.length ? goodStarts : mainComp;

  const corners = [[1, ROWS - 2], [COLS - 2, ROWS - 2], [1, 1], [COLS - 2, 1]];
  const corner = corners[Math.floor(rng() * corners.length)];
  const playerStart = startPool.reduce((best, p) => {
    const db = Math.abs(best[0] - corner[0]) + Math.abs(best[1] - corner[1]);
    const dp = Math.abs(p[0] - corner[0]) + Math.abs(p[1] - corner[1]);
    return dp < db ? p : best;
  }, startPool[0]);

  const pBfs = buildBfsRaw(grid, playerStart[0], playerStart[1]);
  const bfsOf = (p) => pBfs[p[1] * COLS + p[0]];
  const reachable = startPool.filter((p) => bfsOf(p) >= 0);
  const manh = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);

  const farHunter = reachable.filter((p) => bfsOf(p) >= 14);
  const hunterStart = farHunter.length
    ? farHunter[Math.floor(rng() * farHunter.length)]
    : reachable.reduce((best, p) => (bfsOf(p) > bfsOf(best) ? p : best), reachable[0]);

  const exitPool = reachable.filter((p) => bfsOf(p) >= 11 && manh(p, hunterStart) >= 5);
  const exit = exitPool.length
    ? exitPool[Math.floor(rng() * exitPool.length)]
    : reachable[Math.floor(rng() * reachable.length)];

  const isInterior = (p) => p[0] >= 3 && p[0] <= COLS - 4 && p[1] >= 2 && p[1] <= ROWS - 3;
  const switchCount = index >= 5 ? 3 : index >= 2 ? 2 : 1;
  const switches = [];
  for (let i = 0; i < switchCount; i++) {
    const pool = reachable.filter((p) => (
      isInterior(p) && bfsOf(p) >= 9 && manh(p, exit) >= 6 && switches.every((sw) => manh(sw, p) >= 8)
    ));
    if (pool.length) switches.push(pool[Math.floor(rng() * pool.length)]);
    else {
      const fb = reachable.filter((p) => isInterior(p) && manh(p, playerStart) >= 6 && manh(p, exit) >= 4);
      switches.push(fb.length ? fb[Math.floor(rng() * fb.length)] : reachable[Math.floor(rng() * reachable.length)]);
    }
  }

  const key = (p) => `${p[0]},${p[1]}`;
  const reserved = new Set([playerStart, hunterStart, exit, ...switches].map(key));

  // Glass (never within 3 tiles of start) & moss
  const glassCount = Math.min(20, 5 + index * 3);
  const mossCount = Math.min(20, 8 + index * 2);
  let placedG = 0;
  for (let tries = 0; tries < 400 && placedG < glassCount; tries++) {
    const p = reachable[Math.floor(rng() * reachable.length)];
    if (!reserved.has(key(p)) && manh(p, playerStart) >= 3 && grid[p[1]][p[0]] === 0) {
      grid[p[1]][p[0]] = 2; placedG++;
    }
  }
  let placedM = 0;
  for (let tries = 0; tries < 400 && placedM < mossCount; tries++) {
    const p = reachable[Math.floor(rng() * reachable.length)];
    if (!reserved.has(key(p)) && grid[p[1]][p[0]] === 0) {
      grid[p[1]][p[0]] = 3; placedM++;
    }
  }

  // One-shot echo-cocoons capped cleanly (S1=0, S2=1, S3=2, S4=3, S5+=4-5)
  const cocoonTarget = index === 0 ? 0 : Math.min(5, index);
  const junctions = reachable.filter((p) => (
    !reserved.has(key(p)) && manh(p, playerStart) >= 5 && manh(p, exit) >= 3 &&
    switches.every((sw) => manh(sw, p) >= 3) && openNeighborCount(grid, p[0], p[1]) >= 2
  ));
  const cocoons = [];
  for (let tries = 0; tries < 250 && cocoons.length < cocoonTarget && junctions.length > 0; tries++) {
    const p = junctions[Math.floor(rng() * junctions.length)];
    if (cocoons.every((c) => manh(c, p) >= 5)) cocoons.push(p);
  }

  const patrolNodes = [];
  const added = new Set();
  const tryAddNode = (p) => {
    const k = key(p);
    if (added.has(k)) return;
    added.add(k);
    patrolNodes.push({
      x: p[0] * TILE + TILE * 0.5,
      y: p[1] * TILE + TILE * 0.5,
      c: p[0], r: p[1],
      lastVisited: -30 - rng() * 15,
    });
  };
  switches.forEach(tryAddNode);
  tryAddNode(exit);
  for (let i = 0; i < reachable.length; i++) {
    const p = reachable[i];
    if (openNeighborCount(grid, p[0], p[1]) >= 3 && patrolNodes.every((n) => Math.abs(n.c - p[0]) + Math.abs(n.r - p[1]) >= 3)) {
      tryAddNode(p);
    }
  }
  if (patrolNodes.length < 5) {
    for (let tries = 0; tries < 100 && patrolNodes.length < 8; tries++) {
      tryAddNode(reachable[Math.floor(rng() * reachable.length)]);
    }
  }

  const speedBonus = Math.min(22, index * 4);
  const sectorNames = ['ИЗОЛЯТОР', 'КОЛЛЕКТОР', 'ШУМОВЫЙ БЛОК', 'ЯДРО ТЕМНОТЫ', 'БЕЗДНА'];
  return {
    name: `СЕКТОР ${index + 1} · ${sectorNames[Math.min(sectorNames.length - 1, index)]}`,
    subtitle: index === 0
      ? 'Пингуй (Пробел / ЛКМ), чтобы найти рубильник. В темноте маяков нет.'
      : 'Карта и маршрут хищника всегда новые. Следи за его прослушкой и коконами.',
    grid, playerStart, hunterStart, switches, exit, cocoons, patrolNodes,
    hunterSpeed: {
      patrol: 76 + speedBonus,
      investigate: 126 + speedBonus,
      chase: 150 + Math.min(12, index * 3),
    },
    counterPing: index >= 1,
    bolts: 3,
    rng,
  };
}

export function createSector(index, seed = randomSeed(), opts = {}) {
  const skipVisuals = !!opts.headless;
  const spec = generateLayout(index, seed);
  const grid = spec.grid;
  const rng = spec.rng;

  // Flat cache-hot grid for O(1) DDA & collision
  const gridU8 = new Uint8Array(N_CELLS);
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) gridU8[r * COLS + c] = grid[r][c];
  }

  // O(1) APSP lookup tables
  const { distTable, nextHop } = buildApspTables(gridU8);

  const segments = [];
  const chunks = [];
  const activeChunks = []; // O(1) active list for sonar decay & batched render!
  // faceLookup[(cellIdx * 4 + side)] -> segment index (-1 if none)
  // side: 0=top(ny=-1), 1=bottom(ny=+1), 2=left(nx=-1), 3=right(nx=+1)
  const faceLookup = skipVisuals ? null : new Int32Array(N_CELLS * 4).fill(-1);
  const glassTiles = [];
  const mossTiles = [];

  function addFace(cellIdx, side, x1, y1, x2, y2, nx, ny) {
    const segIdx = segments.length;
    const start = chunks.length;
    for (let i = 0; i < CHUNKS_PER_FACE; i++) {
      const t0 = i / CHUNKS_PER_FACE;
      const t1 = (i + 1) / CHUNKS_PER_FACE;
      chunks.push({
        x1: x1 + (x2 - x1) * t0,
        y1: y1 + (y2 - y1) * t0,
        x2: x1 + (x2 - x1) * t1,
        y2: y1 + (y2 - y1) * t1,
        intensity: 0,
        discovered: false,
        activeIdx: -1, // index inside activeChunks (-1 if inactive)
        r: 92, g: 225, b: 230,
        lastHit: -10,
      });
    }
    segments.push({ x1, y1, x2, y2, nx, ny, chunkStart: start, chunkCount: CHUNKS_PER_FACE });
    faceLookup[cellIdx * 4 + side] = segIdx;
  }

  if (!skipVisuals) {
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const cellIdx = r * COLS + c;
        const t = gridU8[cellIdx];
        const x = c * TILE, y = r * TILE;
        if (t === 2) {
          const shards = Array.from({ length: 5 }, () => ({
            x: x + 6 + rng() * (TILE - 12),
            y: y + 6 + rng() * (TILE - 12),
            ang: rng() * Math.PI,
            len: 5 + rng() * 5,
            glow: 0,
          }));
          glassTiles.push({ x, y, c, r, glow: 0, shards });
        } else if (t === 3) {
          mossTiles.push({ x, y, c, r, glow: 0 });
        }
        if (t !== 1) continue;
        if (r > 0 && gridU8[cellIdx - COLS] !== 1) addFace(cellIdx, 0, x, y, x + TILE, y, 0, -1);
        if (r < ROWS - 1 && gridU8[cellIdx + COLS] !== 1) addFace(cellIdx, 1, x, y + TILE, x + TILE, y + TILE, 0, 1);
        if (c > 0 && gridU8[cellIdx - 1] !== 1) addFace(cellIdx, 2, x, y, x, y + TILE, -1, 0);
        if (c < COLS - 1 && gridU8[cellIdx + 1] !== 1) addFace(cellIdx, 3, x + TILE, y, x + TILE, y + TILE, 1, 0);
      }
    }
  }

  const centerOf = ([c, r]) => ({ x: c * TILE + TILE * 0.5, y: r * TILE + TILE * 0.5 });

  return {
    index, seed,
    name: spec.name, subtitle: spec.subtitle,
    grid, gridU8, distTable, nextHop,
    segments, chunks, activeChunks, faceLookup,
    glassTiles, mossTiles,
    playerStart: centerOf(spec.playerStart),
    hunterStart: centerOf(spec.hunterStart),
    switches: spec.switches.map((p, i) => ({
      ...centerOf(p), id: i, active: false, progress: 0, reveal: 0, resonance: 0, edgeHint: 0,
    })),
    exit: { ...centerOf(spec.exit), openProgress: 0, open: false, opening: false, reveal: 0, resonance: 0, edgeHint: 0 },
    cocoons: spec.cocoons.map((p, i) => ({
      ...centerOf(p), id: i, state: 'idle', timer: 0, reveal: 0,
    })),
    patrolNodes: spec.patrolNodes,
    hunterSpeed: spec.hunterSpeed,
    counterPing: spec.counterPing,
    startBolts: spec.bolts,
  };
}

export function tileAt(map, x, y) {
  const c = (x / TILE) | 0;
  const r = (y / TILE) | 0;
  if (x < 0 || y < 0 || c >= COLS || r >= ROWS) return 1;
  return map.gridU8[r * COLS + c];
}

export function surfaceUnderCircle(map, x, y, radius) {
  const d = radius * 0.85;
  const pts = [
    [x, y], [x + d, y + d], [x - d, y + d], [x + d, y - d], [x - d, y - d],
    [x + d, y], [x - d, y], [x, y + d], [x, y - d],
  ];
  let hasMoss = false, hasConcrete = false;
  for (let i = 0; i < 9; i++) {
    const t = tileAt(map, pts[i][0], pts[i][1]);
    if (t === 2) return 2;
    if (t === 0) hasConcrete = true;
    else if (t === 3) hasMoss = true;
  }
  return hasConcrete ? 0 : (hasMoss ? 3 : 0);
}

export function isWall(map, c, r) {
  if (c < 0 || c >= COLS || r < 0 || r >= ROWS) return true;
  return map.gridU8[r * COLS + c] === 1;
}

export function moveCircle(map, ent, dx, dy, radius) {
  const gridU8 = map.gridU8;
  const resolveAxis = () => {
    const minC = Math.floor((ent.x - radius) / TILE);
    const maxC = Math.floor((ent.x + radius) / TILE);
    const minR = Math.floor((ent.y - radius) / TILE);
    const maxR = Math.floor((ent.y + radius) / TILE);
    for (let r = minR; r <= maxR; r++) {
      for (let c = minC; c <= maxC; c++) {
        if (c < 0 || c >= COLS || r < 0 || r >= ROWS || gridU8[r * COLS + c] === 1) {
          const rx = Math.max(c * TILE, Math.min(ent.x, (c + 1) * TILE));
          const ry = Math.max(r * TILE, Math.min(ent.y, (r + 1) * TILE));
          const vx = ent.x - rx;
          const vy = ent.y - ry;
          const d = Math.hypot(vx, vy);
          if (d < radius && d > 0.0001) {
            ent.x += (vx / d) * (radius - d);
            ent.y += (vy / d) * (radius - d);
          }
        }
      }
    }
  };
  ent.x += dx; resolveAxis();
  ent.y += dy; resolveAxis();
}

// FAST 2D DDA Grid Raycaster (15-25x faster than looping 300 segments!)
// Normal & O(1) segment/chunk index come FREE from last stepped axis.
export function castRay(map, ox, oy, dx, dy, maxDist) {
  const gridU8 = map.gridU8;
  let c = Math.floor(ox / TILE);
  let r = Math.floor(oy / TILE);

  const stepX = dx > 0 ? 1 : (dx < 0 ? -1 : 0);
  const stepY = dy > 0 ? 1 : (dy < 0 ? -1 : 0);
  const invDx = stepX !== 0 ? 1 / dx : 0;
  const invDy = stepY !== 0 ? 1 / dy : 0;

  const tDeltaX = stepX !== 0 ? Math.abs(TILE * invDx) : 1e30;
  const tDeltaY = stepY !== 0 ? Math.abs(TILE * invDy) : 1e30;

  let tMaxX = stepX > 0 ? ((c + 1) * TILE - ox) * invDx : (stepX < 0 ? (c * TILE - ox) * invDx : 1e30);
  let tMaxY = stepY > 0 ? ((r + 1) * TILE - oy) * invDy : (stepY < 0 ? (r * TILE - oy) * invDy : 1e30);

  let t = 0;
  let lastAxis = 0; // 0 = X, 1 = Y

  for (let iter = 0; iter < 48; iter++) {
    if (tMaxX < tMaxY) {
      t = tMaxX;
      if (t > maxDist) return { t: maxDist, x: ox + dx * maxDist, y: oy + dy * maxDist, seg: null, u: 0 };
      c += stepX;
      tMaxX += tDeltaX;
      lastAxis = 0;
    } else {
      t = tMaxY;
      if (t > maxDist) return { t: maxDist, x: ox + dx * maxDist, y: oy + dy * maxDist, seg: null, u: 0 };
      r += stepY;
      tMaxY += tDeltaY;
      lastAxis = 1;
    }

    if (c < 0 || c >= COLS || r < 0 || r >= ROWS) {
      return { t, x: ox + dx * t, y: oy + dy * t, seg: null, u: 0 };
    }
    const cellIdx = r * COLS + c;
    if (gridU8[cellIdx] === 1) {
      const hx = ox + dx * t;
      const hy = oy + dy * t;
      let side, u;
      if (lastAxis === 0) {
        // Hit vertical face of wall (left if stepX > 0, right if stepX < 0)
        side = stepX > 0 ? 2 : 3;
        u = (hy - r * TILE) / TILE;
      } else {
        // Hit horizontal face (top if stepY > 0, bottom if stepY < 0)
        side = stepY > 0 ? 0 : 1;
        u = (hx - c * TILE) / TILE;
      }
      if (u < 0) u = 0;
      else if (u > 0.9999) u = 0.9999;

      const segIdx = map.faceLookup ? map.faceLookup[cellIdx * 4 + side] : -1;
      const seg = segIdx >= 0 ? map.segments[segIdx] : null;
      return { t, x: hx, y: hy, seg, u };
    }
  }
  return { t: maxDist, x: ox + dx * maxDist, y: oy + dy * maxDist, seg: null, u: 0 };
}

export function hasLineOfSight(map, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const dist = Math.hypot(dx, dy);
  if (dist < 1) return true;
  const hit = castRay(map, x1, y1, dx / dist, dy / dist, dist);
  return !hit.seg || hit.t >= dist - 2;
}

// Fast compatibility BFS helper (kept for diagnostics/scripts)
export function computeBfsField(map, sx, sy) {
  const sc = Math.max(0, Math.min(COLS - 1, Math.floor(sx / TILE)));
  const sr = Math.max(0, Math.min(ROWS - 1, Math.floor(sy / TILE)));
  const sIdx = sr * COLS + sc;
  const dist = new Int16Array(N_CELLS);
  const rowOff = sIdx * N_CELLS;
  for (let i = 0; i < N_CELLS; i++) {
    const d = map.distTable[rowOff + i];
    dist[i] = d === INF_DIST ? -1 : d;
  }
  return { dist, sc, sr };
}

// O(1) ZERO-ALLOCATION APSP portal lookup!
export function getPortalInfo(map, fromX, fromY, toX, toY) {
  const sc = Math.max(0, Math.min(COLS - 1, Math.floor(fromX / TILE)));
  const sr = Math.max(0, Math.min(ROWS - 1, Math.floor(fromY / TILE)));
  const tc = Math.max(0, Math.min(COLS - 1, Math.floor(toX / TILE)));
  const tr = Math.max(0, Math.min(ROWS - 1, Math.floor(toY / TILE)));
  const sIdx = sr * COLS + sc;
  const tIdx = tr * COLS + tc;

  const dRaw = map.distTable[sIdx * N_CELLS + tIdx];
  if (dRaw === INF_DIST || dRaw === 0) {
    return {
      bfsTiles: dRaw === INF_DIST ? -1 : 0,
      portalX: toX, portalY: toY,
      los: dRaw === 0,
      nextStep: { x: toX, y: toY },
    };
  }

  // Up to 3 instant O(1) hops along nextHop table!
  const hop1 = map.nextHop[sIdx * N_CELLS + tIdx];
  let portalIdx = hop1;
  if (hop1 >= 0 && hop1 !== tIdx) {
    const hop2 = map.nextHop[hop1 * N_CELLS + tIdx];
    if (hop2 >= 0) {
      portalIdx = hop2;
      if (hop2 !== tIdx) {
        const hop3 = map.nextHop[hop2 * N_CELLS + tIdx];
        if (hop3 >= 0) portalIdx = hop3;
      }
    }
  }

  const nextIdx = hop1 >= 0 ? hop1 : tIdx;
  const nR = (nextIdx / COLS) | 0;
  const nC = nextIdx - nR * COLS;
  const pR = (portalIdx / COLS) | 0;
  const pC = portalIdx - pR * COLS;

  return {
    bfsTiles: dRaw,
    los: hasLineOfSight(map, fromX, fromY, toX, toY),
    portalX: pC * TILE + TILE * 0.5,
    portalY: pR * TILE + TILE * 0.5,
    nextStep: { x: nC * TILE + TILE * 0.5, y: nR * TILE + TILE * 0.5 },
  };
}

// O(1) exact shortest-path step!
export function findNextStep(map, sx, sy, gx, gy) {
  const sc = Math.max(0, Math.min(COLS - 1, Math.floor(sx / TILE)));
  const sr = Math.max(0, Math.min(ROWS - 1, Math.floor(sy / TILE)));
  const gc = Math.max(0, Math.min(COLS - 1, Math.floor(gx / TILE)));
  const gr = Math.max(0, Math.min(ROWS - 1, Math.floor(gy / TILE)));
  const nextIdx = map.nextHop[(sr * COLS + sc) * N_CELLS + (gr * COLS + gc)];
  if (nextIdx < 0) return { x: gx, y: gy };
  const r = (nextIdx / COLS) | 0;
  const c = nextIdx - r * COLS;
  return { x: c * TILE + TILE * 0.5, y: r * TILE + TILE * 0.5 };
}

// O(1) distance query between any two world coordinates!
export function bfsDistance(map, x1, y1, x2, y2) {
  const c1 = Math.max(0, Math.min(COLS - 1, Math.floor(x1 / TILE)));
  const r1 = Math.max(0, Math.min(ROWS - 1, Math.floor(y1 / TILE)));
  const c2 = Math.max(0, Math.min(COLS - 1, Math.floor(x2 / TILE)));
  const r2 = Math.max(0, Math.min(ROWS - 1, Math.floor(y2 / TILE)));
  const d = map.distTable[(r1 * COLS + c1) * N_CELLS + (r2 * COLS + c2)];
  return d === INF_DIST ? -1 : d;
}

// O(1) chunk illumination + pushes into activeChunks list
export function lightChunkAt(map, seg, u, r, g, b, intensity, now) {
  if (!seg) return;
  const localIdx = Math.min(seg.chunkCount - 1, Math.max(0, (u * seg.chunkCount) | 0));
  const active = map.activeChunks;
  for (let off = -1; off <= 1; off++) {
    const ci = localIdx + off;
    if (ci < 0 || ci >= seg.chunkCount) continue;
    const chIdx = seg.chunkStart + ci;
    const ch = map.chunks[chIdx];
    const mult = off === 0 ? 1 : 0.62;
    const val = intensity * mult;
    if (val >= ch.intensity * 0.85) {
      ch.intensity = Math.max(ch.intensity, val);
      ch.discovered = true;
      ch.r = r;
      ch.g = g;
      ch.b = b;
      ch.lastHit = now;
      if (ch.activeIdx === -1) {
        ch.activeIdx = active.length;
        active.push(chIdx);
      }
    }
  }
}
