#!/usr/bin/env node
"use strict";

// Pooled-search verification for the v2 worker engine:
//  - tree invariants: root.n == sims, sum(root edge visits) == sims
//  - SearchSession reuse accounting: root.n == inherited + sims
//  - wall-clock speedup table (stock search vs searchPooled, W=2/4)
// Run: node tools/test_pooled_engine.cjs
// Env: AZ_ENGINE (engine js path), AZ_MODEL (.net path), AZ_SIMS (default 24).

const fs = require("fs");
const path = require("path");
const { Worker } = require("worker_threads");

const ENGINE = path.resolve(process.env.AZ_ENGINE ||
  path.join(__dirname, "..", "public", "alphazero-gomoku-v2-8ec18530.js"));
const AZ = require(ENGINE);
const ROOT = path.resolve(__dirname, "..");
const MODEL = process.env.AZ_MODEL ||
  path.join(ROOT, "public", "iter440-66aa74b7.net");
const SIMS = parseInt(process.env.AZ_SIMS || "24", 10);

function loadBytes(file) {
  const buf = fs.readFileSync(file);
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
}

function makePool(modelBytes, count) {
  return AZ.createSearchPool(modelBytes, count, () => {
    const worker = new Worker(path.join(__dirname, "pool_worker_node.cjs"),
      { workerData: { enginePath: ENGINE } });
    return {
      post: (m) => worker.postMessage(m),
      onMessage: (f) => worker.on("message", f),
      terminate: () => worker.terminate(),
    };
  });
}

function lcg(seed) {
  let s = seed >>> 0;
  return () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296;
}

async function main() {
  const bytes = loadBytes(MODEL);
  const model = AZ.parseModel(loadBytes(MODEL));

  const rng = lcg(4242);
  const probe = AZ.createState();
  for (let i = 0; i < 9; i++) {
    const acts = AZ.candidateActions(probe.board, probe.moveCount);
    AZ.applyMove(probe, acts[Math.floor(rng() * acts.length)]);
  }

  for (const W of [2, 4]) {
    const pool = makePool(bytes, W);
    await pool.ready();
    for (const sims of [SIMS, SIMS * 2]) {
      const r = await AZ.searchPooled(pool, probe, { simulations: sims });
      let sum = 0;
      for (const v of r.visits) sum += v.n;
      if (r.root.n !== sims || sum !== sims) {
        throw new Error(`invariant broken W=${W} sims=${sims}: ` +
          `root.n=${r.root.n} edgeSum=${sum}`);
      }
      if (!Number.isInteger(r.action) || r.action < 0 || r.action >= 225) {
        throw new Error("pooled search returned an invalid action");
      }
    }
    pool.terminate();
    console.log(`pooled invariants OK, workers=${W}`);
  }

  {
    const pool = makePool(bytes, 4);
    await pool.ready();
    const session = new AZ.SearchSession();
    const s0 = AZ.createState();
    const r1 = await AZ.searchPooled(pool, s0, { simulations: SIMS, session });
    AZ.applyMove(s0, r1.action);
    session.advance(r1.action);
    const r2 = await AZ.searchPooled(pool, s0, { simulations: SIMS, session });
    if (!r2.reused) throw new Error("session reuse broken: search not reused");
    if (r2.root.n !== r2.inheritedVisits + SIMS) {
      throw new Error(`session counting broken: root.n=${r2.root.n} ` +
        `inherited=${r2.inheritedVisits}`);
    }
    console.log(`session reuse OK (inherited=${r2.inheritedVisits})`);
    pool.terminate();
  }

  const pos = AZ.createState();
  for (const a of [112, 113, 98, 114]) AZ.applyMove(pos, a);
  await AZ.search(model, pos, { simulations: 4 });
  let t0 = performance.now();
  await AZ.search(model, pos, { simulations: SIMS });
  const stockMs = performance.now() - t0;
  for (const W of [2, 4]) {
    const pool = makePool(bytes, W);
    await pool.ready();
    await AZ.searchPooled(pool, pos, { simulations: 4 });
    t0 = performance.now();
    await AZ.searchPooled(pool, pos, { simulations: SIMS });
    const ms = performance.now() - t0;
    console.log(`${SIMS} sims: stock=${stockMs.toFixed(0)}ms ` +
      `pooled(W=${W})=${ms.toFixed(0)}ms`);
    pool.terminate();
  }
  console.log("test_pooled_engine: ALL OK");
}

main().catch((e) => { console.error("FAIL", e); process.exit(1); });
