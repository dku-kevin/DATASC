// Uniform-key acceptance statistics for the multi-row ELC attack families,
// executed under SEAL/BGV. Every SIMD slot is an independent instance: its own
// input, public factor, and uniformly sampled checksum matrix K. One ciphertext
// holds one scalar position of all N instances, so a single homomorphic
// evaluation runs N independent trials of "wrong output accepted".
// Hypothetical t-row DataSeal patch, our layout; not the authors' code.
//
// Usage: node elc_uniform_key_montecarlo_bgv.js family=multicol t=2 batches=100 out=...
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const SEAL = require('node-seal');

const q = 65537;
const mod = x => ((x % q) + q) % q;
function powmod(b, e) { let r = 1; b = mod(b); while (e > 0) { if (e & 1) r = mod(r * b); b = mod(b * b); e >>= 1; } return r; }
const inv = x => powmod(x, q - 2);
function rankMod(M) {
  const A = M.map(r => r.slice()); const rows = A.length, cols = A[0].length; let rank = 0;
  for (let c = 0; c < cols && rank < rows; c++) {
    let p = -1; for (let r = rank; r < rows; r++) if (A[r][c] !== 0) { p = r; break; }
    if (p < 0) continue;
    [A[rank], A[p]] = [A[p], A[rank]]; const iv = inv(A[rank][c]);
    for (let r = rank + 1; r < rows; r++) if (A[r][c] !== 0) { const f = mod(A[r][c] * iv); for (let k = c; k < cols; k++) A[r][k] = mod(A[r][k] - f * A[rank][k]); }
    rank++;
  }
  return rank;
}
function makeRng(seed) {
  let a = seed >>> 0;
  const u32 = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return (t ^ (t >>> 14)) >>> 0; };
  const below = bound => { for (;;) { const v = u32() >>> 15; if (v < bound) return v; } };
  return { field: () => below(q), nonzero: () => 1 + below(q - 1) };
}

// Same circuits as elc_new_families_bgv.js; here they are applied to one input row at a time.
function det3(alg, m) {
  const pr = (a, b, c) => alg.mul(alg.mul(a, b), c);
  const pos = [pr(m[0][0], m[1][1], m[2][2]), pr(m[0][1], m[1][2], m[2][0]), pr(m[0][2], m[1][0], m[2][1])];
  const neg = [pr(m[0][2], m[1][1], m[2][0]), pr(m[0][0], m[1][2], m[2][1]), pr(m[0][1], m[1][0], m[2][2])];
  return alg.sub(alg.add(alg.add(pos[0], pos[1]), pos[2]), alg.add(alg.add(neg[0], neg[1]), neg[2]));
}
function buildErrors(alg, cfg, pool, z) {
  const mulPool = (x, p) => (cfg.poolPublic ? alg.mulPub(x, p) : alg.mul(x, p));
  if (cfg.family === 'multicol') {
    const out = [];
    for (let i = 0; i < cfg.used; i++)
      out.push({ col: i, d: alg.sub(alg.mulPub(z[i][1], pool[0]), alg.mulPub(z[i][0], pool[1])) });
    return out;
  }
  const m2 = (r0, r1, a, b) => alg.sub(alg.mul(z[r0][a], z[r1][b]), alg.mul(z[r0][b], z[r1][a]));
  let d;
  if (cfg.s === 1) d = alg.sub(mulPool(z[0][1], pool[0]), mulPool(z[0][0], pool[1]));
  else if (cfg.s === 2) {
    const a = [m2(0, 1, 1, 2), m2(0, 1, 2, 0), m2(0, 1, 0, 1)];
    d = alg.add(alg.add(mulPool(a[0], pool[0]), mulPool(a[1], pool[1])), mulPool(a[2], pool[2]));
  } else if (cfg.s === 3 && cfg.circuit === 'leibniz') {
    const terms = [0, 1, 2, 3].map(del => {
      const rem = [0, 1, 2, 3].filter(j => j !== del);
      const v = det3(alg, [0, 1, 2].map(r => rem.map(j => z[r][j])));
      return mulPool(del % 2 === 0 ? v : alg.neg(v), pool[del]);
    });
    d = terms.reduce((x, y) => alg.add(x, y));
  } else if (cfg.s === 3 && cfg.circuit === 'laplace') {
    let acc = null;
    for (const [a, b] of [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]) {
      const [c, e] = [0, 1, 2, 3].filter(j => j !== a && j !== b);
      const top = m2(0, 1, a, b);
      const bot = alg.sub(alg.mul(z[2][c], pool[e]), alg.mul(z[2][e], pool[c]));
      const term = alg.mul(top, bot);
      const plus = (a + b + 1) % 2 === 0;
      acc = acc === null ? (plus ? term : alg.neg(term)) : (plus ? alg.add(acc, term) : alg.sub(acc, term));
    }
    d = acc;
  } else throw new Error('unsupported configuration');
  return [{ col: 0, d }];
}
const plainAlg = {
  add: (a, b) => a.map((x, i) => mod(x + b[i])), sub: (a, b) => a.map((x, i) => mod(x - b[i])),
  mul: (a, b) => a.map((x, i) => mod(x * b[i])), mulPub: (a, p) => a.map((x, i) => mod(x * p[i])),
  neg: a => a.map(x => mod(-x)),
};
// Poisson two-sided tail: probability of a count at least as far from mu as x.
function poissonTwoSided(x, mu) {
  if (mu <= 0) return x === 0 ? 1 : 0;
  const logpmf = k => { let s = -mu + k * Math.log(mu); for (let i = 2; i <= k; i++) s -= Math.log(i); return s; };
  const px = logpmf(x); let total = 0;
  const hi = Math.max(x, Math.ceil(mu + 12 * Math.sqrt(mu) + 40));
  for (let k = 0; k <= hi; k++) { const lp = logpmf(k); if (lp <= px + 1e-12) total += Math.exp(lp); }
  return Math.min(1, total);
}

(async () => {
  const raw0 = Object.fromEntries(process.argv.slice(2).map(s => { const i = s.indexOf('='); return [s.slice(0, i), s.slice(i + 1)]; }));
  const num = (k, d) => (raw0[k] === undefined ? d : Number(raw0[k]));
  const cfg = { family: raw0.family || 'cofactor', t: num('t', 2) };
  cfg.s = cfg.family === 'cofactor' ? num('s', cfg.t) : null;
  cfg.used = cfg.family === 'multicol' ? num('used', cfg.t) : null;
  cfg.poolPublic = cfg.family === 'multicol' ? true : (raw0.pool || 'enc') === 'pub';
  cfg.circuit = cfg.family === 'cofactor' ? (cfg.s === 3 ? (raw0.circuit || (cfg.poolPublic ? 'leibniz' : 'laplace')) : 'direct') : 'additive';
  cfg.poolSize = cfg.family === 'multicol' ? 2 : cfg.s + 1;
  cfg.N = num('N', 8192); cfg.coeffBits = raw0.coeff && raw0.coeff !== 'default' ? raw0.coeff.split(',').map(Number) : null;
  cfg.n = num('n', Math.max(3, cfg.poolSize)); cfg.cols = num('cols', Math.max(3, cfg.poolSize));
  cfg.m = cfg.family === 'multicol' ? cfg.used : 1;
  cfg.batches = num('batches', 10); cfg.seed = num('seed', 20261117); cfg.out = raw0.out || null;
  const { t, n, cols, m, N } = cfg;
  assert(cols >= cfg.poolSize && n >= cfg.poolSize);

  // Predicted probability of "wrong output accepted" for one uniform key.
  let predicted;
  if (cfg.family === 'multicol') predicted = (q + 1) * (Math.pow(q, cfg.used) - 1) * Math.pow(q, t - cfg.used) / Math.pow(q, 2 * t);
  else { predicted = Math.pow(q, -(t - cfg.s)); for (let i = 0; i < cfg.s; i++) predicted *= 1 - Math.pow(q, i - (cfg.s + 1)); }
  const blindPredicted = Math.pow(q, -t);

  const seal = await SEAL();
  const parms = seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(N);
  parms.setCoeffModulus(cfg.coeffBits ? seal.CoeffModulus.Create(N, Int32Array.from(cfg.coeffBits)) : seal.CoeffModulus.BFVDefault(N));
  parms.setPlainModulus(seal.Modulus(q));
  const ctx = seal.Context(parms, true, seal.SecurityLevel.tc128);
  assert(ctx.parametersSet(), 'invalid parameters');
  const kg = seal.KeyGenerator(ctx), pk = kg.createPublicKey(), sk = kg.secretKey();
  const be = seal.BatchEncoder(ctx), en = seal.Encryptor(ctx, pk), de = seal.Decryptor(ctx, sk), raw = seal.Evaluator(ctx);
  const rng = makeRng(cfg.seed);
  const vec = f => { const a = new Array(N); for (let k = 0; k < N; k++) a[k] = f(k); return a; };
  const lincomb = (xs, ys) => { const o = new Array(N).fill(0); for (let x = 0; x < xs.length; x++) { const a = xs[x], b = ys[x]; for (let k = 0; k < N; k++) o[k] = mod(o[k] + a[k] * b[k]); } return o; };

  const totals = { instances: 0, honestVerified: 0, decodedAsPredicted: 0, wrong: 0, wrongAccepted: 0, predictedWrongAccepted: 0,
    decisionMismatch: 0, blindWrongAccepted: 0 };
  const perBatch = []; const samples = []; let minHonestNoise = Infinity, minForgedNoise = Infinity; let ops = null, measuredDepth = 0;
  const tStart = performance.now();
  for (let batch = 0; batch < cfg.batches; batch++) {
    // ----- client side, plaintext: N independent instances -----
    const A = Array.from({ length: n }, () => Array.from({ length: cols }, () => new Array(N)));
    const K = Array.from({ length: t }, () => Array.from({ length: n }, () => new Array(N)));
    const B = Array.from({ length: cols }, () => Array.from({ length: m }, () => new Array(N)));
    const alpha = new Array(N);
    for (let k = 0; k < N; k++) {
      let blk; do { blk = Array.from({ length: n }, () => Array.from({ length: cfg.poolSize }, rng.field)); } while (rankMod(blk) !== cfg.poolSize);
      for (let r = 0; r < n; r++) for (let c = 0; c < cols; c++) A[r][c][k] = c < cfg.poolSize ? blk[r][c] : rng.field();
      for (let i = 0; i < t; i++) for (let r = 0; r < n; r++) K[i][r][k] = rng.field();
      for (let c = 0; c < cols; c++) for (let j = 0; j < m; j++) B[c][j][k] = rng.nonzero();
      alpha[k] = rng.nonzero();
    }
    const Z = K.map(Ki => Array.from({ length: cols }, (_, c) => lincomb(Ki, A.map(row => row[c]))));
    const C = A.map(row => Array.from({ length: m }, (_, j) => lincomb(row, B.map(bc => bc[j]))));
    const hExp = K.map(Ki => Array.from({ length: m }, (_, j) => lincomb(Ki, C.map(row => row[j]))));
    const vo = hExp.map(row => row.map(h => h.map((x, k) => mod(alpha[k] * x))));
    // Predicted error, row by row. Dp[r] = list of {col, d (length N)}.
    const Dp = A.map(row => buildErrors(plainAlg, cfg, row.slice(0, cfg.poolSize), Z));
    const modCols = Dp[0].map(e => e.col);
    const predNonzero = vec(k => (Dp.some(list => list.some(e => e.d[k] !== 0)) ? 1 : 0));
    const predAccept = vec(k => {
      for (const col of modCols) for (let i = 0; i < t; i++) {
        let s = 0; for (let r = 0; r < n; r++) s = mod(s + K[i][r][k] * Dp[r].find(e => e.col === col).d[k]);
        if (s !== 0) return 0;
      }
      return 1;
    });

    // ----- FHE: query, honest evaluation, attack -----
    const owned = []; const keep = x => { owned.push(x); return x; };
    const pt = xs => keep(be.encode(Int32Array.from(xs, x => { const v = mod(x); return v > 32768 ? v - q : v; })));
    const enc = xs => keep(en.encrypt(pt(xs)));
    const dec = ct => Array.from(be.decode(keep(de.decrypt(ct))), x => mod(x));
    const eA = A.map(row => row.map(enc));
    const eZ = Z.map(row => row.map(enc));
    const eG = Z.map(row => row.map(zv => enc(zv.map((x, k) => mod(alpha[k] * x)))));
    const ptB = B.map(row => row.map(pt));
    const lin = (cts, j) => { let acc = null; for (let c = 0; c < cts.length; c++) { const p = raw.multiplyPlain(cts[c], ptB[c][j]); if (acc === null) acc = p; else { const s2 = raw.add(acc, p); acc.delete(); p.delete(); acc = s2; } } return keep(acc); };
    const Cct = eA.map(row => Array.from({ length: m }, (_, j) => lin(row, j)));
    const Hct = eZ.map(row => Array.from({ length: m }, (_, j) => lin(row, j)));
    const Gct = eG.map(row => Array.from({ length: m }, (_, j) => lin(row, j)));

    const depth = new Map(); const Dd = x => depth.get(x) || 0; const tr = (res, dep) => { depth.set(res, dep); return res; };
    const counts = { ctct: 0, ctpt: 0, addsub: 0 }; const memo = new Map();
    const encAlg = {
      add: (a, b) => { counts.addsub++; return tr(keep(raw.add(a, b)), Math.max(Dd(a), Dd(b))); },
      sub: (a, b) => { counts.addsub++; return tr(keep(raw.sub(a, b)), Math.max(Dd(a), Dd(b))); },
      neg: a => tr(keep(raw.negate(a)), Dd(a)),
      mul: (a, b) => { // products of the same two ciphertexts are computed once and reused across rows
        let inner = memo.get(a); if (!inner) { inner = new Map(); memo.set(a, inner); }
        if (inner.has(b)) return inner.get(b);
        counts.ctct++; const r = tr(keep(raw.multiply(a, b)), Math.max(Dd(a), Dd(b)) + 1); inner.set(b, r); return r;
      },
      mulPub: (a, p) => { counts.ctpt++; return tr(keep(raw.multiplyPlain(a, pt(p))), Dd(a)); },
    };
    const forged = A.map((row, r) => buildErrors(encAlg, cfg, cfg.poolPublic ? row.slice(0, cfg.poolSize) : eA[r].slice(0, cfg.poolSize), eZ)
      .map(e => ({ col: e.col, depth: Dd(e.d), ct: keep(raw.add(Cct[r][e.col], e.d)) })));
    // Control: a fixed blind error (add 1 to output entry (0,0)); uses no tag.
    const ones = pt(new Array(N).fill(1));
    const blindCt = keep(raw.addPlain(Cct[0][0], ones));

    // ----- client: decrypt and verify every slot -----
    const Chon = Cct.map(row => row.map(dec));
    const Hd = Hct.map(row => row.map(dec)), Gd = Gct.map(row => row.map(dec));
    const Cf = Chon.map(row => row.slice()); let decodedOK = new Array(N).fill(1);
    forged.forEach((list, r) => list.forEach(f => {
      const got = dec(f.ct), dpred = Dp[r].find(e => e.col === f.col).d;
      for (let k = 0; k < N; k++) if (got[k] !== mod(C[r][f.col][k] + dpred[k])) decodedOK[k] = 0;
      Cf[r][f.col] = got; minForgedNoise = Math.min(minForgedNoise, de.invariantNoiseBudget(f.ct)); measuredDepth = Math.max(measuredDepth, f.depth);
    }));
    const Cb = Chon.map(row => row.slice()); Cb[0][0] = dec(blindCt);
    for (const ct of Cct.flat().concat(Hct.flat(), Gct.flat())) minHonestNoise = Math.min(minHonestNoise, de.invariantNoiseBudget(ct));
    const verifySlot = (Cm, k) => {
      for (let i = 0; i < t; i++) for (let j = 0; j < m; j++) {
        let s = 0; for (let r = 0; r < n; r++) s = mod(s + K[i][r][k] * Cm[r][j][k]);
        if (s !== Hd[i][j][k] || Gd[i][j][k] !== vo[i][j][k] || Gd[i][j][k] !== mod(alpha[k] * Hd[i][j][k])) return false;
      }
      return true;
    };
    const b = { batch, honestVerified: 0, decodedAsPredicted: 0, wrong: 0, wrongAccepted: 0, predictedWrongAccepted: 0, decisionMismatch: 0, blindWrongAccepted: 0 };
    for (let k = 0; k < N; k++) {
      let honestOK = verifySlot(Chon, k);
      for (let r = 0; r < n && honestOK; r++) for (let j = 0; j < m; j++) if (Chon[r][j][k] !== C[r][j][k]) honestOK = false;
      if (honestOK) b.honestVerified++;
      if (decodedOK[k]) b.decodedAsPredicted++;
      let wrong = false; for (let r = 0; r < n; r++) for (let j = 0; j < m; j++) if (Cf[r][j][k] !== C[r][j][k]) wrong = true;
      const acc = verifySlot(Cf, k);
      if (wrong) b.wrong++;
      if (wrong && acc && honestOK && decodedOK[k]) {
        b.wrongAccepted++;
        if (samples.length < 3) samples.push({ batch, slot: k, K: K.map(Ki => Ki.map(v => v[k])), poolColumns: Array.from({ length: cfg.poolSize }, (_, c) => A.map(row => row[c][k])),
          error: modCols.map(col => ({ col, d: Dp.map(list => list.find(e => e.col === col).d[k]) })) });
      }
      if (predNonzero[k] && predAccept[k]) b.predictedWrongAccepted++;
      if (acc !== (predAccept[k] === 1)) b.decisionMismatch++;
      if (Cb[0][0][k] !== C[0][0][k] && verifySlot(Cb, k)) b.blindWrongAccepted++;
    }
    perBatch.push(b); totals.instances += N; for (const key of Object.keys(b)) if (key !== 'batch') totals[key] += b[key];
    ops = counts;
    for (let i = owned.length - 1; i >= 0; i--) owned[i].delete();
    if ((batch + 1) % 25 === 0) console.error(`batch ${batch + 1}/${cfg.batches} accepted so far ${totals.wrongAccepted}`);
  }
  const seconds = (performance.now() - tStart) / 1000;
  const expected = totals.instances * predicted;
  const out = {
    script: 'elc_uniform_key_montecarlo_bgv.js', authorCode: false, config: cfg, q, securityLevel: 'tc128',
    coeffModulus: cfg.coeffBits || 'BFVDefault', sealVersion: seal.Version, nodeVersion: process.version,
    layout: 'one ciphertext per scalar position; slot k of every ciphertext is instance k (independent input, public factor, uniform K)',
    relinKeysGenerated: false, galoisKeysGenerated: false, fheKeyPairsPerRun: 1,
    predictedProbability: predicted, blindPredictedProbability: blindPredicted,
    totals, expectedWrongAccepted: expected, expectedBlindWrongAccepted: totals.instances * blindPredicted,
    observedRate: totals.wrongAccepted / totals.instances,
    poissonTwoSidedP: predicted < 0.5 ? poissonTwoSided(totals.wrongAccepted, expected) : null,
    expectedNotAccepted: predicted >= 0.5 ? totals.instances * (1 - predicted) : null,
    minHonestNoise, minForgedNoise, measuredDepth, opsPerBatch: ops, seconds: Number(seconds.toFixed(1)),
    acceptedSamples: samples, perBatch,
  };
  out.summary = { instances: totals.instances, wrongAccepted: totals.wrongAccepted, expected: Number(expected.toFixed(3)),
    predictedWrongAccepted: totals.predictedWrongAccepted, decisionMismatch: totals.decisionMismatch,
    decodedAsPredicted: totals.decodedAsPredicted, honestVerified: totals.honestVerified,
    blindWrongAccepted: totals.blindWrongAccepted, poissonTwoSidedP: out.poissonTwoSidedP, minForgedNoise, measuredDepth, seconds: out.seconds };
  const text = JSON.stringify(out, null, 2);
  if (cfg.out) { fs.writeFileSync(cfg.out, text + '\n', 'utf8'); console.log(path.basename(cfg.out) + ' ' + JSON.stringify(out.summary)); }
  else console.log(text);
})().catch(e => { console.error(e); process.exitCode = 1; });
