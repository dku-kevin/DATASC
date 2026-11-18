// Independent SEAL/BGV runs of three multi-row ELC attack families against a
// hypothetical t-row DataSeal patch. These are our constructions and our
// layout; this is not the DataSeal authors' code, packing, or parameters.
//
//   family=multicol  Corollary "Affine matrix errors": addition-only, public u,w
//   family=cofactor  Proposition "Partial cofactors" (s<t) and the full cofactor
//                    forgery (s=t); for s=3 the balanced Laplace circuit has
//                    multiplicative depth 2, the Leibniz circuit depth 3.
//
// Layout: one BGV ciphertext per input/output column (n slots). Every encrypted
// tag scalar is replicated over the n slots, so all operations are slotwise and
// no rotation is used. One configuration per process (bounds the WASM heap).
'use strict';
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const SEAL = require('node-seal');

const q = 65537;
const mod = x => ((x % q) + q) % q;
const dot = (a, b) => a.reduce((s, x, i) => mod(s + x * b[i]), 0);
const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
function powmod(b, e) {
  let r = 1; b = mod(b);
  while (e > 0) { if (e & 1) r = mod(r * b); b = mod(b * b); e >>= 1; }
  return r;
}
const inv = x => { assert(mod(x) !== 0, 'inverse of zero'); return powmod(x, q - 2); };
function rankMod(M) {
  const A = M.map(r => r.slice()); const rows = A.length, cols = A[0].length; let rank = 0;
  for (let c = 0; c < cols && rank < rows; c++) {
    let p = -1;
    for (let r = rank; r < rows; r++) if (A[r][c] !== 0) { p = r; break; }
    if (p < 0) continue;
    [A[rank], A[p]] = [A[p], A[rank]];
    const iv = inv(A[rank][c]);
    for (let r = rank + 1; r < rows; r++) if (A[r][c] !== 0) {
      const f = mod(A[r][c] * iv);
      for (let k = c; k < cols; k++) A[r][k] = mod(A[r][k] - f * A[rank][k]);
    }
    rank++;
  }
  return rank;
}
// mulberry32 with rejection sampling: exactly uniform field elements.
function makeRng(seed) {
  let a = seed >>> 0;
  const u32 = () => {
    a = (a + 0x6D2B79F5) >>> 0; let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  };
  const below = bound => { for (;;) { const v = u32() >>> 15; if (v < bound) return v; } }; // bound <= 2^17
  return { field: () => below(q), nonzero: () => 1 + below(q - 1), below };
}

// ---------------------------------------------------------------------------
// The forging circuits, written once over an abstract algebra `alg`.
// The plaintext algebra predicts the error; the ciphertext algebra is what the
// evaluator runs. `z[i][c]` is the tag K_i v_c, `pool[c]` is pool column v_c.
// ---------------------------------------------------------------------------
function det3(alg, m) {
  const pr = (a, b, c) => alg.mul(alg.mul(a, b), c);
  const pos = [pr(m[0][0], m[1][1], m[2][2]), pr(m[0][1], m[1][2], m[2][0]), pr(m[0][2], m[1][0], m[2][1])];
  const neg = [pr(m[0][2], m[1][1], m[2][0]), pr(m[0][0], m[1][2], m[2][1]), pr(m[0][1], m[1][0], m[2][2])];
  return alg.sub(alg.add(alg.add(pos[0], pos[1]), pos[2]), alg.add(alg.add(neg[0], neg[1]), neg[2]));
}
function buildErrors(alg, cfg, pool, z) {
  const mulPool = (x, p) => (cfg.poolPublic ? alg.mulPub(x, p) : alg.mul(x, p));
  if (cfg.family === 'multicol') {
    // d_i = (K_i w) u - (K_i u) w added to output column i; u = pool[0], w = pool[1] public.
    const out = [];
    for (let i = 0; i < cfg.used; i++)
      out.push({ col: i, d: alg.sub(alg.mulPub(z[i][1], pool[0]), alg.mulPub(z[i][0], pool[1])) });
    return out;
  }
  const m2 = (r0, r1, a, b) => alg.sub(alg.mul(z[r0][a], z[r1][b]), alg.mul(z[r0][b], z[r1][a]));
  let d;
  if (cfg.s === 1) {
    d = alg.sub(mulPool(z[0][1], pool[0]), mulPool(z[0][0], pool[1]));
  } else if (cfg.s === 2) {
    const a = [m2(0, 1, 1, 2), m2(0, 1, 2, 0), m2(0, 1, 0, 1)]; // a_j = (-1)^j det Z_{\hat j}
    d = alg.add(alg.add(mulPool(a[0], pool[0]), mulPool(a[1], pool[1])), mulPool(a[2], pool[2]));
  } else if (cfg.s === 3 && cfg.circuit === 'leibniz') {
    // Unbalanced: ((z z) z) v. Depth 3 with an encrypted pool, 2 with a public pool.
    const terms = [0, 1, 2, 3].map(del => {
      const rem = [0, 1, 2, 3].filter(j => j !== del);
      const v = det3(alg, [0, 1, 2].map(r => rem.map(j => z[r][j])));
      return mulPool(del % 2 === 0 ? v : alg.neg(v), pool[del]);
    });
    d = terms.reduce((x, y) => alg.add(x, y));
  } else if (cfg.s === 3 && cfg.circuit === 'laplace') {
    // Balanced: d_i = det[Z_0; Z_1; Z_2; V_i] by Laplace expansion along the first
    // two rows, sum over column pairs S of +-det(rows 0,1 | S) det(rows 2,pool | S^c).
    // Every 2x2 minor has depth 1, so the product has depth 2 = ceil(log2(t+1)).
    assert(!cfg.poolPublic, 'the Laplace circuit is for an encrypted pool');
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
  } else {
    throw new Error('unsupported configuration');
  }
  return [{ col: 0, d }];
}
const plainAlg = {
  add: (a, b) => a.map((x, i) => mod(x + b[i])),
  sub: (a, b) => a.map((x, i) => mod(x - b[i])),
  mul: (a, b) => a.map((x, i) => mod(x * b[i])),
  mulPub: (a, p) => a.map((x, i) => mod(x * p[i])),
  neg: a => a.map(x => mod(-x)),
};

function parseArgs() {
  const raw = Object.fromEntries(process.argv.slice(2).map(s => { const i = s.indexOf('='); return [s.slice(0, i), s.slice(i + 1)]; }));
  const num = (k, dflt) => (raw[k] === undefined ? dflt : Number(raw[k]));
  const cfg = { family: raw.family || 'cofactor', t: num('t', 3) };
  cfg.s = cfg.family === 'cofactor' ? num('s', cfg.t) : null;
  cfg.used = cfg.family === 'multicol' ? num('used', cfg.t) : null;
  cfg.poolPublic = cfg.family === 'multicol' ? true : (raw.pool || 'enc') === 'pub';
  cfg.circuit = cfg.family === 'cofactor' ? (cfg.s === 3 ? (raw.circuit || (cfg.poolPublic ? 'leibniz' : 'laplace')) : 'direct') : 'additive';
  cfg.relin = num('relin', 0) === 1;
  cfg.N = num('N', 8192);
  cfg.coeffBits = raw.coeff && raw.coeff !== 'default' ? raw.coeff.split(',').map(Number) : null;
  cfg.n = num('n', 8); cfg.cols = num('cols', 4); cfg.trials = num('trials', 8);
  cfg.keys = raw.keys || 'uniform'; // uniform | accepting
  cfg.seed = num('seed', 20261117); cfg.probe = num('probe', 0) === 1; cfg.out = raw.out || null;
  cfg.poolSize = cfg.family === 'multicol' ? 2 : cfg.s + 1;
  cfg.m = cfg.family === 'multicol' ? cfg.used + 1 : 2;
  assert(['multicol', 'cofactor'].includes(cfg.family));
  assert(['uniform', 'accepting'].includes(cfg.keys));
  assert(cfg.cols >= cfg.poolSize && cfg.n >= cfg.poolSize && cfg.n >= 2);
  if (cfg.family === 'cofactor') assert(cfg.s >= 1 && cfg.s <= 3 && cfg.s <= cfg.t);
  if (cfg.family === 'multicol') assert(cfg.used >= 1 && cfg.used <= cfg.t);
  return cfg;
}

(async () => {
  const cfg = parseArgs();
  const { n, cols, t, m } = cfg;
  const seal = await SEAL();
  const parms = seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(cfg.N);
  parms.setCoeffModulus(cfg.coeffBits ? seal.CoeffModulus.Create(cfg.N, Int32Array.from(cfg.coeffBits)) : seal.CoeffModulus.BFVDefault(cfg.N));
  parms.setPlainModulus(seal.Modulus(q));
  const ctx = seal.Context(parms, true, seal.SecurityLevel.tc128);
  const out = {
    script: 'elc_new_families_bgv.js', authorCode: false, config: cfg, q,
    coeffModulus: cfg.coeffBits || 'BFVDefault', securityLevel: 'tc128', contextValid: ctx.parametersSet(),
    layout: 'one ciphertext per column (n slots); tag scalars replicated over the slots; no rotations',
    verifier: 't-row patch: for every row i and output column j, K_i C\'_j = h\'_ij, g\'_ij = v_o,ij, g\'_ij = alpha h\'_ij',
    sealVersion: seal.Version, nodeVersion: process.version,
    relinKeysGenerated: cfg.relin, galoisKeysGenerated: false,
  };
  const finish = () => {
    const text = JSON.stringify(out, null, 2);
    if (cfg.out) fs.writeFileSync(cfg.out, text + '\n', 'utf8');
    else console.log(text);
    if (cfg.out && out.summary) console.log(path.basename(cfg.out) + ' ' + JSON.stringify(out.summary));
  };
  if (!ctx.parametersSet()) { finish(); return; }

  const rng = makeRng(cfg.seed);
  const column = (M, c) => M.map(r => r[c]);
  const records = [];
  for (let trial = 0; trial < cfg.trials; trial++) {
    // ----- client: instance, keys, tags (plaintext) -----
    let A;
    for (;;) {
      A = Array.from({ length: n }, () => Array.from({ length: cols }, rng.field));
      const poolRows = A.map(r => r.slice(0, cfg.poolSize));
      if (rankMod(poolRows) !== cfg.poolSize) continue;
      if (cfg.family === 'multicol' && mod(A[0][0] * A[1][1] - A[1][0] * A[0][1]) === 0) continue;
      if (cfg.poolPublic && Array.from({ length: cfg.poolSize }, (_, c) => column(A, c)).some(v => v.every(x => x === 0))) continue;
      break;
    }
    const B = Array.from({ length: cols }, () => Array.from({ length: m }, rng.nonzero));
    const poolPlain = Array.from({ length: cfg.poolSize }, (_, c) => column(A, c));
    const tagsOf = K => K.map(k => Array.from({ length: cols }, (_, c) => dot(k, column(A, c))));
    const predict = K => {
      const Z = tagsOf(K);
      return buildErrors(plainAlg, cfg, poolPlain, Z.map(row => row.map(zv => Array(n).fill(zv))));
    };
    const uniformRow = () => Array.from({ length: n }, rng.field);
    let K;
    if (cfg.keys === 'uniform') {
      K = Array.from({ length: t }, uniformRow);
    } else if (cfg.family === 'multicol') {
      // Uniform over {K : all (K_r u, K_r w) on one line, first `used` not all zero}.
      const u = poolPlain[0], w = poolPlain[1];
      const line = rng.below(q + 1), dir = line < q ? [1, line] : [0, 1];
      let lam;
      do { lam = Array.from({ length: t }, rng.field); } while (lam.slice(0, cfg.used).every(x => x === 0));
      const delta = inv(mod(u[0] * w[1] - u[1] * w[0]));
      K = lam.map(l => {
        const k = uniformRow();
        const e0 = mod(l * dir[0] - dot(k, u)), e1 = mod(l * dir[1] - dot(k, w));
        k[0] = mod(k[0] + mod(e0 * w[1] - u[1] * e1) * delta);
        k[1] = mod(k[1] + mod(u[0] * e1 - w[0] * e0) * delta);
        assert(dot(k, u) === mod(l * dir[0]) && dot(k, w) === mod(l * dir[1]));
        return k;
      });
    } else {
      // Uniform over {K : cofactor error of the first s rows is nonzero, remaining rows annihilate it}.
      let head, d;
      do {
        head = Array.from({ length: cfg.s }, uniformRow);
        d = predict(head.concat(Array.from({ length: t - cfg.s }, () => Array(n).fill(0))))[0].d;
      } while (d.every(x => x === 0));
      const p = d.findIndex(x => x !== 0);
      K = head.concat(Array.from({ length: t - cfg.s }, () => {
        const k = uniformRow();
        k[p] = mod(k[p] - dot(k, d) * inv(d[p]));
        assert(dot(k, d) === 0);
        return k;
      }));
    }
    const alpha = rng.nonzero();
    const Z = tagsOf(K);
    const C = Array.from({ length: m }, (_, j) => A.map(r => dot(r, column(B, j)))); // C[j] = column j of AB
    const hExp = K.map(k => C.map(cj => dot(k, cj)));
    const vo = hExp.map(row => row.map(x => mod(alpha * x)));
    const predicted = predict(K);
    if (cfg.family === 'cofactor') {
      for (let i = 0; i < cfg.s; i++) assert(dot(K[i], predicted[0].d) === 0, 'cofactor identity failed');
      if (cfg.s === 3 && !cfg.poolPublic) { // self-test: the two circuits agree up to the overall sign
        const zrep = Z.map(row => row.map(zv => Array(n).fill(zv)));
        const lap = buildErrors(plainAlg, { ...cfg, circuit: 'laplace' }, poolPlain, zrep)[0].d;
        const lei = buildErrors(plainAlg, { ...cfg, circuit: 'leibniz' }, poolPlain, zrep)[0].d;
        assert(eq(lap, lei.map(x => mod(-x))), 'Laplace and Leibniz circuits disagree');
      }
    }
    const errorNonzero = predicted.some(e => e.d.some(x => x !== 0));
    const predictedAccept = predicted.every(e => K.every(k => dot(k, e.d) === 0));

    // ----- FHE objects -----
    const owned = []; const keep = x => { owned.push(x); return x; };
    const kg = keep(seal.KeyGenerator(ctx)), pk = keep(kg.createPublicKey()), sk = keep(kg.secretKey());
    const relinKeys = cfg.relin ? keep(kg.createRelinKeys()) : null;
    const be = keep(seal.BatchEncoder(ctx)), en = keep(seal.Encryptor(ctx, pk)), de = keep(seal.Decryptor(ctx, sk));
    const raw = keep(seal.Evaluator(ctx));
    const pt = xs => keep(be.encode(Int32Array.from(xs.map(x => { const v = mod(x); return v > 32768 ? v - q : v; }))));
    const enc = xs => keep(en.encrypt(pt(xs)));
    const dec = ct => Array.from(be.decode(keep(de.decrypt(ct))).slice(0, n), x => mod(x));
    const rep = x => Array(n).fill(x);

    // ----- client query -----
    const ec = Array.from({ length: cols }, (_, c) => enc(column(A, c)));
    const et = Z.map(row => row.map(zv => enc(rep(zv))));
    const eg = Z.map(row => row.map(zv => enc(rep(mod(alpha * zv)))));
    const ptB = B.map(row => row.map(b => pt(rep(b))));

    // ----- honest evaluation: data, checksum rows, golden rows -----
    const lin = (cts, j) => {
      let acc = null;
      for (let c = 0; c < cts.length; c++) {
        const p = raw.multiplyPlain(cts[c], ptB[c][j]);
        if (acc === null) acc = p; else { const s2 = raw.add(acc, p); acc.delete(); p.delete(); acc = s2; }
      }
      return keep(acc);
    };
    const tH = performance.now();
    const Cct = Array.from({ length: m }, (_, j) => lin(ec, j));
    const Hct = et.map(row => Array.from({ length: m }, (_, j) => lin(row, j)));
    const Gct = eg.map(row => Array.from({ length: m }, (_, j) => lin(row, j)));
    const honestMs = performance.now() - tH;

    // ----- malicious evaluator: only ciphertexts, public values, evaluation keys -----
    const depth = new Map(); const D = x => depth.get(x) || 0;
    const tr = (res, dep) => { depth.set(res, dep); return res; };
    const counts = { ctct: 0, ctpt: 0, relin: 0, addsub: 0 };
    const encAlg = {
      add: (a, b) => { counts.addsub++; return tr(keep(raw.add(a, b)), Math.max(D(a), D(b))); },
      sub: (a, b) => { counts.addsub++; return tr(keep(raw.sub(a, b)), Math.max(D(a), D(b))); },
      neg: a => tr(keep(raw.negate(a)), D(a)),
      mul: (a, b) => {
        counts.ctct++; let r = keep(raw.multiply(a, b));
        if (cfg.relin) { counts.relin++; r = keep(raw.relinearize(r, relinKeys)); }
        return tr(r, Math.max(D(a), D(b)) + 1);
      },
      mulPub: (a, p) => { counts.ctpt++; return tr(keep(raw.multiplyPlain(a, pt(p))), D(a)); },
    };
    const poolEval = cfg.poolPublic ? poolPlain : ec.slice(0, cfg.poolSize);
    const tA = performance.now();
    const errs = buildErrors(encAlg, cfg, poolEval, et);
    const forged = errs.map(e => ({ col: e.col, depth: D(e.d), ct: keep(raw.add(Cct[e.col], e.d)) }));
    const attackMs = performance.now() - tA;

    // ----- client: decrypt and verify -----
    const Chon = Cct.map(dec);
    const Hdec = Hct.map(row => row.map(ct => dec(ct)[0]));
    const Gdec = Gct.map(row => row.map(ct => dec(ct)[0]));
    const verify = Cmat => K.every((k, i) => Cmat.every((cj, j) =>
      dot(k, cj) === Hdec[i][j] && Gdec[i][j] === vo[i][j] && Gdec[i][j] === mod(alpha * Hdec[i][j])));
    const honestCorrect = Chon.every((cj, j) => eq(cj, C[j])) && Hdec.every((r, i) => eq(r, hExp[i])) &&
      Gdec.every((r, i) => eq(r, vo[i])) && verify(Chon);
    const Cforged = Chon.map(cj => cj.slice());
    let decodesToPredicted = true, changedEntries = 0;
    for (const f of forged) {
      const got = dec(f.ct), want = C[f.col].map((x, i) => mod(x + predicted.find(e => e.col === f.col).d[i]));
      if (!eq(got, want)) decodesToPredicted = false;
      changedEntries += got.filter((x, i) => x !== C[f.col][i]).length;
      Cforged[f.col] = got;
    }
    const wrong = changedEntries > 0;
    const verifierAccepts = verify(Cforged);
    const honestNoise = Math.min(...Cct.concat(Hct.flat(), Gct.flat()).map(ct => de.invariantNoiseBudget(ct)));
    const forgedNoise = Math.min(...forged.map(f => de.invariantNoiseBudget(f.ct)));
    let forgedSize = null; try { forgedSize = Math.max(...forged.map(f => f.ct.size)); } catch (e) { forgedSize = null; }
    const rec = {
      trial, honestCorrect, errorNonzero, predictedAccept, decodesToPredicted, wrong, verifierAccepts,
      wrongAccepted: honestCorrect && decodesToPredicted && wrong && verifierAccepts,
      changedEntries, modifiedColumns: forged.length, honestNoise, forgedNoise,
      measuredDepth: Math.max(...forged.map(f => f.depth)), forgedCiphertextSize: forgedSize,
      ops: counts, honestMs: Number(honestMs.toFixed(3)), attackMs: Number(attackMs.toFixed(3)),
    };
    records.push(rec);
    if (!cfg.probe) {
      assert(honestCorrect, 'honest evaluation did not decrypt or verify');
      assert(decodesToPredicted && forgedNoise > 0, 'forgery did not decrypt to the predicted error');
      assert(verifierAccepts === predictedAccept, 'verifier decision differs from the algebraic prediction');
      if (cfg.keys === 'accepting') assert(rec.wrongAccepted, 'accepting-set key was rejected');
    }
    for (let i = owned.length - 1; i >= 0; i--) owned[i].delete();
  }
  const median = xs => { const s = xs.slice().sort((a, b) => a - b); return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2; };
  out.records = records;
  out.summary = {
    trials: records.length,
    honestCorrect: records.filter(r => r.honestCorrect).length,
    decodesToPredicted: records.filter(r => r.decodesToPredicted).length,
    wrongAccepted: records.filter(r => r.wrongAccepted).length,
    wrongRejected: records.filter(r => r.honestCorrect && r.decodesToPredicted && r.wrong && !r.verifierAccepts).length,
    decisionMatchesPrediction: records.filter(r => r.verifierAccepts === r.predictedAccept).length,
    minHonestNoise: Math.min(...records.map(r => r.honestNoise)),
    minForgedNoise: Math.min(...records.map(r => r.forgedNoise)),
    measuredDepth: Math.max(...records.map(r => r.measuredDepth)),
    forgedCiphertextSize: records[0].forgedCiphertextSize,
    ops: records[0].ops,
    medianHonestMs: Number(median(records.map(r => r.honestMs)).toFixed(3)),
    medianAttackMs: Number(median(records.map(r => r.attackMs)).toFixed(3)),
  };
  finish();
})().catch(e => { console.error(e); process.exitCode = 1; });
