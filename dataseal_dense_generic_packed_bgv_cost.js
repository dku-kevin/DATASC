// Independent BGV evaluation of the printed DataSeal matrix equations.
// Each encrypted input column packs data slots, an encrypted checksum slot,
// and an encrypted golden slot. This is a plausible layout, not the authors'
// unreleased implementation. No input column is assumed public. The attacker
// extracts and broadcasts two encrypted tags with public rotations, then
// computes an input-derived checksum-kernel error.
const assert = require('assert');
const { performance } = require('perf_hooks');
const SEAL = require('node-seal');

(async () => {
  const n = Number(process.argv[2] || 64);
  assert(Number.isSafeInteger(n) && n >= 4 && n <= 128 && (n & (n - 1)) === 0);
  const q = 65537;
  const mod = x => ((x % q) + q) % q;
  const seal = await SEAL();
  const parms = seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(8192);
  parms.setCoeffModulus(seal.CoeffModulus.BFVDefault(8192));
  parms.setPlainModulus(seal.Modulus(q));
  const context = seal.Context(parms, true, seal.SecurityLevel.tc128);
  assert(context.parametersSet());
  const keys = seal.KeyGenerator(context);
  const encoder = seal.BatchEncoder(context);
  const encryptor = seal.Encryptor(context, keys.createPublicKey());
  const decryptor = seal.Decryptor(context, keys.secretKey());
  const evaluator = seal.Evaluator(context);
  const rotationKeys = keys.createGaloisKeys();
  const encode = xs => encoder.encode(Int32Array.from(xs.map(mod)));
  const enc = xs => {
    const pt = encode(xs);
    const ct = encryptor.encrypt(pt);
    pt.delete();
    return ct;
  };
  const dec = ct => {
    const pt = decryptor.decrypt(ct);
    const values = Array.from(encoder.decode(pt).slice(0, n + 2), mod);
    pt.delete();
    return values;
  };
  const A = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) =>
      1 + ((17 * i + 11 * j + i * j) % 9)));
  const B = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => 1 + ((7 * i + 13 * j + 3 * i * j) % 7)));
  const k = Array.from({ length: n }, (_, i) => 1 + ((5 * i + 3) % 31));
  const alpha = 13;
  const dot = xs => mod(xs.reduce((s, x, i) => s + k[i] * x, 0));
  const inputTags = Array.from({ length: n }, (_, j) =>
    dot(A.map(row => row[j])));
  const input = Array.from({ length: n }, (_, j) => enc([
    ...A.map(row => row[j]), inputTags[j], mod(alpha * inputTags[j]),
  ]));
  const plainCache = new Map();
  for (let x = 1; x <= 7; x++) plainCache.set(x, encode(Array(n + 2).fill(x)));
  const tagMask = encode(Array.from({ length: n + 2 }, (_, i) => Number(i === n)));
  const dataMask = encode(Array.from({ length: n + 2 }, (_, i) => Number(i < n)));

  function evaluate(columns) {
    return Array.from({ length: n }, (_, j) => {
      let acc = null;
      for (let i = 0; i < n; i++) {
        const term = evaluator.multiplyPlain(columns[i], plainCache.get(B[i][j]));
        if (acc === null) acc = term;
        else {
          const next = evaluator.add(acc, term);
          acc.delete();
          term.delete();
          acc = next;
        }
      }
      return acc;
    });
  }

  function forgeOneColumn(encryptedInput, honestOutput) {
    // Only server-visible ciphertexts and public masks/rotation keys.
    // Isolate tag slot n, move it to slot 0, then double-copy across data slots.
    function broadcastTag(ct) {
      const isolated = evaluator.multiplyPlain(ct, tagMask);
      let acc = evaluator.rotateRows(isolated, n, rotationKeys);
      isolated.delete();
      for (let step = 1; step < n; step *= 2) {
        const shifted = evaluator.rotateRows(acc, -step, rotationKeys);
        const next = evaluator.add(acc, shifted);
        acc.delete(); shifted.delete(); acc = next;
      }
      return acc;
    }
    const tag1 = broadcastTag(encryptedInput[1]);
    const tag0 = broadcastTag(encryptedInput[0]);
    const data0 = evaluator.multiplyPlain(encryptedInput[0], dataMask);
    const data1 = evaluator.multiplyPlain(encryptedInput[1], dataMask);
    const left = evaluator.multiply(tag1, data0);
    const right = evaluator.multiply(tag0, data1);
    const error = evaluator.sub(left, right);
    const forged = honestOutput.slice();
    forged[0] = evaluator.add(forged[0], error);
    tag1.delete(); tag0.delete(); data0.delete(); data1.delete();
    left.delete(); right.delete(); error.delete();
    return forged;
  }

  const t0 = performance.now();
  const honest = evaluate(input);
  const t1 = performance.now();
  const forged = forgeOneColumn(input, honest);
  const t2 = performance.now();
  const honestPlain = honest.map(dec);
  const forgedPlain = forged.map(dec);
  const t3 = performance.now();
  let changed = 0;
  for (let j = 0; j < n; j++) {
    const expectedTag = mod(inputTags.reduce((s, x, i) => s + x * B[i][j], 0));
    for (let i = 0; i < n; i++) {
      const expected = mod(A[i].reduce((s, x, l) => s + x * B[l][j], 0));
      assert.strictEqual(honestPlain[j][i], expected);
      if (forgedPlain[j][i] !== expected) changed++;
    }
    assert.strictEqual(honestPlain[j][n], expectedTag);
    assert.strictEqual(forgedPlain[j][n], expectedTag);
    assert.strictEqual(honestPlain[j][n + 1], mod(alpha * expectedTag));
    assert.strictEqual(forgedPlain[j][n + 1], mod(alpha * expectedTag));
    assert.strictEqual(dot(forgedPlain[j].slice(0, n)), expectedTag);
  }
  assert(changed > 0);
  const noiseBits = Math.min(...forged.map(ct => decryptor.invariantNoiseBudget(ct)));
  assert(noiseBits > 0);
  const honestMs = t1 - t0, forgeMs = t2 - t1;
  console.log(JSON.stringify({
    source: 'Independent packed-column implementation of printed DataSeal matrix checks',
    authorImplementationTested: false,
    nodeSealVersion: seal.Version, scheme: 'BGV', plainModulus: q,
    polyModulusDegree: 8192, securityLevel: 'tc128',
    packing: 'one ciphertext per augmented input/output column',
    dimensions: { rows: n, inner: n, columns: n },
    encryptedInputCiphertexts: n, publicBasisColumns: 0,
    privateInputColumns: n,
    honestCiphertextPlaintextMultiplications: n * n,
    forgeCiphertextCiphertextMultiplications: 2,
    forgeCiphertextPlaintextMultiplications: 4,
    forgeRotations: 2 * (1 + Math.log2(n)), rotationKeysRequired: true,
    noRelinearizationKeysGenerated: true,
    honestEvalMs: Number(honestMs.toFixed(3)),
    forgeMs: Number(forgeMs.toFixed(3)),
    clientDecryptMs: Number((t3 - t2).toFixed(3)),
    forgeOverHonestPercent: Number((100 * forgeMs / honestMs).toFixed(3)),
    changedOutputEntries: changed,
    minimumOutputNoiseBits: noiseBits,
    acceptedIncorrect: true,
  }, null, 2));
})().catch(err => { console.error(err); process.exitCode = 1; });
