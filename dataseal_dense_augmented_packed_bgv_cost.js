// Independent BGV evaluation of the printed DataSeal matrix equations.
// Each encrypted input column packs 64 data slots, an encrypted checksum
// slot, and an encrypted golden slot. This is a plausible layout, not the
// authors' unreleased implementation. Two public input columns are e0,e1.
// The attack needs two rotations (and their evaluation keys) in this layout.
const assert = require('assert');
const { performance } = require('perf_hooks');
const SEAL = require('node-seal');

(async () => {
  const n = Number(process.argv[2] || 64);
  assert(Number.isSafeInteger(n) && n >= 3 && n <= 128);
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
    Array.from({ length: n }, (_, j) => j < 2 ? Number(i === j) :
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
  const mask0 = encode(Array.from({ length: n + 2 }, (_, i) => Number(i === 0)));
  const mask1 = encode(Array.from({ length: n + 2 }, (_, i) => Number(i === 1)));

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
    // Only encrypted inputs, honest ciphertexts, public masks/rotation keys.
    // In SEAL, positive rotateRows moves slot (n) to slot (n-steps).
    const tag1At0 = evaluator.rotateRows(encryptedInput[1], n, rotationKeys);
    const tag0At1 = evaluator.rotateRows(encryptedInput[0], n - 1, rotationKeys);
    const left = evaluator.multiplyPlain(tag1At0, mask0);
    const right = evaluator.multiplyPlain(tag0At1, mask1);
    const error = evaluator.sub(left, right);
    const forged = honestOutput.slice();
    forged[0] = evaluator.add(forged[0], error);
    tag1At0.delete(); tag0At1.delete(); left.delete(); right.delete(); error.delete();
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
  assert.strictEqual(changed, 2);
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
    encryptedInputCiphertexts: n, publicBasisColumns: 2,
    privateInputColumns: n - 2,
    honestCiphertextPlaintextMultiplications: n * n,
    forgeCiphertextCiphertextMultiplications: 0,
    forgeCiphertextPlaintextMultiplications: 2,
    forgeRotations: 2, rotationKeysRequired: true,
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
