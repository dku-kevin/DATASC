// Independent dense matrix-product chosen-input attack on printed DataSeal
// equations, not the authors' implementation. Two public input columns are
// e0 and e1, while all other input columns are treated as private.
// The forgery needs ciphertext-plaintext masks but no ciphertext multiplication.
const assert = require('assert');
const { performance } = require('perf_hooks');
const SEAL = require('node-seal');

function forgeOneColumn(ev, encryptedInputTags, honestOutput, mask0, mask1) {
  // Server-visible encrypted tags and public row masks only. No secret k,
  // alpha, private input, encryption/decryption key, or evaluation keys.
  const left = ev.multiplyPlain(encryptedInputTags[1], mask0);
  const right = ev.multiplyPlain(encryptedInputTags[0], mask1);
  const error = ev.sub(left, right);
  const forged = honestOutput.slice();
  forged[0] = ev.add(forged[0], error);
  left.delete();
  right.delete();
  error.delete();
  return forged;
}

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
  const encode = xs => encoder.encode(Int32Array.from(xs.map(mod)));
  const enc = xs => {
    const pt = encode(xs);
    const ct = encryptor.encrypt(pt);
    pt.delete();
    return ct;
  };
  const dec = ct => {
    const pt = decryptor.decrypt(ct);
    const values = Array.from(encoder.decode(pt).slice(0, n), mod);
    pt.delete();
    return values;
  };
  const repeat = x => Array(n).fill(mod(x));

  // The first two A columns are public basis vectors. Other A columns and k
  // are client secrets; B is a public dense right factor.
  const A = Array.from({length: n}, (_, i) =>
    Array.from({length: n}, (_, j) => j < 2 ? Number(i === j) :
      1 + ((17 * i + 11 * j + i * j) % 9)));
  const B = Array.from({length: n}, (_, i) =>
    Array.from({length: n}, (_, j) => 1 + ((7 * i + 13 * j + 3 * i * j) % 7)));
  const k = Array.from({length: n}, (_, i) => 1 + ((5 * i + 3) % 31));
  const alpha = 13;
  const dot = xs => mod(xs.reduce((s, x, i) => s + k[i] * x, 0));
  const inputTags = Array.from({length: n}, (_, j) => dot(A.map(row => row[j])));
  const encryptedInput = Array.from({length: n}, (_, j) => enc(A.map(row => row[j])));
  const encryptedInputTags = inputTags.map(x => enc(repeat(x)));
  const encryptedGoldenInput = inputTags.map(x => enc(repeat(mod(alpha * x))));
  const plainCache = new Map();
  for (let x = 1; x <= 7; x++) plainCache.set(x, encode(repeat(x)));
  const publicMask0 = encode(Array.from({length: n}, (_, i) => Number(i === 0)));
  const publicMask1 = encode(Array.from({length: n}, (_, i) => Number(i === 1)));

  function evaluateRow(inputColumns) {
    return Array.from({length: n}, (_, j) => {
      let acc = null;
      for (let i = 0; i < n; i++) {
        const term = evaluator.multiplyPlain(inputColumns[i], plainCache.get(B[i][j]));
        if (acc === null) {
          acc = term;
        } else {
          const next = evaluator.add(acc, term);
          acc.delete();
          term.delete();
          acc = next;
        }
      }
      return acc;
    });
  }

  const t0 = performance.now();
  const honestOutput = evaluateRow(encryptedInput);
  const honestTags = evaluateRow(encryptedInputTags);
  const honestGolden = evaluateRow(encryptedGoldenInput);
  const t1 = performance.now();
  const forgedOutput = forgeOneColumn(evaluator, encryptedInputTags,
    honestOutput, publicMask0, publicMask1);
  const t2 = performance.now();

  const honestPlain = honestOutput.map(dec);
  const forgedPlain = forgedOutput.map(dec);
  const h = honestTags.map(ct => dec(ct)[0]);
  const g = honestGolden.map(ct => dec(ct)[0]);
  const t3 = performance.now();
  let changed = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const expected = mod(A[i].reduce((s, x, l) => s + x * B[l][j], 0));
      assert.strictEqual(honestPlain[j][i], expected);
      if (forgedPlain[j][i] !== honestPlain[j][i]) changed++;
    }
    assert.strictEqual(dot(honestPlain[j]), h[j]);
    assert.strictEqual(dot(forgedPlain[j]), h[j]);
    assert.strictEqual(g[j], mod(alpha * h[j]));
  }
  assert.strictEqual(changed, 2);
  const noiseBits = Math.min(...forgedOutput.map(ct =>
    decryptor.invariantNoiseBudget(ct)));
  assert(noiseBits > 0);
  const honestMs = t1 - t0;
  const forgeMs = t2 - t1;
  console.log(JSON.stringify({
    source: 'Independent chosen-input implementation of printed DataSeal matrix checks',
    authorImplementationTested: false,
    nodeSealVersion: seal.Version,
    scheme: 'BGV', plainModulus: q, polyModulusDegree: 8192,
    securityLevel: 'tc128', packing: 'one ciphertext per matrix column',
    dimensions: {rows: n, inner: n, columns: n},
    encryptedInputCiphertexts: n,
    encryptedInputTagCiphertexts: n,
    encryptedGoldenInputCiphertexts: n,
    publicBasisColumns: 2,
    privateInputColumns: n - 2,
    honestCiphertextPlaintextMultiplications: 3 * n * n,
    forgeCiphertextCiphertextMultiplications: 0,
    forgeCiphertextPlaintextMultiplications: 2,
    forgeCiphertextAdditionsOrSubtractions: 2,
    noRelinearizationKeysGenerated: true,
    noRotationKeysGenerated: true,
    honestEvalMs: Number(honestMs.toFixed(3)),
    forgeMs: Number(forgeMs.toFixed(3)),
    clientDecryptMs: Number((t3 - t2).toFixed(3)),
    forgeOverHonestPercent: Number((100 * forgeMs / honestMs).toFixed(3)),
    changedOutputEntries: changed,
    minimumOutputNoiseBits: noiseBits,
    acceptedIncorrect: true,
  }, null, 2));
})().catch(err => { console.error(err); process.exitCode = 1; });
