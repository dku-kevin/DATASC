// One-column DataSeal equation attack in Microsoft SEAL 4.1.1 / BGV.
// The adversary function uses no plaintext input, k, alpha, public key,
// relinearization key, or rotation key. One ciphertext multiply level.
const assert = require('assert');
const { performance } = require('perf_hooks');
const SEAL = require('node-seal');

(async () => {
  const seal = await SEAL();
  const n = Number(process.argv[2] || 64);
  assert(Number.isSafeInteger(n) && n >= 3 && n <= 256);
  const q = 65537;
  const parms = seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(8192);
  parms.setCoeffModulus(seal.CoeffModulus.BFVDefault(8192));
  parms.setPlainModulus(seal.Modulus(q));
  const context = seal.Context(parms, true, seal.SecurityLevel.tc128);
  assert(context.parametersSet());
  const keys = seal.KeyGenerator(context);
  const encryptor = seal.Encryptor(context, keys.createPublicKey());
  const decryptor = seal.Decryptor(context, keys.secretKey());
  const evaluator = seal.Evaluator(context);
  const encoder = seal.BatchEncoder(context);
  const mod = x => ((x % q) + q) % q;
  const plain = x => encoder.encode(Int32Array.from([mod(x)]));
  const enc = x => encryptor.encrypt(plain(x));
  const dec = ct => mod(Number(encoder.decode(decryptor.decrypt(ct))[0]));
  const add = (a, b) => evaluator.add(a, b);
  const sub = (a, b) => evaluator.sub(a, b);
  const mulPlain = (a, x) => evaluator.multiplyPlain(a, plain(x));

  const A = Array.from({ length: n }, (_, i) => [i + 1, (i * i + 3) % q]);
  const k = Array.from({ length: n }, (_, i) => (3 * i + 7) % q);
  const B = [2, 1]; // A public 2x1 right factor.
  const alpha = 11;
  const dot = xs => xs.reduce((s, x, i) => mod(s + k[i] * x), 0);
  const hA = [0, 1].map(j => dot(A.map(row => row[j])));
  const input = A.map(row => row.map(enc));
  const tags = hA.map(enc);
  const goldenTags = hA.map(x => enc(mod(alpha * x)));

  const t0 = performance.now();
  const result = input.map(row => add(mulPlain(row[0], B[0]), mulPlain(row[1], B[1])));
  const resultTag = add(mulPlain(tags[0], B[0]), mulPlain(tags[1], B[1]));
  const golden = add(mulPlain(goldenTags[0], B[0]), mulPlain(goldenTags[1], B[1]));
  const t1 = performance.now();

  // Everything passed to this function is visible to the untrusted server.
  // It creates a checksum-kernel vector from two input columns and tags.
  function forge(encryptedInput, encryptedTags, honestResult, ev) {
    return honestResult.map((ct, i) => {
      const left = ev.multiply(encryptedTags[1], encryptedInput[i][0]);
      const right = ev.multiply(encryptedTags[0], encryptedInput[i][1]);
      return ev.add(ct, ev.sub(left, right));
    });
  }
  const forged = forge(input, tags, result, evaluator);
  const t2 = performance.now();

  const honestPlain = result.map(dec);
  const forgedPlain = forged.map(dec);
  const h = dec(resultTag);
  const g = dec(golden);
  assert.strictEqual(dot(honestPlain), h);
  assert.strictEqual(dot(forgedPlain), h);
  assert.strictEqual(g, mod(alpha * h));
  const nonzeroErrorCount = forgedPlain.filter((x, i) => x !== honestPlain[i]).length;
  assert(nonzeroErrorCount > 0);
  const minNoiseBits = Math.min(...forged.map(ct => decryptor.invariantNoiseBudget(ct)));
  assert(minNoiseBits > 0);

  console.log(JSON.stringify({
    nodeSealVersion: seal.Version,
    scheme: 'BGV', plainModulus: q, polyModulusDegree: 8192,
    securityLevel: 'tc128', rows: n, outputColumns: 1,
    noRelinearizationKeysGenerated: true, noRotationKeysGenerated: true,
    honestMs: Number((t1 - t0).toFixed(3)),
    attackMs: Number((t2 - t1).toFixed(3)),
    minNoiseBits, nonzeroErrorCount, acceptedIncorrectResult: true,
  }, null, 2));
})().catch(err => { console.error(err); process.exitCode = 1; });
