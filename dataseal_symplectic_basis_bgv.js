// Independent SEAL/BGV instance of the published DataSeal matrix equations.
// Public identity columns expose encrypted k_i as input checksum slots.
// For even n, the invertible alternating map J gives d=Jk with k*d=0
// for every nonzero k. For odd n=3, pairing two coordinates gives a depth-0
// accepted error except when both paired key coordinates vanish.
// This is not the authors' source code.
const assert = require('assert');
const SEAL = require('node-seal');

(async () => {
  const seal = await SEAL();
  const q = 65537;
  const degree = Number(process.argv[2] || 8192);
  const n = Number(process.argv[3] || 4);
  assert(n === 3 || n === 4);
  const parms = seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(degree);
  parms.setCoeffModulus(seal.CoeffModulus.BFVDefault(degree));
  parms.setPlainModulus(seal.Modulus(q));
  const context = seal.Context(parms, true, seal.SecurityLevel.tc128);
  assert(context.parametersSet());
  const keys = seal.KeyGenerator(context);
  const encryptor = seal.Encryptor(context, keys.createPublicKey());
  const decryptor = seal.Decryptor(context, keys.secretKey());
  const encoder = seal.BatchEncoder(context);
  const evaluator = seal.Evaluator(context);
  const mod = x => ((x % q) + q) % q;
  const enc = x => encryptor.encrypt(encoder.encode(Int32Array.from([mod(x)])));
  const dec = ct => mod(Number(encoder.decode(decryptor.decrypt(ct))[0]));
  const mulPlain = (ct, x) => evaluator.multiplyPlain(ct,
    encoder.encode(Int32Array.from([mod(x)])));
  const dot = (xs, ys) => mod(xs.reduce((s, x, i) => s + x * ys[i], 0));

  const privateColumn = [7, 11, 13, 17].slice(0, n);
  const A = Array.from({length: n}, (_, i) =>
    Array.from({length: n}, (_, j) => Number(i === j)).concat(privateColumn[i]));
  const B = [2, 3, 4, 5, 6].slice(0, n + 1);
  const k = [3, 5, 7, 11].slice(0, n);
  const alpha = 13;
  const inputTag = Array.from({length: n + 1}, (_, j) =>
    dot(k, A.map(row => row[j])));
  const encryptedA = A.map(row => row.map(enc));
  const encryptedInputTag = inputTag.map(enc);
  const encryptedInputGolden = inputTag.map(x => enc(mod(alpha * x)));
  const nonzeroTerms = B.map((weight, j) => ({weight, j}))
    .filter(term => term.weight !== 0);
  const encryptedC = encryptedA.map(row => {
    const terms = nonzeroTerms.map(({weight, j}) => mulPlain(row[j], weight));
    return terms.slice(1).reduce((sum, ct) => evaluator.add(sum, ct), terms[0]);
  });
  const tagTerms = nonzeroTerms.map(({weight, j}) =>
    mulPlain(encryptedInputTag[j], weight));
  const goldenTerms = nonzeroTerms.map(({weight, j}) =>
    mulPlain(encryptedInputGolden[j], weight));
  const encryptedH = tagTerms.slice(1).reduce((sum, ct) =>
    evaluator.add(sum, ct), tagTerms[0]);
  const encryptedG = goldenTerms.slice(1).reduce((sum, ct) =>
    evaluator.add(sum, ct), goldenTerms[0]);

  // The malicious evaluator receives encrypted result entries and the
  // encrypted input tags for public identity columns. No secret weights,
  // private data, or public key are used by this function.
  function forge(resultCiphertexts, basisTagCiphertexts) {
    return resultCiphertexts.map((ct, i) => i % 2 === 0
      ? (i + 1 < resultCiphertexts.length
        ? evaluator.add(ct, basisTagCiphertexts[i + 1]) : ct.clone())
      : evaluator.sub(ct, basisTagCiphertexts[i - 1]));
  }
  const forgedC = forge(encryptedC, encryptedInputTag.slice(0, n));
  const honestPlain = encryptedC.map(dec);
  const forgedPlain = forgedC.map(dec);
  const h = dec(encryptedH), g = dec(encryptedG);
  const d = forgedPlain.map((x, i) => mod(x - honestPlain[i]));
  const expectedD = n === 4
    ? [k[1], mod(-k[0]), k[3], mod(-k[2])]
    : [k[1], mod(-k[0]), 0];
  assert.deepStrictEqual(d, expectedD);
  assert(k.some(x => x !== 0));
  assert(d.some(x => x !== 0));
  assert.deepStrictEqual(honestPlain, A.map(row => dot(row, B)));
  assert.strictEqual(dot(k, honestPlain), h);
  assert.strictEqual(dot(k, forgedPlain), h);
  assert.strictEqual(g, mod(alpha * h));
  const minNoiseBits = Math.min(...forgedC.map(ct =>
    decryptor.invariantNoiseBudget(ct)),
    decryptor.invariantNoiseBudget(encryptedH),
    decryptor.invariantNoiseBudget(encryptedG));
  assert(minNoiseBits > 0);

  console.log(JSON.stringify({
    source: 'DataSeal Algorithms 1 and 4 plus Appendix A, independent BGV reproduction',
    nodeSealVersion: seal.Version, scheme: 'BGV', plainModulus: q,
    polyModulusDegree: degree, securityLevel: 'tc128',
    inputShape: [n, n + 1], outputShape: [n, 1],
    publicBasisColumns: n, hasPrivateDataColumn: true,
    A, B, k, alpha, inputTag, honestPlain, forgedPlain,
    error: d, checksum: h, golden: g,
    distributionFreeForEveryNonzeroEvenLengthKey: n % 2 === 0,
    oddLengthUniformKeySuccessFormula: n % 2 === 1 ? '1-q^-2' : null,
    ciphertextCiphertextMultiplicationsInForgery: 0,
    ciphertextPlaintextMultiplicationsInForgery: 0,
    ciphertextAdditionsOrSubtractionsInForgery: n - n % 2,
    noRelinKeysGenerated: true, noRotationKeysGenerated: true,
    minNoiseBits, acceptedIncorrect: true
  }, null, 2));
})().catch(error => { console.error(error); process.exitCode = 1; });
