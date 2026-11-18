// Independent DataSeal matrix-equation reproduction for odd row count n=3.
// With public I_3 input columns, input tags encrypt k. For an F_q-linear
// map M having no eigenvectors over F_q, d=k x (Mk) is nonzero for every
// nonzero k and is orthogonal to k. This is not the authors' source code.
const assert = require('assert');
const SEAL = require('node-seal');

(async () => {
  const seal = await SEAL();
  const q = 65537;
  const degree = Number(process.argv[2] || 8192);
  const probe = process.argv[3] === 'probe';
  // f(x)=x^3+x+4 has no root in F_q, hence is irreducible of degree 3.
  const cubic = x => (((x * x % q) * x + x + 4) % q);
  assert(!Array.from({length: q}, (_, x) => x).some(x => cubic(x) === 0));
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

  const privateColumn = [7, 11, 13];
  const A = Array.from({length: 3}, (_, i) =>
    Array.from({length: 3}, (_, j) => Number(i === j)).concat(privateColumn[i]));
  const B = [2, 3, 4, 5];
  const k = [3, 5, 7], alpha = 13;
  const inputTag = B.map((_, j) => dot(k, A.map(row => row[j])));
  const encryptedA = A.map(row => row.map(enc));
  const encryptedInputTag = inputTag.map(enc);
  const encryptedInputGolden = inputTag.map(x => enc(mod(alpha * x)));
  const linearCombination = (cts, weights) => {
    const terms = cts.map((ct, i) => ({ct, weight: weights[i]}))
      .filter(term => term.weight !== 0)
      .map(term => mulPlain(term.ct, term.weight));
    assert(terms.length > 0);
    return terms.slice(1).reduce((s, ct) => evaluator.add(s, ct), terms[0]);
  };
  const encryptedC = encryptedA.map(row => linearCombination(row, B));
  const encryptedH = linearCombination(encryptedInputTag, B);
  const encryptedG = linearCombination(encryptedInputGolden, B);

  // Only encrypted output entries and the three input checksum slots for
  // public I_3 reach this malicious evaluator. M is the public companion
  // matrix [[0,0,-4],[1,0,-1],[0,1,0]] of f.
  function forge(resultCiphertexts, basisTagCiphertexts) {
    const [k0, k1, k2] = basisTagCiphertexts;
    const mk0 = mulPlain(k2, -4);
    const mk1 = evaluator.sub(k0, k2);
    const mk2 = k1;
    const d0 = evaluator.sub(evaluator.multiply(k1, mk2),
      evaluator.multiply(k2, mk1));
    const d1 = evaluator.sub(evaluator.multiply(k2, mk0),
      evaluator.multiply(k0, mk2));
    const d2 = evaluator.sub(evaluator.multiply(k0, mk1),
      evaluator.multiply(k1, mk0));
    return resultCiphertexts.map((ct, i) =>
      evaluator.add(ct, [d0, d1, d2][i]));
  }
  const forgedC = forge(encryptedC, encryptedInputTag.slice(0, 3));
  const honestPlain = encryptedC.map(dec);
  const forgedPlain = forgedC.map(dec);
  const error = forgedPlain.map((x, i) => mod(x - honestPlain[i]));
  const Mk = [mod(-4 * k[2]), mod(k[0] - k[2]), k[1]];
  const cross = [
    mod(k[1] * Mk[2] - k[2] * Mk[1]),
    mod(k[2] * Mk[0] - k[0] * Mk[2]),
    mod(k[0] * Mk[1] - k[1] * Mk[0])
  ];
  const h = dec(encryptedH), g = dec(encryptedG);
  const honestCorrect = JSON.stringify(honestPlain) ===
    JSON.stringify(A.map(row => dot(row, B)));
  const errorMatchesFormula = JSON.stringify(error) === JSON.stringify(cross);
  const changed = error.some(x => x !== 0);
  const checksumPreserved = dot(k, error) === 0 &&
    dot(k, honestPlain) === h && dot(k, forgedPlain) === h;
  const goldenPreserved = g === mod(alpha * h);
  const minNoiseBits = Math.min(...forgedC.map(ct =>
    decryptor.invariantNoiseBudget(ct)),
    decryptor.invariantNoiseBudget(encryptedH),
    decryptor.invariantNoiseBudget(encryptedG));
  const acceptedIncorrect = honestCorrect && errorMatchesFormula && changed &&
    checksumPreserved && goldenPreserved && minNoiseBits > 0;
  if (!probe) assert(acceptedIncorrect);

  console.log(JSON.stringify({
    source: 'DataSeal Algorithms 1 and 4 plus Appendix A, independent BGV reproduction',
    nodeSealVersion: seal.Version, scheme: 'BGV', plainModulus: q,
    polyModulusDegree: degree, securityLevel: 'tc128',
    irreducibleCubic: 'x^3+x+4', exhaustiveNoRootInField: true,
    inputShape: [3, 4], outputShape: [3, 1],
    publicBasisColumns: 3, hasPrivateDataColumn: true,
    A, B, k, alpha, inputTag, honestPlain, forgedPlain,
    error, checksum: h, golden: g,
    distributionFreeForEveryNonzeroThreeCoordinateKey: true,
    ciphertextCiphertextMultiplicativeDepthInForgery: 1,
    noRelinKeysGenerated: true, noRotationKeysGenerated: true,
    minNoiseBits, honestCorrect, errorMatchesFormula, changed,
    checksumPreserved, goldenPreserved, acceptedIncorrect
  }, null, 2));
})().catch(error => { console.error(error); process.exitCode = 1; });
