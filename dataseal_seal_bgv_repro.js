// DataSeal IEEE S&P 2025 Algorithms 1 and 4, using Microsoft SEAL
// 4.1.1 through node-seal 5.1.1. This is an independent implementation of
// the published equations, not the authors' implementation.
const assert = require('assert');
const SEAL = require('node-seal');

(async () => {
  const seal = await SEAL();
  const modulus = 65537;
  const encParms = seal.EncryptionParameters(seal.SchemeType.bgv);
  encParms.setPolyModulusDegree(8192);
  encParms.setCoeffModulus(seal.CoeffModulus.BFVDefault(8192));
  encParms.setPlainModulus(seal.Modulus(modulus));
  const context = seal.Context(encParms, true, seal.SecurityLevel.tc128);
  assert(context.parametersSet(), 'invalid BGV parameters');
  const keys = seal.KeyGenerator(context);
  const publicKey = keys.createPublicKey();
  const secretKey = keys.secretKey();
  const relinKeys = keys.createRelinKeys();
  const galoisKeys = keys.createGaloisKeys();
  const encoder = seal.BatchEncoder(context);
  const encryptor = seal.Encryptor(context, publicKey);
  const decryptor = seal.Decryptor(context, secretKey);
  const evaluator = seal.Evaluator(context);

  const A = [[1, 2, 3], [4, 5, 6], [7, 8, 10]];
  const B = [[2, 1, 1], [1, 2, 1], [1, 1, 2]];
  const k = [3, 5, 7];
  const alpha = 11;
  const mod = x => ((x % modulus) + modulus) % modulus;
  const plain = x => encoder.encode(Int32Array.from([mod(x)]));
  const plainVec = xs => encoder.encode(Int32Array.from(xs.map(mod)));
  const enc = x => encryptor.encrypt(plain(x));
  const dec = ct => Number(encoder.decode(decryptor.decrypt(ct))[0]);
  const decVec = ct => Array.from(encoder.decode(decryptor.decrypt(ct))).slice(0, 15);
  const add = (a, b) => evaluator.add(a, b);
  const sub = (a, b) => evaluator.sub(a, b);
  const mul = (a, b) => evaluator.relinearize(evaluator.multiply(a, b), relinKeys);
  const mulPlain = (a, b) => evaluator.multiplyPlain(a, plain(b));
  const rotate = (ct, steps) => evaluator.rotateRows(ct, steps, galoisKeys);
  const rowTimesMatrix = (row, mat) => mat[0].map((_, j) =>
    row.reduce((acc, ct, i) => add(acc, mulPlain(ct, mat[i][j])), enc(0)));
  const matmul = (a, b) => a.map(row => rowTimesMatrix(row, b));
  const weighted = matrix => matrix[0].map((_, j) =>
    matrix.reduce((acc, row, i) => mod(acc + k[i] * row[j]), 0));
  const verify = (c, h, g, golden) =>
    g.every((ct, j) => dec(ct) === golden[j]) &&
    h.every((ct, j) => dec(ct) === weighted(c.map(row => row.map(dec)))[j]);

  // Client encoding, then honest server evaluation.
  const encA = A.map(row => row.map(enc));
  const hA = weighted(A);
  const encHA = hA.map(enc);
  const encGA = hA.map(x => enc(mod(alpha * x)));
  const C = matmul(encA, B);
  const H = rowTimesMatrix(encHA, B);
  const G = rowTimesMatrix(encGA, B);
  const golden = G.map(dec);
  assert(verify(C, H, G, golden));

  // Attack 1: splice zeros into the result and first checksum row.
  const zeroC = C.map(row => row.map(() => enc(0)));
  const zeroH = H.map(() => enc(0));
  assert(verify(zeroC, zeroH, G, golden));

  // Pack the independently evaluated ciphertexts with homomorphic rotations.
  // The server never decrypts an entry while building the packed output.
  const packedHonestValues = C.flatMap(row => row.map(dec)).concat(H.map(dec), G.map(dec));
  const allEntries = C.flat().concat(H, G);
  const packedOutput = allEntries.reduce((acc, ct, slot) => add(acc, rotate(ct, -slot)), enc(0));
  assert.deepStrictEqual(decVec(packedOutput), packedHonestValues);

  // Attack 1 also works when all output entries share one SIMD ciphertext:
  // multiply by a public mask that retains only the three golden slots.
  const goldenOnlyMask = plainVec(Array(12).fill(0).concat([1, 1, 1]));
  const packedForgery = evaluator.multiplyPlain(packedOutput, goldenOnlyMask);
  const packedForgedValues = decVec(packedForgery);
  assert.deepStrictEqual(packedForgedValues, Array(12).fill(0).concat(golden));

  // Attack 2 from the same packed ciphertext. Public rotations and masks
  // expose an encrypted scalar in slot zero; the server never sees its value.
  const slotZeroMask = plainVec([1]);
  const project = slot => evaluator.multiplyPlain(rotate(packedOutput, slot), slotZeroMask);
  const packedH0 = project(9);
  const packedH1 = project(10);
  let packedDelta = enc(0);
  for (let i = 0; i < C.length; i++) {
    const packedC0 = project(3 * i);
    const packedC1 = project(3 * i + 1);
    const delta = sub(mul(packedH1, packedC0), mul(packedH0, packedC1));
    packedDelta = add(packedDelta, rotate(delta, -(3 * i)));
  }
  const packedKernelForgery = add(packedOutput, packedDelta);
  const packedKernelValues = decVec(packedKernelForgery);
  assert.notDeepStrictEqual(packedKernelValues.slice(0, 9), packedHonestValues.slice(0, 9));
  assert.deepStrictEqual(packedKernelValues.slice(9), packedHonestValues.slice(9));
  const packedKernelMatrix = [0, 1, 2].map(i => packedKernelValues.slice(3 * i, 3 * i + 3));
  assert.deepStrictEqual(weighted(packedKernelMatrix), H.map(dec));

  // Attack 2: synthesize an encrypted vector in the secret checksum kernel.
  // The server uses only C and H ciphertexts, without k or alpha.
  const forged = C.map(row => row.slice());
  for (let i = 0; i < C.length; i++) {
    const delta = sub(mul(H[1], C[i][0]), mul(H[0], C[i][1]));
    forged[i][0] = add(C[i][0], delta);
  }
  assert(verify(forged, H, G, golden));
  assert.deepStrictEqual(G.map(dec), H.map(ct => mod(alpha * dec(ct))));
  assert.notDeepStrictEqual(forged.map(row => row.map(dec)), C.map(row => row.map(dec)));

  // Even a one-column result is vulnerable when the encrypted input A
  // supplies two independent columns and their encrypted checksums.
  const singleColumnB = [[2], [1], [3]];
  const singleColumnC = matmul(encA, singleColumnB);
  const singleColumnH = rowTimesMatrix(encHA, singleColumnB);
  const singleColumnG = rowTimesMatrix(encGA, singleColumnB);
  const singleColumnGolden = singleColumnG.map(dec);
  assert(verify(singleColumnC, singleColumnH, singleColumnG, singleColumnGolden));
  const forgedSingleColumn = singleColumnC.map(row => row.slice());
  for (let i = 0; i < A.length; i++) {
    const delta = sub(mul(encHA[1], encA[i][0]), mul(encHA[0], encA[i][1]));
    forgedSingleColumn[i][0] = add(singleColumnC[i][0], delta);
  }
  assert(verify(forgedSingleColumn, singleColumnH, singleColumnG, singleColumnGolden));
  assert.notDeepStrictEqual(forgedSingleColumn.map(row => row.map(dec)),
    singleColumnC.map(row => row.map(dec)));

  // No relinearization or rotation key is needed for this one-level
  // ciphertext product. SEAL can decrypt the resulting larger ciphertext.
  const forgedWithoutEvalKeys = singleColumnC.map(row => row.slice());
  for (let i = 0; i < A.length; i++) {
    const delta = sub(evaluator.multiply(encHA[1], encA[i][0]),
      evaluator.multiply(encHA[0], encA[i][1]));
    forgedWithoutEvalKeys[i][0] = add(singleColumnC[i][0], delta);
  }
  assert(verify(forgedWithoutEvalKeys, singleColumnH, singleColumnG, singleColumnGolden));
  assert.notDeepStrictEqual(forgedWithoutEvalKeys.map(row => row.map(dec)),
    singleColumnC.map(row => row.map(dec)));

  // The input-derived one-column attack also works when each augmented
  // matrix is carried by one SIMD ciphertext; here public rotations and
  // masks extract encrypted slots without revealing their values.
  const pack = entries => entries.reduce((acc, ct, slot) =>
    add(acc, rotate(ct, -slot)), enc(0));
  const packedInput = pack(encA.flat().concat(encHA, encGA));
  const packedSingleColumn = pack(singleColumnC.flat().concat(singleColumnH, singleColumnG));
  const inputSlot = slot => evaluator.multiplyPlain(rotate(packedInput, slot), slotZeroMask);
  const packedHA0 = inputSlot(9);
  const packedHA1 = inputSlot(10);
  let packedInputDelta = enc(0);
  for (let i = 0; i < A.length; i++) {
    const delta = sub(mul(packedHA1, inputSlot(3 * i)),
      mul(packedHA0, inputSlot(3 * i + 1)));
    packedInputDelta = add(packedInputDelta, rotate(delta, -i));
  }
  const packedSingleColumnForgery = add(packedSingleColumn, packedInputDelta);
  const packedSingleColumnValues = decVec(packedSingleColumnForgery).slice(0, 5).map(mod);
  assert.deepStrictEqual(weighted(packedSingleColumnValues.slice(0, 3).map(x => [x])),
    singleColumnH.map(dec));
  assert.deepStrictEqual(packedSingleColumnValues.slice(3),
    singleColumnH.concat(singleColumnG).map(dec));
  assert.notDeepStrictEqual(packedSingleColumnValues.slice(0, 3),
    singleColumnC.map(row => dec(row[0])));

  // Algorithm 5's addition check uses one secret weighted checksum row
  // and a client-held golden row. The same kernel construction survives.
  const encB = B.map(row => row.map(enc));
  const encHB = weighted(B).map(enc);
  const addC = encA.map((row, i) => row.map((ct, j) => add(ct, encB[i][j])));
  const addH = encHA.map((ct, j) => add(ct, encHB[j]));
  const addGolden = addH.map(dec);
  assert(addH.every((ct, j) => dec(ct) === weighted(addC.map(row => row.map(dec)))[j]));
  const forgedAdd = addC.map(row => row.slice());
  for (let i = 0; i < addC.length; i++) {
    const delta = sub(mul(addH[1], addC[i][0]), mul(addH[0], addC[i][1]));
    forgedAdd[i][0] = add(addC[i][0], delta);
  }
  assert(addH.every((ct, j) => dec(ct) === addGolden[j]));
  assert(addH.every((ct, j) => dec(ct) === weighted(forgedAdd.map(row => row.map(dec)))[j]));
  assert.notDeepStrictEqual(forgedAdd.map(row => row.map(dec)), addC.map(row => row.map(dec)));

  // Addition is vulnerable even when both operands and the result have
  // one column: the two operands themselves supply the vector pool.
  const singleAddC = encA.map((row, i) => [add(row[0], encB[i][0])]);
  const singleAddH = add(encHA[0], encHB[0]);
  const forgedSingleAdd = singleAddC.map(row => row.slice());
  for (let i = 0; i < A.length; i++) {
    const delta = sub(mul(encHB[0], encA[i][0]), mul(encHA[0], encB[i][0]));
    forgedSingleAdd[i][0] = add(singleAddC[i][0], delta);
  }
  const singleAddValues = forgedSingleAdd.map(row => row.map(ct => mod(dec(ct))));
  assert.deepStrictEqual(weighted(singleAddValues), [dec(singleAddH)]);
  assert.notDeepStrictEqual(singleAddValues, singleAddC.map(row => row.map(dec)));

  // A hypothetical patch with two independent hidden checksum rows is
  // vulnerable too: three checksum columns have a determinant relation.
  const k2 = [2, 3, 11];
  const weighted2 = matrix => matrix[0].map((_, j) =>
    matrix.reduce((acc, row, i) => mod(acc + k2[i] * row[j]), 0));
  const encH2A = weighted2(A).map(enc);
  const H2 = rowTimesMatrix(encH2A, B);
  const minors = [
    sub(mul(H[1], H2[2]), mul(H[2], H2[1])),
    sub(mul(H[2], H2[0]), mul(H[0], H2[2])),
    sub(mul(H[0], H2[1]), mul(H[1], H2[0])),
  ];
  const forgedTwoTags = C.map(row => row.slice());
  for (let i = 0; i < C.length; i++) {
    const delta = minors.reduce((acc, coefficient, j) =>
      add(acc, mul(coefficient, C[i][j])), enc(0));
    forgedTwoTags[i][0] = add(C[i][0], delta);
  }
  const twoTagValues = forgedTwoTags.map(row => row.map(dec));
  assert.deepStrictEqual(weighted(twoTagValues), H.map(dec));
  assert.deepStrictEqual(weighted2(twoTagValues), H2.map(dec));
  assert.notDeepStrictEqual(twoTagValues, C.map(row => row.map(dec)));

  // The same hypothetical two-checksum patch fails for a one-column
  // result, using three columns of the encrypted input instead.
  const inputMinors = [
    sub(mul(encHA[1], encH2A[2]), mul(encHA[2], encH2A[1])),
    sub(mul(encHA[2], encH2A[0]), mul(encHA[0], encH2A[2])),
    sub(mul(encHA[0], encH2A[1]), mul(encHA[1], encH2A[0])),
  ];
  const forgedTwoTagsSingleColumn = singleColumnC.map(row => row.slice());
  for (let i = 0; i < A.length; i++) {
    const delta = inputMinors.reduce((acc, coefficient, j) =>
      add(acc, mul(coefficient, encA[i][j])), enc(0));
    forgedTwoTagsSingleColumn[i][0] = add(singleColumnC[i][0], delta);
  }
  const twoTagsSingleColumnValues = forgedTwoTagsSingleColumn.map(row => row.map(ct => mod(dec(ct))));
  assert.deepStrictEqual(weighted(twoTagsSingleColumnValues), singleColumnH.map(dec));
  assert.deepStrictEqual(weighted2(twoTagsSingleColumnValues),
    rowTimesMatrix(encH2A, singleColumnB).map(dec));
  assert.notDeepStrictEqual(twoTagsSingleColumnValues,
    singleColumnC.map(row => row.map(dec)));

  console.log(JSON.stringify({
    sealVersion: seal.Version,
    scheme: 'BGV',
    plainModulus: modulus,
    polyModulusDegree: 8192,
    honest: C.map(row => row.map(dec)),
    zeroForgery: zeroC.map(row => row.map(dec)),
    kernelForgery: forged.map(row => row.map(dec)),
    acceptedZero: true,
    acceptedPackedZero: true,
    acceptedKernel: true,
    acceptedSingleColumnKernel: true,
    acceptedWithoutRelinOrRotationKeys: true,
    acceptedPackedSingleColumnKernel: true,
    packedSingleColumnForgery: packedSingleColumnValues,
    singleColumnHonest: singleColumnC.map(row => row.map(dec)),
    singleColumnForgery: forgedSingleColumn.map(row => row.map(ct => mod(dec(ct)))),
    acceptedPackedKernel: true,
    packedKernelForgery: packedKernelMatrix,
    acceptedAdditionKernel: true,
    acceptedSingleColumnAdditionKernel: true,
    additionHonest: addC.map(row => row.map(dec)),
    additionForgery: forgedAdd.map(row => row.map(dec)),
    singleColumnAdditionForgery: singleAddValues,
    acceptedTwoTagKernel: true,
    twoTagForgery: twoTagValues,
    acceptedTwoTagSingleColumnKernel: true,
    twoTagSingleColumnForgery: twoTagsSingleColumnValues,
    minKernelNoiseBudgetBits: Math.min(...forged.map(row => decryptor.invariantNoiseBudget(row[0]))),
    minSingleColumnNoiseBudgetBits: Math.min(...forgedSingleColumn.map(row => decryptor.invariantNoiseBudget(row[0]))),
    minNoEvalKeysNoiseBudgetBits: Math.min(...forgedWithoutEvalKeys.map(row => decryptor.invariantNoiseBudget(row[0]))),
    minPackedSingleColumnNoiseBudgetBits: decryptor.invariantNoiseBudget(packedSingleColumnForgery),
    minSingleColumnAdditionNoiseBudgetBits: Math.min(...forgedSingleAdd.map(row => decryptor.invariantNoiseBudget(row[0]))),
    minTwoTagNoiseBudgetBits: Math.min(...forgedTwoTags.map(row => decryptor.invariantNoiseBudget(row[0]))),
    minTwoTagSingleColumnNoiseBudgetBits: Math.min(...forgedTwoTagsSingleColumn.map(row => decryptor.invariantNoiseBudget(row[0]))),
  }, null, 2));
})().catch(err => { console.error(err); process.exitCode = 1; });
