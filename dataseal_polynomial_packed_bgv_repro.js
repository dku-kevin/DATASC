// Independent reproduction of the equations printed as DataSeal Algorithms
// 3 and 6 (IEEE S&P 2025), with two data entries and the tag in one BGV
// ciphertext. This is not the authors' implementation or packing layout.
const assert = require('assert');
const SEAL = require('node-seal');

(async () => {
  const seal = await SEAL();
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
  const relinKeys = keys.createRelinKeys();
  const galoisKeys = keys.createGaloisKeys();
  const encoder = seal.BatchEncoder(context);
  const evaluator = seal.Evaluator(context);
  const mod = x => ((x % q) + q) % q;
  const plain = xs => encoder.encode(Int32Array.from(xs.map(mod)));
  const decode = ct => Array.from(encoder.decode(decryptor.decrypt(ct)))
    .slice(0, 3).map(mod);
  const mask = (ct, slot) => evaluator.multiplyPlain(ct, plain(
    Array.from({ length: 3 }, (_, i) => Number(i === slot))));
  const power = 2, key = 7;

  function run(data) {
    const p = mod(data[0] * data[1]);
    const golden = mod((key * p) ** power);
    const input = encryptor.encrypt(plain(data.concat(mod(key * p))));
    const rawHonest = evaluator.multiply(input, input);
    // The printed verifier never reads the data slots. This mask requires
    // neither a Galois key nor relinearization of the size-3 ciphertext.
    const zeroedData = mask(rawHonest, 2);
    const honest = evaluator.relinearize(rawHonest, relinKeys);
    const movedToSlot0 = mask(evaluator.rotateRows(honest, 1, galoisKeys), 0);
    const movedToSlot1 = mask(evaluator.rotateRows(honest, -1, galoisKeys), 1);
    const retainedTag = mask(honest, 2);
    const forged = evaluator.add(evaluator.add(movedToSlot0, movedToSlot1), retainedTag);
    const honestValues = decode(honest), forgedValues = decode(forged);
    const zeroedDataValues = decode(zeroedData);
    const printedVerify = xs => xs[2] === golden && xs[2] === mod(key ** power * p);
    const correctedVerify = xs => xs[2] === golden &&
      xs[2] === mod(key ** power * mod(xs[0] * xs[1]));
    assert.notDeepStrictEqual(honestValues.slice(0, 2), forgedValues.slice(0, 2));
    assert.strictEqual(honestValues[2], forgedValues[2]);
    assert(decryptor.invariantNoiseBudget(forged) > 0);
    assert(decryptor.invariantNoiseBudget(zeroedData) > 0);
    return { input: data, inputProduct: p, golden, honestValues, forgedValues,
      zeroedDataValues, zeroedDataPrintedAccepted: printedVerify(zeroedDataValues),
      zeroedDataNoiseBits: decryptor.invariantNoiseBudget(zeroedData),
      printedHonestAccepted: printedVerify(honestValues),
      printedForgeryAccepted: printedVerify(forgedValues),
      correctedHonestAccepted: correctedVerify(honestValues),
      correctedForgeryAccepted: correctedVerify(forgedValues),
      forgedNoiseBits: decryptor.invariantNoiseBudget(forged) };
  }
  const special = run([2, 32769]);
  const generic = run([2, 3]);
  assert(special.printedHonestAccepted && special.printedForgeryAccepted &&
    special.zeroedDataPrintedAccepted);
  assert(!generic.printedHonestAccepted && !generic.printedForgeryAccepted);
  assert(generic.correctedHonestAccepted && generic.correctedForgeryAccepted);
  console.log(JSON.stringify({ nodeSealVersion: seal.Version, scheme: 'BGV',
    plainModulus: q, polyModulusDegree: 8192, power, special, generic }, null, 2));
})().catch(error => { console.error(error); process.exitCode = 1; });
