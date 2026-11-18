// Reproduce the equations printed as DataSeal Algorithms 3 and 6 in
// IEEE S&P 2025. This is not the authors' unavailable implementation.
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
  const encoder = seal.BatchEncoder(context);
  const evaluator = seal.Evaluator(context);
  const mod = x => ((x % q) + q) % q;
  const enc = x => encryptor.encrypt(encoder.encode(Int32Array.from([mod(x)])));
  const dec = ct => mod(Number(encoder.decode(decryptor.decrypt(ct))[0]));
  const product = xs => xs.reduce((p, x) => mod(p * x), 1);
  const key = 7, power = 2;

  function run(column) {
    const inputProduct = product(column);
    const inputTag = mod(key * inputProduct); // Algorithm 3.
    const golden = mod(inputTag ** power);
    const encryptedInput = column.map(enc);
    const encryptedTag = enc(inputTag);
    const honestResult = encryptedInput.map(ct => evaluator.multiply(ct, ct));
    const returnedTag = evaluator.multiply(encryptedTag, encryptedTag);
    const forgedResult = honestResult.slice().reverse(); // No extra FHE operation.
    const check = (result, tag) => {
      void result; // Algorithm 6's printed checks never use result.
      return dec(tag) === golden &&
        dec(tag) === mod((key ** power) * inputProduct);
    };
    const naturalCorrection = (result, tag) =>
      dec(tag) === golden &&
      dec(tag) === mod((key ** power) * product(result.map(dec)));
    return {
      input: column,
      inputProduct,
      honestResult: honestResult.map(dec),
      forgedResult: forgedResult.map(dec),
      returnedTag: dec(returnedTag),
      golden,
      printedThirdCheckValue: mod((key ** power) * inputProduct),
      honestAccepted: check(honestResult, returnedTag),
      forgeryAccepted: check(forgedResult, returnedTag),
      naturalCorrectionHonestAccepted: naturalCorrection(honestResult, returnedTag),
      naturalCorrectionPermutationAccepted: naturalCorrection(forgedResult, returnedTag),
      minForgedNoiseBits: Math.min(...forgedResult.map(ct => decryptor.invariantNoiseBudget(ct))),
    };
  }

  const special = run([2, 32769]); // 2 * 32769 = 1 mod 65537.
  const generic = run([2, 3]);
  assert.notDeepStrictEqual(special.honestResult, special.forgedResult);
  assert(special.honestAccepted && special.forgeryAccepted);
  assert(!generic.honestAccepted);
  assert(generic.naturalCorrectionHonestAccepted);
  assert(generic.naturalCorrectionPermutationAccepted);
  assert(special.minForgedNoiseBits > 0);
  console.log(JSON.stringify({ nodeSealVersion: seal.Version, scheme: 'BGV',
    plainModulus: q, polyModulusDegree: 8192, key, power,
    specialInput: special, genericInput: generic }, null, 2));
})().catch(err => { console.error(err); process.exitCode = 1; });
