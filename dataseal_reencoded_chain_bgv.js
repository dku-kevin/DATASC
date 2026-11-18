// Sequential, independently reconstructed DataSeal-style BGV experiment.
// The client decrypts and verifies after every operation, then re-encrypts.
// The square gate receives an exact client-side check (stronger than DataSeal's
// printed polynomial predicate); this isolates the matrix verifier's failure.
const assert = require('assert');
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const SEAL = require('node-seal');
const t = JSON.parse(fs.readFileSync(path.join(__dirname,
  'dataseal_full_fhe_mnist_transcript_20261115.json'), 'utf8'));

(async () => {
  const degree = Number(process.argv[2] || 8192);
  const q = t.field, Q = BigInt(q), n = t.rows;
  const mod = x => Number((BigInt(x) % Q + Q) % Q);
  const dot = (a, b) => mod(a.reduce((v, x, i) => v + BigInt(x) * BigInt(b[i]), 0n));
  const center = x => x > Math.floor(q / 2) ? x - q : x;
  const prediction = xs => xs.reduce((best, x, i) => center(x) > center(xs[best]) ? i : best, 0);
  const transpose = rows => rows[0].map((_, j) => rows.map(row => row[j]));
  // The last matrix gate uses a fresh client key, hidden until re-encoding.
  const k1 = t.k;
  const k3 = Array.from({length:n}, () => Number(crypto.randomBytes(8).readBigUInt64LE(0) % Q));
  const alpha1 = t.alpha, alpha3 = 19;
  const [pixelA, pixelB] = t.pixelPair;
  assert(t.A.length === n && t.B1.length === t.inner && t.B2.length === t.hidden);

  const seal = await SEAL();
  const parms = seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(degree);
  parms.setCoeffModulus(seal.CoeffModulus.BFVDefault(degree));
  parms.setPlainModulus(seal.Modulus(q));
  const context = seal.Context(parms, true, seal.SecurityLevel.tc128);
  assert(context.parametersSet(), 'SEAL rejected parameters');
  const kg = seal.KeyGenerator(context), pk = kg.createPublicKey(), sk = kg.secretKey();
  const relin = kg.createRelinKeys(), galois = kg.createGaloisKeys();
  const encoder = seal.BatchEncoder(context), enc = seal.Encryptor(context, pk);
  const dec = seal.Decryptor(context, sk), ev = seal.Evaluator(context);
  const encode = xs => encoder.encode(Int32Array.from(xs));
  const encrypt = xs => { const pt = encode(xs); const ct = enc.encrypt(pt); pt.delete(); return ct; };
  const decrypt = ct => { const pt = dec.decrypt(ct); const xs = Array.from(encoder.decode(pt).slice(0, n+2), mod); pt.delete(); return xs; };
  const weights = [...new Set([...t.B1.flat(), ...t.B2.flat(), ...t.bias2])].filter(x => x !== 0);
  const plains = new Map(weights.map(w => [w, encode(Array(n+2).fill(w))]));
  const masks = {
    tag:encode(Array.from({length:n+2}, (_, i) => Number(i === n))),
    data:encode(Array.from({length:n+2}, (_, i) => Number(i < n)))
  };
  const live = [];
  const keep = ct => { live.push(ct); return ct; };
  function encryptedLinear(inputs, matrix) {
    return Array.from({length:matrix[0].length}, (_, j) => {
      let acc = null;
      for (let i=0; i<inputs.length; i++) {
        const w = matrix[i][j];
        if (w === 0) continue;
        const term = ev.multiplyPlain(inputs[i], plains.get(w));
        if (acc === null) acc = term;
        else { const sum = ev.add(acc, term); acc.delete(); term.delete(); acc = sum; }
      }
      assert(acc !== null);
      return keep(acc);
    });
  }
  function augmentedInput(dataColumns, key, alpha) {
    return dataColumns.map(col => {
      const tag = dot(key, col);
      return keep(encrypt([...col, tag, mod(BigInt(alpha)*BigInt(tag))]));
    });
  }
  function verifyLinear(actualColumns, inputColumns, matrix, key, alpha) {
    const inputTags = inputColumns.map(col => dot(key, col));
    const details = actualColumns.map((col, j) => {
      const expected = mod(inputTags.reduce((v, x, i) => v + BigInt(x)*BigInt(matrix[i][j]), 0n));
      const golden = mod(BigInt(alpha)*BigInt(expected));
      return {
        checksum:dot(key, col.slice(0,n)) === expected,
        tag:col[n] === expected,
        golden:col[n+1] === golden
      };
    });
    return {accepted:details.every(x => x.checksum && x.tag && x.golden),
      checksumPass:details.filter(x => x.checksum).length,
      tagPass:details.filter(x => x.tag).length,
      goldenPass:details.filter(x => x.golden).length,
      total:details.length};
  }
  // The adversary gets only input ciphertexts, the honest encrypted response,
  // and the evaluator/public rotation key. No secret key or plaintext is read.
  function forgeFirstHidden(input, honestHidden) {
    function broadcastTag(ct) {
      const isolated = ev.multiplyPlain(ct, masks.tag);
      let acc = ev.rotateRows(isolated, n, galois);
      isolated.delete();
      for (let step=1; step<n; step*=2) {
        const shifted = ev.rotateRows(acc, -step, galois);
        const next = ev.add(acc, shifted);
        acc.delete(); shifted.delete(); acc = next;
      }
      return acc;
    }
    const za = broadcastTag(input[pixelA]), zb = broadcastTag(input[pixelB]);
    const va = ev.multiplyPlain(input[pixelA], masks.data);
    const vb = ev.multiplyPlain(input[pixelB], masks.data);
    const left = ev.multiply(zb, va), right = ev.multiply(za, vb);
    const delta = ev.sub(left, right);
    const forged = keep(ev.add(honestHidden[0], delta));
    for (const ct of [za,zb,va,vb,left,right,delta]) ct.delete();
    return forged;
  }
  const start = process.hrtime.bigint();
  const inputColumns = transpose(t.A);
  const firstInput = augmentedInput(inputColumns, k1, alpha1);
  const honestFirstCt = encryptedLinear(firstInput, t.B1);
  const forgedFirst0 = forgeFirstHidden(firstInput, honestFirstCt);
  const honestFirst = honestFirstCt.map(decrypt);
  const forgedFirst = [decrypt(forgedFirst0), ...honestFirst.slice(1)];
  const honestFirstCheck = verifyLinear(honestFirst, inputColumns, t.B1, k1, alpha1);
  const forgedFirstCheck = verifyLinear(forgedFirst, inputColumns, t.B1, k1, alpha1);
  const honestFirstData = honestFirst.map(col => col.slice(0,n));
  const forgedFirstData = forgedFirst.map(col => col.slice(0,n));
  const firstNoise = {honest:Math.min(...honestFirstCt.map(ct => dec.invariantNoiseBudget(ct))),
    forged:dec.invariantNoiseBudget(forgedFirst0)};
  const firstSeconds = Number(process.hrtime.bigint()-start)/1e9;
  console.error(`first matrix gate: ${firstSeconds.toFixed(2)} s; honest=${honestFirstCheck.accepted}, forged=${forgedFirstCheck.accepted}`);
  assert(honestFirstCheck.accepted && forgedFirstCheck.accepted, 'first matrix gate failed');

  function encryptedVerifiedSquare(acceptedColumns) {
    const input = acceptedColumns.map(col => keep(encrypt(col)));
    const squaredCt = input.map(ct => {
      const raw = ev.square(ct), result = keep(ev.relinearize(raw, relin));
      raw.delete(); return result;
    });
    const squared = squaredCt.map(ct => decrypt(ct).slice(0,n));
    const expected = acceptedColumns.map(col => col.map(x => mod(BigInt(x)*BigInt(x))));
    const exactAccepted = squared.every((col,j) => col.every((x,i) => x === expected[j][i]));
    const minNoise = Math.min(...squaredCt.map(ct => dec.invariantNoiseBudget(ct)));
    return {squared, exactAccepted, minNoise};
  }
  const squareStart = process.hrtime.bigint();
  const honestSquare = encryptedVerifiedSquare(honestFirstData);
  const forgedSquare = encryptedVerifiedSquare(forgedFirstData);
  const squareSeconds = Number(process.hrtime.bigint()-squareStart)/1e9;
  console.error(`encrypted square gates: ${squareSeconds.toFixed(2)} s; honest=${honestSquare.exactAccepted}, forged=${forgedSquare.exactAccepted}`);
  assert(honestSquare.exactAccepted && forgedSquare.exactAccepted, 'square gate failed');

  function encryptedVerifiedFinal(squaredColumns) {
    const ones = Array(n).fill(1);
    const inputColumns = [...squaredColumns, ones];
    const matrix = [...t.B2, t.bias2];
    const input = augmentedInput(inputColumns, k3, alpha3);
    const outputCt = encryptedLinear(input, matrix);
    const output = outputCt.map(decrypt);
    const check = verifyLinear(output, inputColumns, matrix, k3, alpha3);
    const noise = Math.min(...outputCt.map(ct => dec.invariantNoiseBudget(ct)));
    const logits = transpose(output.map(col => col.slice(0,n)));
    return {check, noise, logits, predictions:logits.map(prediction)};
  }
  const finalStart = process.hrtime.bigint();
  const honestFinal = encryptedVerifiedFinal(honestSquare.squared);
  const forgedFinal = encryptedVerifiedFinal(forgedSquare.squared);
  const finalSeconds = Number(process.hrtime.bigint()-finalStart)/1e9;
  console.error(`final matrix gates: ${finalSeconds.toFixed(2)} s; honest=${honestFinal.check.accepted}, forged=${forgedFinal.check.accepted}`);
  assert(honestFinal.check.accepted && forgedFinal.check.accepted, 'final matrix gate failed');
  // Independent plaintext modular oracle, including the attack polynomial.
  const b1Columns = transpose(t.B1), b2Columns = transpose(t.B2);
  const plainFirst = t.A.map(row => b1Columns.map(col => dot(row,col)));
  const za = dot(k1,inputColumns[pixelA]), zb = dot(k1,inputColumns[pixelB]);
  const plainForgedFirst = plainFirst.map((row,i) => {
    const changed = row.slice();
    changed[0] = mod(BigInt(changed[0]) + BigInt(zb)*BigInt(t.A[i][pixelA]) -
      BigInt(za)*BigInt(t.A[i][pixelB]));
    return changed;
  });
  const plainScores = state => state.map(row => {
    const square = row.map(x => mod(BigInt(x)*BigInt(x)));
    return b2Columns.map((col,j) => mod(BigInt(dot(square,col))+BigInt(t.bias2[j])));
  });
  assert.deepStrictEqual(honestFinal.logits, plainScores(plainFirst), 'honest modular logits mismatch');
  assert.deepStrictEqual(forgedFinal.logits, plainScores(plainForgedFirst), 'forged modular logits mismatch');
  assert.deepStrictEqual(honestFinal.predictions, t.honestPredictions, 'honest plain oracle mismatch');
  assert.deepStrictEqual(forgedFinal.predictions, t.forgedPredictions, 'forged plain oracle mismatch');
  const eligible = honestFinal.predictions.reduce((v,x,i) => v+Number(x === t.labels[i]), 0);
  const changed = honestFinal.predictions.reduce((v,x,i) => v+Number(x !== forgedFinal.predictions[i]), 0);
  const changedEligible = honestFinal.predictions.reduce((v,x,i) =>
    v+Number(x === t.labels[i] && x !== forgedFinal.predictions[i]), 0);
  const changedFirst = forgedFirstData[0].filter((x,i) => x !== honestFirstData[0][i]).length;
  const witnessIndex = honestFinal.predictions.findIndex((x,i) => x === t.labels[i] && x !== forgedFinal.predictions[i]);
  assert(changedFirst > 0 && changedEligible > 0, 'attack did not change a correct prediction');
  assert(firstNoise.forged > 0 && honestSquare.minNoise > 0 && forgedSquare.minNoise > 0 &&
    honestFinal.noise > 0 && forgedFinal.noise > 0, 'zero noise budget');
  const result = {
    scope:'Sequential BGV 64-image MNIST quadratic proxy with client verify/decrypt/re-encode after each operation',
    authorCode:false, authorModel:false, authorPacking:false,
    isOriginalLeNet:false, allThreeOperationsEncrypted:true, clientReencodingBetweenOperations:true,
    matrixVerifier:'expected checksum, returned tag, and golden row all checked',
    activationVerifier:'client exact modular square of accepted intermediate; stronger than printed DataSeal polynomial verifier',
    attackStage:'first linear response only', attackUsedSecretKey:false,
    field:q, polynomialDegree:degree, securityLevel:'tc128',
    dimensions:{batch:n,input:t.inner,hidden:t.hidden,outputs:t.output},
    firstLinear:{honest:honestFirstCheck,forged:forgedFirstCheck,changedDataRows:changedFirst,noiseBits:firstNoise},
    square:{honestExactAccepted:honestSquare.exactAccepted,forgedExactAccepted:forgedSquare.exactAccepted,
      noiseBits:{honest:honestSquare.minNoise,forged:forgedSquare.minNoise}},
    finalLinear:{honest:honestFinal.check,forged:forgedFinal.check,
      noiseBits:{honest:honestFinal.noise,forged:forgedFinal.noise}},
    honestLogitsMatchPlainOracle:true,forgedLogitsMatchPlainOracle:true,
    honestPredictionsMatchPlainOracle:true,forgedPredictionsMatchPlainOracle:true,
    honestCorrect:eligible,predictionsChanged:changed,correctToChanged:changedEligible,
    witness:witnessIndex<0?null:{sampleIndex:witnessIndex,label:t.labels[witnessIndex],
      honest:honestFinal.predictions[witnessIndex],forged:forgedFinal.predictions[witnessIndex]},
    seconds:{first:firstSeconds,square:squareSeconds,final:finalSeconds,total:Number(process.hrtime.bigint()-start)/1e9}
  };
  const outputPath = path.join(__dirname, `dataseal_reencoded_chain_bgv_n${degree}_20261115.json`);
  fs.writeFileSync(outputPath, JSON.stringify(result,null,2)+'\n');
  console.log(JSON.stringify(result,null,2));
  for (const ct of live) ct.delete();
  for (const pt of plains.values()) pt.delete();
  masks.tag.delete(); masks.data.delete();
  ev.delete(); dec.delete(); enc.delete(); encoder.delete(); galois.delete(); relin.delete();
  sk.delete(); pk.delete(); kg.delete();
})().catch(e => { console.error(e); process.exitCode=1; });
