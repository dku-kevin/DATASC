// First-layer BGV witness for dataseal_lenet_mnist_impact.py's exported sample.
// This is independent DataSeal-equation code, not the author's implementation.
// The malicious function receives only ciphertexts and public evaluation keys.
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const SEAL = require('node-seal');
const sample = JSON.parse(fs.readFileSync(path.join(__dirname,
  'dataseal_lenet_mnist_bgv_transcript_20261115.json'), 'utf8'));

(async () => {
  const q = sample.field, n = sample.rows, d = sample.inner, m = sample.columns;
  const degree = Number(process.argv[2] || 8192);
  const probe = process.argv[3] === 'probe';
  const mod = x => ((x % q) + q) % q;
  const dot = (a,b) => mod(a.reduce((s,x,i) => s + x * b[i], 0));
  const seal = await SEAL();
  const parms = seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(degree);
  parms.setCoeffModulus(seal.CoeffModulus.BFVDefault(degree));
  parms.setPlainModulus(seal.Modulus(q));
  const context = seal.Context(parms,true,seal.SecurityLevel.tc128);
  assert(context.parametersSet());
  const kg = seal.KeyGenerator(context), pk = kg.createPublicKey(), sk = kg.secretKey();
  const encoder = seal.BatchEncoder(context), enc = seal.Encryptor(context,pk);
  const dec = seal.Decryptor(context,sk), ev = seal.Evaluator(context);
  let galois=null,galoisError=null;
  try {galois=kg.createGaloisKeys();}
  catch(e){if(!probe)throw e;galoisError=String(e.message||e);}
  const encode = xs => encoder.encode(Int32Array.from(xs));
  const encrypt = xs => {const pt=encode(xs);const ct=enc.encrypt(pt);pt.delete();return ct;};
  const decrypt = ct => {const pt=dec.decrypt(ct);const v=Array.from(encoder.decode(pt).slice(0,n+2),mod);pt.delete();return v;};
  const A=sample.A, B=sample.B, k=sample.k, alpha=sample.alpha;
  assert(A.length===n && A[0].length===d && B.length===d && B[0].length===m);
  const columns=Array.from({length:d},(_,j)=>A.map(row=>row[j]));
  const tags=columns.map(col=>dot(k,col));
  assert.deepStrictEqual(tags.slice(0,2),sample.first_two_tags);
  const input=columns.map((col,j)=>encrypt([...col,tags[j],mod(alpha*tags[j])]));
  const masks={
    tag:encode(Array.from({length:n+2},(_,i)=>Number(i===n))),
    data:encode(Array.from({length:n+2},(_,i)=>Number(i<n))),
  };
  const weights=[...new Set(B.flat())].filter(x=>x!==0);
  const plain=new Map(weights.map(x=>[x,encode(Array(n+2).fill(x))]));
  function evaluate() {
    return Array.from({length:m},(_,j)=>{
      let acc=null;
      for(let i=0;i<d;i++){
        const weight=B[i][j];
        if(weight===0)continue;
        const term=ev.multiplyPlain(input[i],plain.get(weight));
        if(acc===null)acc=term;
        else {const next=ev.add(acc,term);acc.delete();term.delete();acc=next;}
      }
      assert(acc!==null);
      return acc;
    });
  }
  function forgeOneColumn(encryptedInput, honestOutput) {
    function broadcastTag(ct) {
      const isolated=ev.multiplyPlain(ct,masks.tag);
      let acc=ev.rotateRows(isolated,n,galois);
      isolated.delete();
      for(let step=1;step<n;step*=2){
        const shifted=ev.rotateRows(acc,-step,galois);
        const next=ev.add(acc,shifted);
        acc.delete();shifted.delete();acc=next;
      }
      return acc;
    }
    const z1=broadcastTag(encryptedInput[1]);
    const z0=broadcastTag(encryptedInput[0]);
    const v0=ev.multiplyPlain(encryptedInput[0],masks.data);
    const v1=ev.multiplyPlain(encryptedInput[1],masks.data);
    const left=ev.multiply(z1,v0),right=ev.multiply(z0,v1);
    const error=ev.sub(left,right);
    const forged=honestOutput.slice();
    forged[0]=ev.add(forged[0],error);
    z1.delete();z0.delete();v0.delete();v1.delete();left.delete();right.delete();error.delete();
    return forged;
  }
  const tHonestStart=process.hrtime.bigint();
  const honest=evaluate();
  const honestEvaluationMs=Number(process.hrtime.bigint()-tHonestStart)/1e6;
  if(!galois){
    const hp=honest.map(decrypt);
    let honestCorrect=true;
    for(let j=0;j<m;j++){
      const truth=A.map(row=>mod(row.reduce((s,x,i)=>s+x*B[i][j],0)));
      const expectedTag=dot(k,truth);
      honestCorrect &&= hp[j].slice(0,n).every((x,i)=>x===truth[i]);
      honestCorrect &&= hp[j][n]===expectedTag && hp[j][n+1]===mod(alpha*expectedTag);
    }
    const mt=encode([...Array(n+1).fill(1),0]);
    const delta=ev.multiplyPlain(input[0],mt);
    const alg4=ev.add(honest[0],delta);
    const appA=ev.add(honest[0],input[0]);
    const a4=decrypt(alg4),aa=decrypt(appA);
    const truth0=hp[0].slice(0,n),oldTag=hp[0][n],oldGolden=hp[0][n+1];
    const v4Wrong=a4.slice(0,n).some((x,i)=>x!==truth0[i]);
    const vaWrong=aa.slice(0,n).some((x,i)=>x!==truth0[i]);
    const result={
      source:'Independent first-convolution BGV layout/key probe for MNIST proxy',
      authorCode:false,fullNetworkEncrypted:false,field:q,polynomialDegree:degree,
      securityLevel:'tc128',packing:'one augmented ciphertext per input column',
      dimensions:{rows:n,inner:d,outputChannels:m},
      galoisKeysAvailable:false,galoisError,honestCorrect,
      minimumHonestNoiseBits:Math.min(...honest.map(ct=>dec.invariantNoiseBudget(ct))),
      alg4AffineWrongAccepted:v4Wrong && dot(k,a4.slice(0,n))===a4[n] && a4[n+1]===oldGolden,
      appendixAffineWrongAccepted:vaWrong && dot(k,aa.slice(0,n))===aa[n] && aa[n+1]===mod(alpha*aa[n]),
      conjunctionAcceptsAlg4Affine:a4[n+1]===mod(alpha*a4[n]),
      conjunctionAcceptsAppendixAffine:aa[n+1]===oldGolden,
      minAffineNoiseBits:Math.min(dec.invariantNoiseBudget(alg4),dec.invariantNoiseBudget(appA)),
      genericKernelNotAttempted:true,
    };
    console.log(JSON.stringify(result,null,2));
    mt.delete();delta.delete();alg4.delete();appA.delete();
    for(const ct of input)ct.delete();for(const ct of honest)ct.delete();
    for(const pt of plain.values())pt.delete();masks.tag.delete();masks.data.delete();
    ev.delete();dec.delete();enc.delete();encoder.delete();sk.delete();pk.delete();kg.delete();
    return;
  }
  const tForgeryStart=process.hrtime.bigint();
  const forged=forgeOneColumn(input,honest);
  const forgeryMs=Number(process.hrtime.bigint()-tForgeryStart)/1e6;
  const hp=honest.map(decrypt),fp=forged.map(decrypt);
  let changed=0,honestCorrect=true,forgeryDecryptsAsIntended=true,allChecksAccepted=true;
  for(let j=0;j<m;j++){
    const truth=A.map(row=>mod(row.reduce((s,x,i)=>s+x*B[i][j],0)));
    const expectedTag=dot(k,truth);
    honestCorrect &&= hp[j].slice(0,n).every((x,i)=>x===truth[i]);
    honestCorrect &&= hp[j][n]===expectedTag && hp[j][n+1]===mod(alpha*expectedTag);
    allChecksAccepted &&= fp[j][n]===expectedTag && fp[j][n+1]===mod(alpha*expectedTag);
    allChecksAccepted &&= dot(k,fp[j].slice(0,n))===expectedTag;
    for(let i=0;i<n;i++){
      const want=j===0?mod(truth[i]+tags[1]*columns[0][i]-tags[0]*columns[1][i]):truth[i];
      forgeryDecryptsAsIntended &&= fp[j][i]===want;
      changed+=Number(fp[j][i]!==truth[i]);
    }
  }
  const noise=Math.min(...forged.map(ct=>dec.invariantNoiseBudget(ct)));
  const honestNoise=Math.min(...honest.map(ct=>dec.invariantNoiseBudget(ct)));
  if(!probe){assert(honestCorrect && forgeryDecryptsAsIntended && allChecksAccepted && changed>0 && noise>0);}
  if(honestCorrect && forgeryDecryptsAsIntended && allChecksAccepted && changed>0 && noise>0){
    const decrypted={
      scope:'Actual BGV decryption of first convolution; downstream neural network remains plaintext',
      sampleIndex:sample.sample_index,field:q,polynomialDegree:degree,
      honestFirstLayer:Array.from({length:n},(_,i)=>hp.map(col=>col[i])),
      forgedFirstLayer:Array.from({length:n},(_,i)=>fp.map(col=>col[i])),
    };
    fs.writeFileSync(path.join(__dirname,`dataseal_lenet_mnist_bgv_decrypted_n${degree}_20261115.json`),
      JSON.stringify(decrypted));
  }
  const result={
    source:'Independent first-convolution BGV witness for MNIST LeNet-like proxy',
    authorCode:false, fullNetworkEncrypted:false,
    field:q,polynomialDegree:degree,securityLevel:'tc128',
    packing:'one augmented ciphertext per input column',
    sampleIndex:sample.sample_index,trueLabel:sample.true_label,
    quantizedPrediction:sample.quantized_prediction,
    forgedPrediction:sample.forged_prediction,
    dimensions:{rows:n,inner:d,outputChannels:m},
    changedFirstChannelEntries:changed,honestCorrect,forgeryDecryptsAsIntended,allChecksAccepted,
    minimumHonestNoiseBits:honestNoise,
    minimumOutputNoiseBits:noise,
    honestEvaluationMs,forgeryMs,
    galoisKeysRequired:true,relinearizationKeysGenerated:false,
    forgedAdditionalCiphertextMultiplications:2,
    forgedRotations:2*(1+Math.ceil(Math.log2(n))),
  };
  console.log(JSON.stringify(result,null,2));
  for(const ct of input)ct.delete();
  for(const ct of honest)ct.delete();
  forged[0].delete();
  for(const pt of plain.values())pt.delete();
  masks.tag.delete();masks.data.delete();galois.delete();
  ev.delete();dec.delete();enc.delete();encoder.delete();sk.delete();pk.delete();kg.delete();
})().catch(e=>{console.error(e);process.exitCode=1;});
