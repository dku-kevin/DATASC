// Complete single-layer MNIST classifier in BGV with final DataSeal checks.
// The malicious evaluator only uses ciphertexts and public rotation keys.
const assert=require('assert');
const fs=require('fs');
const path=require('path');
const SEAL=require('node-seal');
const sample=JSON.parse(fs.readFileSync(path.join(__dirname,
  'dataseal_linear_mnist_transcript_20261115.json'),'utf8'));

(async()=>{
  const degree=Number(process.argv[2]||8192);
  const q=sample.field,n=sample.rows,d=sample.inner,m=sample.columns;
  const mod=x=>((x%q)+q)%q;
  const dot=(a,b)=>mod(a.reduce((s,x,i)=>s+x*b[i],0));
  const centered=x=>x>Math.floor(q/2)?x-q:x;
  const pred=xs=>xs.reduce((best,x,i)=>centered(x)>centered(xs[best])?i:best,0);
  const A=sample.A,B=sample.B,k=sample.k,alpha=sample.alpha;
  assert(A.length===n&&A[0].length===d&&B.length===d&&B[0].length===m);
  const seal=await SEAL();
  const parms=seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(degree);
  parms.setCoeffModulus(seal.CoeffModulus.BFVDefault(degree));
  parms.setPlainModulus(seal.Modulus(q));
  const context=seal.Context(parms,true,seal.SecurityLevel.tc128);
  assert(context.parametersSet());
  const kg=seal.KeyGenerator(context),pk=kg.createPublicKey(),sk=kg.secretKey();
  const galois=kg.createGaloisKeys();
  const encoder=seal.BatchEncoder(context),enc=seal.Encryptor(context,pk);
  const dec=seal.Decryptor(context,sk),ev=seal.Evaluator(context);
  const encode=xs=>encoder.encode(Int32Array.from(xs));
  const encrypt=xs=>{const pt=encode(xs),ct=enc.encrypt(pt);pt.delete();return ct;};
  const decrypt=ct=>{const pt=dec.decrypt(ct),xs=Array.from(encoder.decode(pt).slice(0,n+2),mod);pt.delete();return xs;};
  const columns=Array.from({length:d},(_,j)=>A.map(row=>row[j]));
  const tags=columns.map(col=>dot(k,col));
  const [a,b]=sample.pixelPair;
  assert.deepStrictEqual([tags[a],tags[b]],sample.firstInputTags);
  const input=columns.map((col,j)=>encrypt([...col,tags[j],mod(alpha*tags[j])]));
  const maskTag=encode(Array.from({length:n+2},(_,i)=>Number(i===n)));
  const maskData=encode(Array.from({length:n+2},(_,i)=>Number(i<n)));
  const plains=new Map([...new Set(B.flat())].filter(x=>x!==0).map(x=>[x,encode(Array(n+2).fill(x))]));
  function evaluate(){
    return Array.from({length:m},(_,j)=>{
      let acc=null;
      for(let i=0;i<d;i++){
        const w=B[i][j];if(w===0)continue;
        const term=ev.multiplyPlain(input[i],plains.get(w));
        if(acc===null)acc=term;
        else{const next=ev.add(acc,term);acc.delete();term.delete();acc=next;}
      }
      assert(acc!==null);return acc;
    });
  }
  function maliciousFinalOutput(encryptedInput,honestOutput,publicGaloisKeys){
    function broadcastTag(ct){
      const isolated=ev.multiplyPlain(ct,maskTag);
      let acc=ev.rotateRows(isolated,n,publicGaloisKeys);
      isolated.delete();
      for(let step=1;step<n;step*=2){
        const shifted=ev.rotateRows(acc,-step,publicGaloisKeys);
        const next=ev.add(acc,shifted);
        acc.delete();shifted.delete();acc=next;
      }
      return acc;
    }
    const za=broadcastTag(encryptedInput[a]),zb=broadcastTag(encryptedInput[b]);
    const va=ev.multiplyPlain(encryptedInput[a],maskData);
    const vb=ev.multiplyPlain(encryptedInput[b],maskData);
    const left=ev.multiply(zb,va),right=ev.multiply(za,vb);
    const delta=ev.sub(left,right);
    const changed=honestOutput.slice();
    changed[0]=ev.add(changed[0],delta);
    za.delete();zb.delete();va.delete();vb.delete();left.delete();right.delete();delta.delete();
    return changed;
  }
  const startHonest=process.hrtime.bigint();
  const honest=evaluate();
  const honestMs=Number(process.hrtime.bigint()-startHonest)/1e6;
  const startAttack=process.hrtime.bigint();
  const forged=maliciousFinalOutput(input,honest,galois);
  const attackMs=Number(process.hrtime.bigint()-startAttack)/1e6;
  const hp=honest.map(decrypt),fp=forged.map(decrypt);
  let honestCorrect=true,forgeryExact=true,allChecksAccepted=true,changedLogitRows=0;
  const dvec=columns[a].map((x,i)=>mod(tags[b]*x-tags[a]*columns[b][i]));
  for(let j=0;j<m;j++){
    const truth=A.map(row=>mod(row.reduce((s,x,i)=>s+x*B[i][j],0)));
    const expectedTag=dot(k,truth),expectedGolden=mod(alpha*expectedTag);
    honestCorrect&&=hp[j].slice(0,n).every((x,i)=>x===truth[i]);
    honestCorrect&&=hp[j][n]===expectedTag&&hp[j][n+1]===expectedGolden;
    allChecksAccepted&&=dot(k,fp[j].slice(0,n))===expectedTag;
    allChecksAccepted&&=fp[j][n]===expectedTag&&fp[j][n+1]===expectedGolden;
    for(let i=0;i<n;i++){
      const expected=j===0?mod(truth[i]+dvec[i]):truth[i];
      forgeryExact&&=fp[j][i]===expected;
      if(j===0)changedLogitRows+=Number(fp[j][i]!==truth[i]);
    }
  }
  const honestLogits=Array.from({length:n},(_,i)=>hp.map(col=>col[i]));
  const forgedLogits=Array.from({length:n},(_,i)=>fp.map(col=>col[i]));
  const honestPred=honestLogits.map(pred),forgedPred=forgedLogits.map(pred);
  const honestPredMatch=honestPred.every((x,i)=>x===sample.honestPredictions[i]);
  const forgedPredMatch=forgedPred.every((x,i)=>x===sample.forgedPredictions[i]);
  const eligible=honestPred.reduce((s,x,i)=>s+Number(x===sample.labels[i]),0);
  const changedEligible=honestPred.reduce((s,x,i)=>s+Number(x===sample.labels[i]&&x!==forgedPred[i]),0);
  const changed=honestPred.reduce((s,x,i)=>s+Number(x!==forgedPred[i]),0);
  const witness=honestPred.findIndex((x,i)=>x===sample.labels[i]&&x!==forgedPred[i]);
  const honestNoise=Math.min(...honest.map(ct=>dec.invariantNoiseBudget(ct)));
  const forgedNoise=Math.min(...forged.map(ct=>dec.invariantNoiseBudget(ct)));
  assert(honestCorrect&&forgeryExact&&allChecksAccepted&&honestPredMatch&&forgedPredMatch&&changedEligible>0&&forgedNoise>0);
  const result={
    scope:'Complete BGV one-layer MNIST inference with final-output DataSeal verification',
    authorCode:false,authorModel:false,fullModelEncrypted:true,
    field:q,polynomialDegree:degree,securityLevel:'tc128',
    packing:'one augmented ciphertext per image feature; 64 image rows',
    dimensions:{rows:n,inputFeatures:d,classes:m},
    publicPreprocessing:'2x2 average pooling before encryption',
    attackedPublicPixelPair:[a,b],attackUsedSecretKey:false,
    honestCorrect,forgeryDecryptsAsIntended:forgeryExact,allChecksAccepted,
    changedLogitRows,eligibleCorrect:eligible,changedAmongEligible:changedEligible,changedAmongAll:changed,
    witness:{sampleIndex:witness,trueLabel:sample.labels[witness],
      honestPrediction:honestPred[witness],forgedPrediction:forgedPred[witness]},
    minimumHonestNoiseBits:honestNoise,minimumForgedNoiseBits:forgedNoise,
    honestEvaluationMs:honestMs,forgeryMs:attackMs,
    attackerRotations:2*(1+Math.ceil(Math.log2(n))),attackerCiphertextMultiplications:2,
    galoisKeysRequired:true,relinearizationKeysGenerated:false,
  };
  fs.writeFileSync(path.join(__dirname,`dataseal_linear_mnist_bgv_decrypted_n${degree}_20261115.json`),
    JSON.stringify({honestPredictions:honestPred,forgedPredictions:forgedPred,
      honestLogits,forgedLogits}));
  console.log(JSON.stringify(result,null,2));
  for(const ct of input)ct.delete();for(const ct of honest)ct.delete();forged[0].delete();
  for(const pt of plains.values())pt.delete();maskTag.delete();maskData.delete();
  ev.delete();dec.delete();enc.delete();encoder.delete();galois.delete();sk.delete();pk.delete();kg.delete();
})().catch(e=>{console.error(e);process.exitCode=1;});
