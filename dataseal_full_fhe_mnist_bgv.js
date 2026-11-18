// End-to-end BGV inference for an independently trained two-layer quadratic
// MNIST classifier. No intermediate neural-network result is decrypted.
// The attack function receives ciphertexts and public Galois keys, not k/sk.
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const SEAL = require('node-seal');
const transcript = JSON.parse(fs.readFileSync(path.join(__dirname,
  'dataseal_full_fhe_mnist_transcript_20261115.json'), 'utf8'));

(async () => {
  const degree = Number(process.argv[2] || 8192);
  const probe = process.argv[3] === 'probe';
  const q = transcript.field, Q = BigInt(q), n = transcript.rows;
  const d = transcript.inner, h = transcript.hidden, out = transcript.output;
  const A = transcript.A, B1 = transcript.B1, B2 = transcript.B2;
  const k = transcript.k, alpha = transcript.alpha;
  const mod = x => Number((BigInt(x) % Q + Q) % Q);
  const dot = (a,b) => mod(a.reduce((s,x,i) => s + BigInt(x)*BigInt(b[i]), 0n));
  const centered = x => x > Math.floor(q/2) ? x-q : x;
  const pred = xs => xs.reduce((best,x,i) => centered(x)>centered(xs[best])?i:best,0);
  assert(A.length===n && A[0].length===d && B1.length===d && B1[0].length===h);
  assert(B2.length===h && B2[0].length===out);

  const seal = await SEAL();
  const parms = seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(degree);
  parms.setCoeffModulus(seal.CoeffModulus.BFVDefault(degree));
  parms.setPlainModulus(seal.Modulus(q));
  const context = seal.Context(parms,true,seal.SecurityLevel.tc128);
  assert(context.parametersSet(), 'SEAL rejected parameters');
  const kg=seal.KeyGenerator(context), pk=kg.createPublicKey(), sk=kg.secretKey();
  const relin=kg.createRelinKeys(), galois=kg.createGaloisKeys();
  const encoder=seal.BatchEncoder(context), enc=seal.Encryptor(context,pk);
  const dec=seal.Decryptor(context,sk), ev=seal.Evaluator(context);
  const encode=xs=>encoder.encode(Int32Array.from(xs));
  const encrypt=xs=>{const pt=encode(xs),ct=enc.encrypt(pt);pt.delete();return ct;};
  const decrypt=ct=>{const pt=dec.decrypt(ct);const xs=Array.from(encoder.decode(pt).slice(0,n+2),mod);pt.delete();return xs;};
  const columns=Array.from({length:d},(_,j)=>A.map(row=>row[j]));
  const tags=columns.map(col=>dot(k,col));
  const [pixelA,pixelB]=transcript.pixelPair;
  assert.deepStrictEqual([tags[pixelA],tags[pixelB]],transcript.firstInputTags);

  const input=columns.map((col,j)=>encrypt([...col,tags[j],mod(BigInt(alpha)*BigInt(tags[j]))]));
  const masks={
    tag:encode(Array.from({length:n+2},(_,i)=>Number(i===n))),
    data:encode(Array.from({length:n+2},(_,i)=>Number(i<n))),
  };
  const uniqueWeights=[...new Set([...B1.flat(),...B2.flat()])].filter(x=>x!==0);
  const plains=new Map(uniqueWeights.map(x=>[x,encode(Array(n+2).fill(x))]));
  function linear(inputs,weights,outputs){
    return Array.from({length:outputs},(_,j)=>{
      let acc=null;
      for(let i=0;i<inputs.length;i++){
        const w=weights[i][j];if(w===0)continue;
        const term=ev.multiplyPlain(inputs[i],plains.get(w));
        if(acc===null)acc=term;
        else{const next=ev.add(acc,term);acc.delete();term.delete();acc=next;}
      }
      assert(acc!==null);
      return acc;
    });
  }
  function forgeHiddenColumn(encryptedInput, honestHidden, publicGaloisKeys){
    function broadcastTag(ct){
      const isolated=ev.multiplyPlain(ct,masks.tag);
      let acc=ev.rotateRows(isolated,n,publicGaloisKeys);
      isolated.delete();
      for(let step=1;step<n;step*=2){
        const shifted=ev.rotateRows(acc,-step,publicGaloisKeys);
        const next=ev.add(acc,shifted);
        acc.delete();shifted.delete();acc=next;
      }
      return acc;
    }
    const za=broadcastTag(encryptedInput[pixelA]);
    const zb=broadcastTag(encryptedInput[pixelB]);
    const va=ev.multiplyPlain(encryptedInput[pixelA],masks.data);
    const vb=ev.multiplyPlain(encryptedInput[pixelB],masks.data);
    const left=ev.multiply(zb,va),right=ev.multiply(za,vb);
    const delta=ev.sub(left,right);
    const forged=ev.add(honestHidden[0],delta);
    za.delete();zb.delete();va.delete();vb.delete();left.delete();right.delete();delta.delete();
    return forged;
  }
  const squareRelin=ct=>{const raw=ev.square(ct);const result=ev.relinearize(raw,relin);raw.delete();return result;};
  const t1=process.hrtime.bigint();
  const hidden=linear(input,B1,h);
  const firstLayerMs=Number(process.hrtime.bigint()-t1)/1e6;
  console.error(`first encrypted layer finished: ${firstLayerMs.toFixed(1)} ms`);
  const tAttack=process.hrtime.bigint();
  const forgedHidden0=forgeHiddenColumn(input,hidden,galois);
  const attackMs=Number(process.hrtime.bigint()-tAttack)/1e6;
  const honestHidden=hidden.map(decrypt), forgedHidden=decrypt(forgedHidden0);
  let hiddenCorrect=true,checksAccepted=true,changedHidden=0;
  for(let j=0;j<h;j++){
    const truth=A.map(row=>mod(row.reduce((s,x,i)=>s+BigInt(x)*BigInt(B1[i][j]),0n)));
    const wantTag=dot(k,truth), wantGolden=mod(BigInt(alpha)*BigInt(wantTag));
    hiddenCorrect &&= honestHidden[j].slice(0,n).every((x,i)=>x===truth[i]);
    hiddenCorrect &&= honestHidden[j][n]===wantTag && honestHidden[j][n+1]===wantGolden;
    const actual=j===0?forgedHidden:honestHidden[j];
    checksAccepted &&= dot(k,actual.slice(0,n))===wantTag;
    checksAccepted &&= actual[n]===wantTag && actual[n+1]===wantGolden;
    if(j===0)changedHidden=actual.slice(0,n).filter((x,i)=>x!==truth[i]).length;
  }
  const honestHiddenNoise=Math.min(...hidden.map(ct=>dec.invariantNoiseBudget(ct)));
  const forgedHiddenNoise=dec.invariantNoiseBudget(forgedHidden0);
  console.error(`first layer checks: honest=${hiddenCorrect}, forged=${checksAccepted}, changed=${changedHidden}`);

  const t2=process.hrtime.bigint();
  const squares=hidden.map(squareRelin);
  const linearFinal=linear(squares,B2,out);
  const honestFinal=linearFinal.map((ct,j)=>{
    const pt=encode(Array.from({length:n+2},(_,i)=>i<n?transcript.bias2[j]:0));
    const result=ev.addPlain(ct,pt);pt.delete();return result;
  });
  const secondLayerMs=Number(process.hrtime.bigint()-t2)/1e6;
  console.error(`second encrypted layer finished: ${secondLayerMs.toFixed(1)} ms`);
  const t2Attack=process.hrtime.bigint();
  // Reduce the attack's size-3 ciphertext before the honest square gate.
  // The honest network already needs the corresponding relinearization key.
  const forgedReduced=ev.relinearize(forgedHidden0,relin);
  const forgedSquare=squareRelin(forgedReduced);
  const squareDelta=ev.sub(forgedSquare,squares[0]);
  const forgedFinal=honestFinal.map((ct,j)=>{
    const w=B2[0][j];
    if(w===0)return ct.clone();
    const term=ev.multiplyPlain(squareDelta,plains.get(w));
    const result=ev.add(ct,term);term.delete();return result;
  });
  const finalAttackMs=Number(process.hrtime.bigint()-t2Attack)/1e6;
  const honestLogitCols=honestFinal.map(decrypt), forgedLogitCols=forgedFinal.map(decrypt);
  const honestLogits=Array.from({length:n},(_,i)=>honestLogitCols.map(col=>col[i]));
  const forgedLogits=Array.from({length:n},(_,i)=>forgedLogitCols.map(col=>col[i]));
  const finalSameKeyChecksumPreserved=Array.from({length:out},(_,j)=>
    dot(k,honestLogits.map(row=>row[j]))===dot(k,forgedLogits.map(row=>row[j]))).every(Boolean);
  const honestPred=honestLogits.map(pred),forgedPred=forgedLogits.map(pred);
  const predictedHonestMatch=honestPred.every((v,i)=>v===transcript.honestPredictions[i]);
  const predictedForgedMatch=forgedPred.every((v,i)=>v===transcript.forgedPredictions[i]);
  const eligible=honestPred.reduce((s,v,i)=>s+Number(v===transcript.labels[i]),0);
  const changed=honestPred.reduce((s,v,i)=>s+Number(v!==forgedPred[i]),0);
  const changedEligible=honestPred.reduce((s,v,i)=>s+Number(v===transcript.labels[i]&&v!==forgedPred[i]),0);
  const honestFinalNoise=Math.min(...honestFinal.map(ct=>dec.invariantNoiseBudget(ct)));
  const forgedFinalNoise=Math.min(...forgedFinal.map(ct=>dec.invariantNoiseBudget(ct)));
  const sample=honestPred.findIndex((v,i)=>v===transcript.labels[i]&&v!==forgedPred[i]);
  const success=hiddenCorrect&&checksAccepted&&changedHidden>0&&predictedHonestMatch&&predictedForgedMatch&&honestFinalNoise>0&&forgedFinalNoise>0;
  if(!probe)assert(success,'full encrypted result failed checks');
  const result={
    scope:'End-to-end two-layer quadratic MNIST proxy entirely evaluated in BGV; only final output and returned verifier rows decrypted',
    authorCode:false,authorModel:false,fullNetworkEncrypted:true,
    onlyFirstLayerDataSealVerified:true,perLayerDataSealFullChainVerified:false,
    finalSameKeyChecksumPreserved,
    field:q,polynomialDegree:degree,securityLevel:'tc128',
    packing:'one augmented ciphertext per input feature; 64 images per batch',
    dimensions:{rows:n,inputFeatures:d,hidden:h,outputs:out},
    attackedPublicPixelPair:[pixelA,pixelB],attackUsedSecretKey:false,
    hiddenCorrect,checksAccepted,changedHiddenEntries:changedHidden,
    honestPredictionsMatchPlainModularModel:predictedHonestMatch,
    forgedPredictionsMatchPlainModularModel:predictedForgedMatch,
    eligibleCorrect:eligible,changedAmongEligible:changedEligible,changedAmongAll:changed,
    witness:sample<0?null:{sampleIndex:sample,trueLabel:transcript.labels[sample],
      honestPrediction:honestPred[sample],forgedPrediction:forgedPred[sample]},
    minimumHonestHiddenNoiseBits:honestHiddenNoise,
    minimumForgedHiddenNoiseBits:forgedHiddenNoise,
    minimumHonestFinalNoiseBits:honestFinalNoise,
    minimumForgedFinalNoiseBits:forgedFinalNoise,
    firstLayerMs,secondLayerMs,hiddenForgeryMs:attackMs,additionalFinalForgeryMs:finalAttackMs,
    attackRotations:2*(1+Math.ceil(Math.log2(n))),attackFirstLayerCiphertextMultiplications:2,
    honestNetworkCiphertextSquares:h,relinearizationKeysAvailable:true,galoisKeysAvailable:true,
  };
  if(success)fs.writeFileSync(path.join(__dirname,
    `dataseal_full_fhe_mnist_decrypted_n${degree}_20261115.json`),JSON.stringify({
      scope:'Client decryption after full BGV network evaluation',
      honestPredictions:honestPred,forgedPredictions:forgedPred,
      honestFinalLogits:honestLogits,forgedFinalLogits:forgedLogits,
    }));
  console.log(JSON.stringify(result,null,2));
  for(const ct of input)ct.delete();for(const ct of hidden)ct.delete();for(const ct of squares)ct.delete();
  for(const ct of linearFinal)ct.delete();for(const ct of honestFinal)ct.delete();
  for(const ct of forgedFinal)ct.delete();
  forgedHidden0.delete();forgedReduced.delete();forgedSquare.delete();squareDelta.delete();
  for(const pt of plains.values())pt.delete();masks.tag.delete();masks.data.delete();
  ev.delete();dec.delete();enc.delete();encoder.delete();galois.delete();relin.delete();
  sk.delete();pk.delete();kg.delete();
})().catch(e=>{console.error(e);process.exitCode=1;});
