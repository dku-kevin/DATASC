// Client-mediated complete inference of an independently trained LeNet-like
// MNIST model. Every convolution, dense layer, square and average pool is
// evaluated in BGV and verified before the client re-encodes its accepted
// state. The two ReLU gates are evaluated exactly by the client.
// This is not the unavailable author implementation or original LeNet model.
const assert = require('assert');
const crypto = require('crypto');
const fs = require('fs');
const path = require('path');
const SEAL = require('node-seal');
const here = __dirname;
const load = name => JSON.parse(fs.readFileSync(path.join(here,name),'utf8'));
const source = load('dataseal_lenet_mnist_bgv_transcript_20261115.json');
const first = load('dataseal_lenet_mnist_bgv_decrypted_n8192_20261115.json');
const firstReport = load('dataseal_lenet_mnist_bgv_n8192_20261115.json');
const model = load('dataseal_lenet_chain_weights_20261115.json');

(async () => {
  const degree = Number(process.argv[2] || 8192);
  const q=2013265921,Q=BigInt(q),nFirst=source.rows;
  const mod=x=>Number((BigInt(x)%Q+Q)%Q);
  const dot=(a,b)=>mod(a.reduce((s,x,i)=>s+BigInt(x)*BigInt(b[i]),0n));
  const centered=x=>x>Math.floor(q/2)?x-q:x;
  const centeredFirst=x=>x>Math.floor(source.field/2)?x-source.field:x;
  const roundEven=x=>{
    const floor=Math.floor(x),frac=x-floor;
    if(frac<0.5-1e-10)return floor;
    if(frac>0.5+1e-10)return floor+1;
    return floor%2===0?floor:floor+1;
  };
  const transpose=rows=>rows[0].map((_,j)=>rows.map(row=>row[j]));
  const key=n=>Array.from({length:n},()=>Number(crypto.randomBytes(8).readBigUInt64LE(0)%Q));
  const alpha=()=>1+Number(crypto.randomBytes(8).readBigUInt64LE(0)%(Q-1n));
  const timing=()=>process.hrtime.bigint();
  const seconds=start=>Number(process.hrtime.bigint()-start)/1e9;
  assert(firstReport.allChecksAccepted && firstReport.honestCorrect &&
    firstReport.forgeryDecryptsAsIntended && firstReport.minimumOutputNoiseBits>0);
  assert(first.honestFirstLayer.length===nFirst && first.forgedFirstLayer.length===nFirst);
  assert(model.conv2.weights.length===150 && model.fc1.weights.length===256);

  // Independently check the persisted first-layer ciphertext transcript.
  const firstInputCols=transpose(source.A);
  const tags=firstInputCols.map(col=>{
    let s=0n;for(let i=0;i<nFirst;i++)s+=BigInt(source.k[i])*BigInt(col[i]);
    return Number((s%BigInt(source.field)+BigInt(source.field))%BigInt(source.field));
  });
  let firstChanged=0;
  for(let i=0;i<nFirst;i++)for(let j=0;j<source.columns;j++){
    const truth=source.A[i].reduce((s,x,d)=>s+x*source.B[d][j],0);
    const honest=((truth%source.field)+source.field)%source.field;
    const forged=j===0?((honest+tags[1]*source.A[i][0]-tags[0]*source.A[i][1])%source.field+source.field)%source.field:honest;
    assert.strictEqual(first.honestFirstLayer[i][j],honest);
    assert.strictEqual(first.forgedFirstLayer[i][j],forged);
    firstChanged+=Number(honest!==forged);
  }
  assert(firstChanged===firstReport.changedFirstChannelEntries);

  const seal=await SEAL();
  const parms=seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(degree);
  parms.setCoeffModulus(seal.CoeffModulus.BFVDefault(degree));
  parms.setPlainModulus(seal.Modulus(q));
  const context=seal.Context(parms,true,seal.SecurityLevel.tc128);
  assert(context.parametersSet(),'SEAL rejected parameters');
  const kg=seal.KeyGenerator(context),pk=kg.createPublicKey(),sk=kg.secretKey();
  const relin=kg.createRelinKeys();
  const encoder=seal.BatchEncoder(context),enc=seal.Encryptor(context,pk);
  const dec=seal.Decryptor(context,sk),ev=seal.Evaluator(context);
  const encode=xs=>encoder.encode(Int32Array.from(xs));
  const encrypt=xs=>{const pt=encode(xs),ct=enc.encrypt(pt);pt.delete();return ct;};
  const decrypt=(ct,count)=>{const pt=dec.decrypt(ct),v=Array.from(encoder.decode(pt).slice(0,count),mod);pt.delete();return v;};
  const record={};
  function multiplyRows(rows,weights){
    const cols=transpose(weights);
    return rows.map(row=>cols.map(col=>dot(row,col)));
  }
  function linearGate(branch,name,rows,weights){
    const start=timing(),n=rows.length,d=rows[0].length,m=weights[0].length;
    assert(weights.length===d && rows.every(row=>row.length===d));
    const k=key(n),a=alpha(),dataCols=transpose(rows);
    const tags=dataCols.map(col=>dot(k,col));
    const input=dataCols.map((col,j)=>encrypt([...col,tags[j],mod(BigInt(a)*BigInt(tags[j]))]));
    const plains=new Map();
    const weightPlain=w=>{
      if(!plains.has(w))plains.set(w,encode(Array(n+2).fill(w)));
      return plains.get(w);
    };
    const output=[];
    for(let j=0;j<m;j++){
      let acc=null;
      for(let i=0;i<d;i++){
        const w=weights[i][j];if(w===0)continue;
        const term=ev.multiplyPlain(input[i],weightPlain(w));
        if(acc===null)acc=term;
        else{const sum=ev.add(acc,term);acc.delete();term.delete();acc=sum;}
      }
      assert(acc!==null);output.push(acc);
    }
    const actualCols=output.map(ct=>decrypt(ct,n+2));
    const data=transpose(actualCols.map(col=>col.slice(0,n)));
    const oracle=multiplyRows(rows,weights);
    let checksum=0,tag=0,golden=0;
    for(let j=0;j<m;j++){
      const expected=mod(tags.reduce((s,x,i)=>s+BigInt(x)*BigInt(weights[i][j]),0n));
      checksum+=Number(dot(k,actualCols[j].slice(0,n))===expected);
      tag+=Number(actualCols[j][n]===expected);
      golden+=Number(actualCols[j][n+1]===mod(BigInt(a)*BigInt(expected)));
    }
    const noise=Math.min(...output.map(ct=>dec.invariantNoiseBudget(ct)));
    assert.deepStrictEqual(data,oracle,`${branch} ${name} BGV/plain mismatch`);
    assert(checksum===m && tag===m && golden===m && noise>0,`${branch} ${name} verification failed`);
    for(const ct of input)ct.delete();for(const ct of output)ct.delete();
    for(const pt of plains.values())pt.delete();
    record[branch][name]={operation:'BGV matrix product',rows:n,inner:d,outputs:m,
      checksumPass:checksum,tagPass:tag,goldenPass:golden,
      exactPlainOracle:true,minimumNoiseBits:noise,seconds:seconds(start)};
    console.error(`${branch} ${name}: ${record[branch][name].seconds.toFixed(2)} s, ${m}/${m} checks, ${noise} noise bits`);
    return data;
  }
  function squareGate(branch,name,rows){
    const start=timing(),n=rows.length,m=rows[0].length,cols=transpose(rows);
    const input=cols.map(col=>encrypt(col));
    const output=input.map(ct=>{const raw=ev.square(ct),result=ev.relinearize(raw,relin);raw.delete();return result;});
    const actual=transpose(output.map(ct=>decrypt(ct,n)));
    const oracle=rows.map(row=>row.map(x=>mod(BigInt(x)*BigInt(x))));
    const noise=Math.min(...output.map(ct=>dec.invariantNoiseBudget(ct)));
    assert.deepStrictEqual(actual,oracle,`${branch} ${name} exact square failed`);
    assert(noise>0);
    for(const ct of input)ct.delete();for(const ct of output)ct.delete();
    record[branch][name]={operation:'BGV square',rows:n,channels:m,
      exactAccepted:true,minimumNoiseBits:noise,seconds:seconds(start)};
    console.error(`${branch} ${name}: ${record[branch][name].seconds.toFixed(2)} s, exact accepted, ${noise} noise bits`);
    return actual;
  }
  function poolInput(rows,channels,side){
    assert(rows.length===side*side && rows[0].length===channels && side%2===0);
    const newSide=side/2;
    const A=Array.from({length:newSide*newSide},(_,r)=>{
      const y=Math.floor(r/newSide),x=r%newSide,v=[];
      for(let c=0;c<channels;c++)for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++)
        v.push(rows[(2*y+dy)*side+2*x+dx][c]);
      return v;
    });
    const B=Array.from({length:channels*4},(_,i)=>
      Array.from({length:channels},(_,j)=>Number(Math.floor(i/4)===j)));
    return [A,B];
  }
  function conv2Input(poolRows){
    assert(poolRows.length===144 && poolRows[0].length===6);
    return Array.from({length:64},(_,r)=>{
      const y=Math.floor(r/8),x=r%8,v=[];
      for(let c=0;c<6;c++)for(let dy=0;dy<5;dy++)for(let dx=0;dx<5;dx++)
        v.push(roundEven(poolRows[(y+dy)*12+x+dx][c]*256));
      v.push(1);return v;
    });
  }
  const withBias=layer=>[...layer.weights,layer.bias];
  function denseInput(values){return [values.map(x=>roundEven(x*256)).concat(1)];}
  function runBranch(branch,firstRows){
    record[branch]={};
    // First-convolution output has already been verified in BGV, modulo 65537.
    const square1Input=firstRows.map(row=>row.map((x,c)=>
      roundEven((centeredFirst(x)/model.firstConvolutionRawScale+model.conv1Bias[c])*model.firstSquareInputScale)));
    const sq1=squareGate(branch,'square1',square1Input);
    const [pool1A,pool1B]=poolInput(sq1,6,24);
    const pool1Sums=linearGate(branch,'pool1',pool1A,pool1B);
    const pool1=pool1Sums.map(row=>row.map(x=>x/(4*model.firstSquareInputScale**2)));
    const conv2=linearGate(branch,'conv2',conv2Input(pool1),withBias(model.conv2));
    const square2Input=conv2.map(row=>row.map(x=>roundEven(centered(x)*model.secondSquareInputScale/(256**2))));
    const sq2=squareGate(branch,'square2',square2Input);
    const [pool2A,pool2B]=poolInput(sq2,16,8);
    const pool2Sums=linearGate(branch,'pool2',pool2A,pool2B);
    const pool2=pool2Sums.map(row=>row.map(x=>x/(4*model.secondSquareInputScale**2)));
    const flattened=[];for(let c=0;c<16;c++)for(let r=0;r<16;r++)flattened.push(pool2[r][c]);
    const fc1=linearGate(branch,'fc1',denseInput(flattened),withBias(model.fc1))[0];
    const relu1=fc1.map(x=>Math.max(centered(x)/(256**2),0));
    record[branch].relu1={operation:'exact client ReLU after verified fc1',entries:relu1.length};
    const fc2=linearGate(branch,'fc2',denseInput(relu1),withBias(model.fc2))[0];
    const relu2=fc2.map(x=>Math.max(centered(x)/(256**2),0));
    record[branch].relu2={operation:'exact client ReLU after verified fc2',entries:relu2.length};
    const fc3=linearGate(branch,'fc3',denseInput(relu2),withBias(model.fc3))[0];
    const logits=fc3.map(x=>centered(x)/(256**2));
    const pred=logits.reduce((best,x,i)=>x>logits[best]?i:best,0);
    return {prediction:pred,logits};
  }
  const start=timing();
  const honest=runBranch('honest',first.honestFirstLayer);
  const forged=runBranch('forged',first.forgedFirstLayer);
  assert.strictEqual(honest.prediction,source.quantized_prediction,'honest LeNet prediction mismatch');
  assert.strictEqual(forged.prediction,source.forged_prediction,'forged LeNet prediction mismatch');
  assert.notStrictEqual(honest.prediction,forged.prediction);
  const result={scope:'Independent full LeNet-like client-mediated inference chain',
    authorCode:false,authorModel:false,authorPacking:false,originalLeNet:false,
    firstConvolution:'actual separate BGV run, verified and decrypted from saved transcript',
    firstConvolutionPolynomialDegree:firstReport.polynomialDegree,
    firstConvolutionField:source.field,firstConvolutionChecksAccepted:firstReport.allChecksAccepted,
    firstConvolutionChangedEntries:firstChanged,
    subsequentField:q,subsequentPolynomialDegree:degree,securityLevel:'tc128',
    encryptedOperations:['square1','pool1','conv2','square2','pool2','fc1','fc2','fc3'],
    clientOperations:['first-convolution bias and fixed-point normalization','ReLU after fc1','ReLU after fc2'],
    verifier:'matrix checksum+returned tag+golden; exact square relative to accepted state',
    allDownstreamEncryptedOperationsVerified:true,
    sampleIndex:source.sample_index,trueLabel:source.true_label,
    honestPrediction:honest.prediction,forgedPrediction:forged.prediction,
    honestLogits:honest.logits,forgedLogits:forged.logits,
    stages:record,totalSeconds:seconds(start)};
  const dest=path.join(here,`dataseal_lenet_reencoded_chain_bgv_n${degree}_20261115.json`);
  fs.writeFileSync(dest,JSON.stringify(result,null,2)+'\n');
  console.log(JSON.stringify(result,null,2));
  ev.delete();dec.delete();enc.delete();encoder.delete();relin.delete();
  sk.delete();pk.delete();kg.delete();
})().catch(e=>{console.error(e);process.exitCode=1;});
