// Verifier-interpretation and parameter tests for the published DataSeal equations.
// Run one configuration per process to bound node-seal/WASM memory.
const assert = require('assert');
const SEAL = require('node-seal');
const q = 65537, mod = x => ((x % q) + q) % q;
let state = 20261115;
const rnd = () => { state = (Math.imul(1664525, state) + 1013904223) >>> 0; return state % q; };
const dot = (a,b) => a.reduce((s,x,i) => mod(s+x*b[i]),0);
const equal = (a,b) => a.length===b.length && a.every((x,i)=>x===b[i]);
// These functions receive only server-visible ciphertexts, public scalars and evaluator helpers.
function kernel(ev, cols, tags, honest) {
  return ev.add(honest, ev.sub(ev.multiply(tags[1],cols[0]),ev.multiply(tags[0],cols[1])));
}
function packedEvaluate(ev, encPlain, cols, coeff, n, goldenCoeff=coeff) {
  return cols.map((ct,j)=>ev.multiplyPlain(ct,encPlain([
    ...Array(n+1).fill(coeff[j]),goldenCoeff[j]
  ]))).reduce((a,b)=>ev.add(a,b));
}
(async()=>{
  const mode=process.argv[2]||'ladder';
  const N=Number(process.argv[3]||8192), n=Number(process.argv[4]||6);
  const bits=process.argv[5]&&process.argv[5]!=='default'?process.argv[5].split(',').map(Number):null;
  const trials=Number(process.argv[6]||10), d=mode==='tight'?n:5;
  const probe=process.argv[7]==='probe';
  const seal=await SEAL();
  const parms=seal.EncryptionParameters(seal.SchemeType.bgv);
  parms.setPolyModulusDegree(N);
  parms.setCoeffModulus(bits?seal.CoeffModulus.Create(N,Int32Array.from(bits)):seal.CoeffModulus.BFVDefault(N));
  parms.setPlainModulus(seal.Modulus(q));
  const ctx=seal.Context(parms,true,seal.SecurityLevel.tc128);
  const out={mode,N,n,d,q,coeffBits:bits||'BFVDefault',trials,seed:20261115,
    authorCode:false,relinKeys:false,galoisKeys:false,contextValid:ctx.parametersSet(),sealVersion:seal.Version};
  if(!ctx.parametersSet()){console.log(JSON.stringify(out,null,2));return;}
  const records=[];
  for(let t=0;t<trials;t++){
    const owned=[]; const keep=x=>{owned.push(x);return x;};
    const kg=keep(seal.KeyGenerator(ctx)), pk=keep(kg.createPublicKey()), sk=keep(kg.secretKey());
    const be=keep(seal.BatchEncoder(ctx)), en=keep(seal.Encryptor(ctx,pk)), de=keep(seal.Decryptor(ctx,sk));
    const raw=keep(seal.Evaluator(ctx));
    const ev=Object.fromEntries(['add','sub','multiply','multiplyPlain'].map(f=>[f,(...args)=>keep(raw[f](...args))]));
    const pt=xs=>keep(be.encode(Int32Array.from(xs.map(x=>mod(x)>32768?mod(x)-q:mod(x)))));
    const enc=xs=>keep(en.encrypt(pt(xs)));
    const dec=(ct,len=n)=>Array.from(be.decode(keep(de.decrypt(ct))).slice(0,len),mod);
    const A=Array.from({length:n},()=>Array.from({length:d},rnd)), B=Array.from({length:d},rnd);
    const k=Array.from({length:n},rnd), alpha=1+rnd()%(q-1);
    const cols=Array.from({length:d},(_,j)=>A.map(r=>r[j]));
    const tags=cols.map(c=>dot(k,c));
    const C=A.map(r=>dot(r,B)), h=dot(k,C), g=mod(alpha*h);
    const verify=xs=>{const sum=dot(k,xs.slice(0,n))===xs[n], golden=xs[n+1]===g,
      scalar=xs[n+1]===mod(alpha*xs[n]); return {alg4:sum&&golden,appA:sum&&scalar,union:sum&&golden&&scalar};};
    if(mode==='tight'){
      const ec=cols.map(enc), et=tags.map(z=>enc(Array(n).fill(z)));
      const eg=tags.map(z=>enc(Array(n).fill(mod(alpha*z))));
      const lin=cs=>cs.map((c,j)=>ev.multiplyPlain(c,pt(Array(n).fill(B[j]||1)))).reduce((a,b)=>ev.add(a,b));
      // Avoid transparent ciphertext exceptions for a zero public coefficient;
      // define the workload using the same explicitly recorded nonzero B.
      const Bc=B.map(x=>x||1), truth=A.map(r=>dot(r,Bc));
      const hc=lin(ec), ht=lin(et), hg=lin(eg), forged=kernel(ev,ec,et,hc);
      const hp=dec(hc), fp=dec(forged), th=dec(ht)[0], tg=dec(hg)[0];
      const expectedError=cols[0].map((x,i)=>mod(tags[1]*x-tags[0]*cols[1][i]));
      const honestCorrect=equal(hp,truth)&&th===dot(k,truth)&&tg===mod(alpha*dot(k,truth));
      const accepted=dot(k,fp)===th && tg===mod(alpha*th) && tg===mod(alpha*dot(k,truth));
      records.push({trial:t,honestCorrect,attackDecodesToIntended:equal(fp,truth.map((x,i)=>mod(x+expectedError[i]))),
        wrongAccepted:honestCorrect&&!equal(fp,truth)&&accepted,
        honestNoise:Math.min(...[hc,ht,hg].map(c=>de.invariantNoiseBudget(c))),forgedNoise:de.invariantNoiseBudget(forged)});
    }else{
      const ec=cols.map((c,j)=>enc([...c,tags[j],mod(alpha*tags[j])]));
      const B2=B.map((x,j)=>mod(x+j+1));
      const honest=packedEvaluate(ev,pt,ec,B,n);
      const keepGolden=packedEvaluate(ev,pt,ec,B2,n,B);
      const allRows=packedEvaluate(ev,pt,ec,B2,n);
      const addColumn=ev.add(honest,ev.multiplyPlain(ec[0],pt([...Array(n+1).fill(1),0])));
      const res={trial:t};
      for(const [name,ct] of Object.entries({honest,keepGolden,allRows,addColumn})){
        const xs=dec(ct,n+2), checks=verify(xs), wrong=!equal(xs.slice(0,n),C);
        assert(de.invariantNoiseBudget(ct)>0);
        if(name==='honest')assert(!wrong&&checks.union);
        if(name==='keepGolden'||name==='addColumn')assert(wrong&&checks.alg4);
        if(name==='allRows')assert(wrong&&checks.appA);
        res[name]={wrong,...checks,noise:de.invariantNoiseBudget(ct)};
      }
      // Generic kernel in explicitly replicated separate-tag layout.
      const separate=cols.map(enc), st=tags.map(z=>enc(Array(n).fill(z)));
      const hct=enc(C), forged=kernel(ev,separate,st,hct), fp=dec(forged);
      res.kernel={wrong:!equal(fp,C),...verify([...fp,h,g]),noise:de.invariantNoiseBudget(forged)};
      if(!probe)assert(res.kernel.wrong&&res.kernel.union&&res.kernel.noise>0);
      // Corrected product verifier, honest square [4,9], tag 7^2*4*9=1764.
      // c=2 and c^-1=32769: one plaintext multiply, tags unchanged.
      const polyHonest=enc([4,9,1764]);
      const polyForge=ev.multiplyPlain(polyHonest,pt([2,32769,1]));
      const poly=dec(polyForge,3);
      assert(equal(poly,[8,32773,1764]));
      assert(mod(49*mod(poly[0]*poly[1]))===poly[2]);
      res.reciprocalScaling={wrong:true,accepted:true,output:poly,noise:de.invariantNoiseBudget(polyForge)};
      records.push(res);
    }
    for(let i=owned.length-1;i>=0;i--)owned[i].delete();
  }
  out.records=records;
  if(mode==='tight')out.summary={honestCorrect:records.filter(r=>r.honestCorrect).length,
    intendedForgery:records.filter(r=>r.attackDecodesToIntended).length,
    wrongAccepted:records.filter(r=>r.wrongAccepted).length,
    minHonestNoise:Math.min(...records.map(r=>r.honestNoise)),minForgedNoise:Math.min(...records.map(r=>r.forgedNoise))};
  console.log(JSON.stringify(out,null,2));
})().catch(e=>{console.error(e);process.exitCode=1;});
