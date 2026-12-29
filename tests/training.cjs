const test=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const fs=require("node:fs");
const tf=require("../docs/vendor/tf.min.js");
const sources=["settings","engine","worker"].map(name=>fs.readFileSync(require.resolve("../docs/"+name+".js"),"utf8"));
const messages=[];
const api=vm.runInNewContext(sources.join("\n")+"\n;({train,prepare,restore,presetValues,run,encode,modelCost,scheduledRate,sampleToken,stopBoundary})",{
  importScripts(){},self:{crypto:globalThis.crypto},crypto:globalThis.crypto,tf,TextEncoder,Int32Array,Float32Array,performance,
  postMessage(m){messages.push(structuredClone(m));}
});
const text="abc abc 🙂 xyz ".repeat(110);
const settings={...api.presetValues("quick"),steps:20,context:8,batchSize:1};
test("resume Adam state with the original text only",async()=>{
  messages.length=0;
  const full=await api.run({text,settings,save:true,gpu:true});
  assert(messages.some(m=>m.type==="fallback"));
  const recovery=messages.find(m=>m.type==="checkpoint").state;
  assert.equal(recovery.step,10);
  await assert.rejects(api.train({text:text+"x",recovery}),/original/);
  await assert.rejects(api.train({text,recovery:{...recovery,slots:[]}}),/optimizer/);
  await api.train({text,recovery,save:true});
  const a=messages.filter(m=>m.state?.step===20);
  assert.equal(a.length,2);
  let delta=0;
  for (const [key,row] of Object.entries(a[0].state.latest.weights))
    row.forEach((v,i)=>delta=Math.max(delta,Math.abs(v-a[1].state.latest.weights[key][i])));
  assert(delta<1e-5,"max weight delta "+delta);
  assert(full.training.bestStep>0);
});
test("BPE preserves Unicode, excludes holdout and rejects invalid merge IDs",async()=>{
  const data=api.prepare(text+"Ω",10,8,"bpe");
  assert(data.merges.length>0);
  assert.equal(data.valid.at(-1),0);
  const ids=api.encode(text,data.vocab,data.merges);
  assert.equal(Array.from(ids,i=>data.vocab[i-1]).join(""),text);
  const bundle=await api.train({text,settings:{...settings,steps:10},mode:"bpe"});
  const m=api.restore(JSON.parse(JSON.stringify(bundle)));
  assert(m.generate("abc",3,0).length>3);
  m.dispose();
  bundle.merges[0][0]=9999;
  assert.throws(()=>api.restore(bundle),/JSON/);
});

test("inspection is causal, normalized and read-only",async()=>{
  const m=api.restore(await api.train({text,settings:{...settings,steps:10}}));
  const before=m.snapshot(),view=m.inspect("abc");
  assert.equal(view.matrix[0][2],0);
  assert(Math.abs(view.probabilities.reduce((a,b)=>a+b)-1)<1e-5);
  assert.deepEqual(before,m.snapshot());
  m.dispose();
});

test("causal mean supports continuation and fine-tuning with a fixed vocabulary",async()=>{
  const opts={...settings,steps:10};
  const source=await api.train({text,settings:opts,kind:"mean"});
  const next=await api.train({text:"Ω"+text,settings:opts,source});
  assert.equal(next.training.unknown,1);
  assert.equal(next.config.kind,"mean");
  assert.deepEqual(next.vocab,source.vocab);
  const m=api.restore(JSON.parse(JSON.stringify(next)));
  assert.equal(m.inspect("abc").matrix,undefined);
  assert(m.generate("a",4,0).length>=5);
  m.dispose();
  await assert.rejects(api.train({text:"Ω".repeat(600),settings:opts,source}),/match/);
});

test("telemetry measures work and held-out predictions",async()=>{
  const model=await api.train({text,settings});
  const row=model.training.history.at(-1);
  assert.equal(row.tokens,160);
  assert.equal(row.perplexity,Math.exp(row.valid));
  assert.equal(row.weightBytes,Object.values(model.weights).flat().length*4);
  assert(row.gradientNorm>0 && row.weightNorm>0 && row.accuracy>=0 && row.accuracy<=1);
  assert(row.tokensPerSecond>0 && row.tensors>0);
});

test("v3 architecture calculator agrees with actual weight shapes",async()=>{
  for (const activation of [1,2]) {
    const config={...settings,steps:10,expansion:3,activation,position:1,normalization:1,initialization:1,tied:1,dropout:0.1};
    const b=await api.train({text,settings:config});
    assert.equal(api.modelCost(config,b.vocab.length).parameters,Object.values(b.weights).flat().length);
    const m=api.restore(JSON.parse(JSON.stringify(b)));
    assert.equal(m.generate("a",3,0),m.generate("a",3,0));
    m.dispose();
    b.config.activation=99;
    assert.throws(()=>api.restore(b),/Activation/);
  }
});

test("all optimizers resume accumulated batches and keep scheduled rates",async()=>{
  for (const optimizer of [0,1,2,3]) {
    messages.length=0;
    const opts={...settings,steps:12,optimizer,warmup:2,schedule:2,accumulation:2,decay:0.01,clip:0.5,dropout:0.1,saveEvery:6};
    const full=await api.train({text,settings:opts,save:true});
    const recovery=messages.find(m=>m.state?.step===6).state;
    const resumed=await api.train({text,recovery,save:true});
    assert.equal(resumed.training.history.at(-1).tokens,192);
    assert(Math.abs(api.scheduledRate(opts,12,12)-opts.learningRate*0.1)<1e-9);
    assert(Math.abs(full.training.history.at(-1).valid-resumed.training.history.at(-1).valid)<1e-4);
  }
});

test("sampling penalties, nucleus filtering, stop sequences and repeatable generation",async()=>{
  assert.equal(api.sampleToken([2,1.9],[1],()=>0,0,0,{repetition:2}).id,1);
  assert.equal(api.sampleToken([2,1],[1,1],()=>0,0,0,{frequency:0.6}).id,1);
  assert.equal(api.sampleToken([2,1],[],()=>0.99,1,0,{topP:0.05}).id,0);
  assert.equal(api.stopBoundary("abEN",["END"],false).text,"ab");
  assert.equal(api.stopBoundary("abEND!",["END"],true).text,"ab");
  const m=api.restore(await api.train({text,settings}));
  const generate=opts=>m.generate("abc",24,1,Math.random,0,null,{sampleSeed:42,...opts});
  const result=generate({});
  assert.equal(generate({}),result);
  assert.equal(generate({stops:[result.slice(3,6)]}),"abc");
  m.dispose();
});

test("epoch targets are bounded, patience return usable models",async()=>{
  const byEpoch=await api.train({text,settings:{...settings,epochs:0.01}});
  assert.equal(byEpoch.training.steps,10);
  const limited=await api.train({text,settings:{...settings,steps:20,patience:1,evaluateEvery:1,optimizer:2,learningRate:0.0001,clip:1e-10}});
  assert.equal(limited.training.reason,"early stop");
  const m=api.restore(limited);m.dispose();
});
