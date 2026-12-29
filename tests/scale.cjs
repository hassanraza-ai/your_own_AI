const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const tf=require("../docs/vendor/tf.min.js");
const code=["settings","engine","worker","gallery"].map(k=>fs.readFileSync(require.resolve("../docs/"+k+".js"),"utf8")).join("\n");
const events=[];
const api=vm.runInNewContext(code+"\n;({Transformer,routingBase,run,train,prepareStream,prepare,presetValues,checkBudget,restore,packFloats,unpackFloats,checkedValues,TRAIN_KEYS})",
  {tf,atob,btoa,crypto:globalThis.crypto,performance,TextEncoder,TextDecoder,Int32Array,Float32Array,self:{crypto:globalThis.crypto},importScripts(){},postMessage(m){if (["fallback","checkpoint"].includes(m.type)) events.push(structuredClone(m));}});
test("Lite and extended capacity stay within distinct budgets",()=>{
  const lite=api.presetValues("lite");
  assert.equal(lite.batchSize,1);
  assert.equal(lite.workload,0);
  assert(api.checkBudget(lite,32).parameters<5000);
  const big={...lite,width:256,layers:10,expansion:4};
  assert.equal(api.checkBudget(big,4145).parameters,9999872);
  assert.throws(()=>api.checkBudget(big,4146),/10 million/);
  assert.throws(()=>api.checkBudget({...big,context:2048},100),/working set/);
  for (const context of [512,1024,2048]) {
    const config=api.checkedValues(api.TRAIN_KEYS,{...lite,context});
    assert(api.checkBudget(config,30).trainingBytes<256*1048576);
    assert(api.prepare("abc ".repeat(6000),10,context).valid.length>context);
  }
  const chars=Array.from({length:8192},(_,i)=>String.fromCodePoint(0x4e00+i)).join("");
  assert.equal(api.prepare(chars.repeat(2)).vocab.length,8192);
});
test("packed weights preserve floats and reject truncated data",()=>{
  const v=new Float32Array([1,-3,0,0.55]);
  assert.deepEqual([...api.unpackFloats(api.packFloats(v),4)],[...v]);
  assert.throws(()=>api.unpackFloats({f32:"AAAA"},4),/weights/);
});
test("million parameter CPU update and portable checkpoint",{skip:process.env.YOAI_SCALE!=="1"},async()=>{
  const settings={...api.presetValues("scale"),context:8,steps:10};
  const b=await api.train({text:"abcde ".repeat(150),settings});
  assert(b.training.history.at(-1).parameters>1e6);
  const m=api.restore(JSON.parse(JSON.stringify(b)));
  assert.equal(m.generate("a",4,0).length,5);m.dispose();
});

test("bounded UTF-8 blocks preserve characters and keep validation out of the vocabulary",async()=>{
  const options=api.presetValues("lite");
  const input="a🙂b\r\n".repeat(240)+"Ω".repeat(80);
  const file=new Blob([input]);
  const stream=await api.prepareStream(file,options,null,101);
  let result="";
  for(let i=1;i<=stream.blocks;i++) {
    await stream.select(i,stream.blocks);
    result+=Array.from(stream.train,k=>stream.vocab[k-1]).join("");
  }
  assert(stream.blocks>2);
  assert(input.replaceAll("\r\n","\n").startsWith(result));
  assert(!stream.vocab.includes("Ω"));
  assert.equal(stream.valid.at(-1),0);
  await assert.rejects(api.prepareStream(new Blob(["a".repeat(1024),new Uint8Array([255])]),options,null));
  const b=await api.train({file,settings:{...options,steps:10}});
  assert.equal(b.training.streamBlocks,1);
  assert.equal(b.training.history.at(-1).step,10);
});
test("routing exercise adapts predictions with frozen input and decoder blocks",async()=>{
  const settings={...api.presetValues("quick"),steps:80,context:8,learningRate:0.02,schedule:2,workload:2};
  const source=api.routingBase;
  const lines=["fee=C","card=C","login=A","reset=A","box=B","ship=B"];
  const text=(lines.join("\n")+"\n").repeat(36);
  const result=await api.train({source,text,settings,tuning:"head"});
  assert.equal(result.training.trainable,400);
  assert.notDeepEqual(result.weights.readout,source.weights.readout);
  const before=api.restore(source),after=api.restore(JSON.parse(JSON.stringify(result)));
  try {
    for(const line of lines){
      assert.notEqual(before.generate(line.slice(0,-1),1,0),line);
      assert.equal(after.generate(line.slice(0,-1),1,0),line);
    }
    for (const key of Object.keys(source.weights)) if (!["readout","gain","bias"].includes(key))
      assert.deepEqual([...after.snapshot()[key]],[...before.snapshot()[key]]);
  } finally {before.dispose();after.dispose();}
});

test("Lite stream recovery verifies the original file and resumes on CPU",async()=>{
  events.length=0;
  const settings={...api.presetValues("lite"),steps:20};
  const file=new Blob(["abc".repeat(200000)]);
  const full=await api.run({file,settings,gpu:true,save:true});
  assert(events.some(m=>m.type==="fallback"));
  assert.equal(full.training.backend,"cpu");
  assert(full.training.streamBlocks>1);
  const recovery=events.find(m=>m.state?.step===10).state;
  await assert.rejects(api.train({file:new Blob(["abc".repeat(199999)+"xyz"]),recovery}),/original/);
  const resumed=await api.train({file,recovery});
  assert.equal(resumed.training.history.at(-1).step,20);
  assert(Math.abs(resumed.training.history.at(-1).valid-full.training.history.at(-1).valid)<1e-5);
});
test("head tuning recovers only its optimizer slots",async()=>{
  events.length=0;
  const settings={...api.presetValues("quick"),steps:20,workload:2};
  const text="fee=C\ncard=C\nlogin=A\nreset=A\nbox=B\nship=B\n".repeat(36);
  const full=await api.train({text,settings,source:api.routingBase,tuning:"head",save:true});
  const recovery=events.find(m=>m.state?.step===10).state;
  assert.equal(recovery.slots.length,7);
  const resumed=await api.train({text,recovery});
  assert.equal(resumed.training.trainable,400);
  assert.equal(resumed.training.strategy,"head");
  assert(Math.abs(resumed.training.history.at(-1).valid-full.training.history.at(-1).valid)<1e-5);
});

test("reject a mismatched fine-tuning dataset without leaking a model",async()=>{
  const start=tf.memory().numTensors;
  await assert.rejects(api.train({text:"Ω".repeat(1000),source:api.routingBase,settings:api.presetValues("quick")}),/No training tokens/);
  assert.equal(tf.memory().numTensors,start);
});
test("last block training freezes earlier layers and shared token weights",async()=>{
  const settings={...api.presetValues("lite"),steps:10,layers:2,tied:1};
  const text="north south east west\n".repeat(60);
  const source=await api.train({text,settings});
  const result=await api.train({text,settings,source,tuning:"last"});
  assert.deepEqual(result.weights.tokens,source.weights.tokens);
  assert.deepEqual(result.weights["0up"],source.weights["0up"]);
  assert.notDeepEqual(result.weights["1up"],source.weights["1up"]);
  assert.equal(result.weights.readout,undefined);
});
test("allocate a near-capacity model and train with a 512-token window",{skip:process.env.YOAI_SCALE!=="1"},async()=>{
  const lite=api.presetValues("lite");
  const big={...lite,width:256,layers:10,expansion:4};
  const vocab=Array.from({length:4145},(_,i)=>String.fromCodePoint(0x4e00+i));
  const model=new api.Transformer(vocab,null,Math.random,big);
  try {
    assert.equal(Object.values(model.weights).reduce((n,w)=>n+w.size,0),9999872);
  } finally {model.dispose();}
  const result=await api.train({text:"abc ".repeat(2000),settings:{...lite,context:512,steps:10}});
  assert.equal(result.training.history.at(-1).step,10);
  assert(Number.isFinite(result.training.validationLoss));
});
