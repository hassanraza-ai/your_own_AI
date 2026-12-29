const fs=require("node:fs");
const vm=require("node:vm");
const test=require("node:test");
const assert=require("node:assert/strict");
const tf=require("../docs/vendor/tf.min.js");
const code=["settings","engine","worker","gallery"].map(name=>
  fs.readFileSync(require.resolve("../docs/"+name+".js"),"utf8")).join("\n");
const studio=vm.runInNewContext(code+"\n;({taskModels,train,restore,presetValues,modelCost,Transformer})",{
  tf,importScripts(){},postMessage(){},self:{},performance,TextEncoder,Int32Array,Float32Array
});

test("every bundled task completes all supported prompts from serialized weights",()=>{
  assert.equal(studio.taskModels.length,3);
  for(const [i,task] of studio.taskModels.entries()) {
    const model=studio.restore(JSON.parse(JSON.stringify(task.bundle)));
    try {
      const lines=i===0 ? Array.from({length:100},(_,n)=>String(n).padStart(2,"0")+"="+(n%2?"odd":"even")) : task.lines;
      if (i===0) assert.deepEqual([...task.lines],lines.slice(0,80));
      else assert.equal(lines.length,8);
      for(const prompt of task.prompts) assert(lines.some(line=>line.startsWith(prompt)));
      for(const line of lines) {
        const prompt=line.split("=")[0]+"=";
        assert.equal(model.generate(prompt,18,0,Math.random,0,null,{stops:["\n"]}),line,task.title+" "+prompt);
      }
    } finally {model.dispose();}
  }
});

test("Studio 3.0 maximum model parameter count matches the physical variables",()=>{
  const config={...studio.presetValues("balanced"),context:128,heads:4,width:96,layers:4,expansion:4,batchSize:1};
  const vocab=Array.from({length:2048},(_,i)=>String.fromCodePoint(0x4e00+i));
  const model=new studio.Transformer(vocab,null,Math.random,config);
  try {
    assert.equal(studio.modelCost(config,vocab.length).parameters,849792);
    assert.equal(Object.values(model.weights).reduce((n,v)=>n+v.size,0),849792);
  } finally {model.dispose();}
});

// Optional slow smoke test. This synthetic alphabet exercises every embedding row.
test("Studio 3.0 maximum configuration completes ten CPU updates",{
  skip:process.env.YOAI_MAX!=="1"
},async()=>{
  const settings={...studio.presetValues("balanced"),context:128,heads:4,width:96,layers:4,expansion:4,batchSize:1,steps:10,workload:2};
  const text=Array.from({length:2048},(_,i)=>String.fromCodePoint(0x4e00+i)).join("").repeat(2);
  const bundle=await studio.train({text,settings});
  const last=bundle.training.history.at(-1);
  assert.equal(bundle.vocab.length,2048);
  assert.equal(last.step,10);
  assert.equal(last.parameters,849792);
  assert(Number.isFinite(last.train) && Number.isFinite(last.valid));
});
