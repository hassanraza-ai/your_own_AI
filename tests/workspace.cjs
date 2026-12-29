// Browser-independent controller tests. No network, DOM library or real IndexedDB.
const test=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const fs=require("node:fs");
const read=name=>fs.readFileSync(require.resolve("../docs/"+name),"utf8");

function mount(full=false) {
  const nodes=new Map(),records=new Map(),workers=[];
  class Control {
    constructor(text="",value="") {
      this.children=[]; this.value=value; this.textContent=text;
      this.validity={valid:true}; this.dataset={};this.style={setProperty(){}};
    }
    set id(id){nodes.set(id,this);}
    add(child){if (!this.children.length) this.value=child.value;this.children.push(child);}
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=children;this.value=children[0]?.value??"";}
    scrollIntoView(){}
    setAttribute(){}
    addEventListener(){}
    focus(){}
    click(){return this.onclick();}
    getContext(){return {canvas:this,fillRect(){},fillText(){},setLineDash(){},clearRect(){},beginPath(){},moveTo(){},lineTo(){},stroke(){}};}
  }
  for (const [,id] of read("index.html").matchAll(/ id="([^"]+)"/g)) new Control().id=id;
  const el=id=>nodes.get(id);
  const document={body:el("overview"),addEventListener(){},getElementById:el,createElement:()=>new Control()};
  class Worker {
    constructor(){workers.push(this);}
    postMessage(msg){this.data=msg;}
    terminate(){this.stopped=true;}
    reply(data){this.onmessage({data});}
  }
  const localRecord=async (method,key,value)=>{
    if (method==="getAllKeys") return [...records.keys()];
    if (method==="put") return records.set(key,structuredClone(value));
    return records[method](key);
  };
  const parts=["settings","app","gallery","workspace"];
  if (full) {
    parts.push("monitor","studio","tasks");
    el("zoom").value="1";el("backend").value="cpu";el("tokenizer").value="char";el("kind").value="attention";
  }
  const code=parts.map(name=>read(name+".js")).join("\n");
  vm.runInNewContext(code,{Worker,document,localRecord,navigator:{},Option:Control,
    location:{hostname:"localhost"},performance,matchMedia:()=>({matches:false}),setInterval(){},
    getComputedStyle:()=>({getPropertyValue:()=>"#333"}),TextEncoder,confirm:()=>true,setTimeout(){},clearTimeout(){}});
  return {el,records,workers};
}

test("cleanup, named copies, tutorial, cancel, conversation and reset",async()=>{
  const {el,records,workers}=mount();
  el("corpus").value="  a   b  ";
  el("clean").click(); assert.equal(el("corpus").value,"a b");
  el("undo").click(); assert.equal(el("corpus").value,"  a   b  ");
  el("guide").click();
  const text=el("corpus").value;
  assert(text.length>512);
  el("recordName").value="Example";
  await el("saveText").click();
  el("corpus").value="";
  await el("loadItem").click();
  assert.equal(el("corpus").value,text);
  await el("removeItem").click(); assert.equal(records.size,0);
  el("guide").click();
  assert.equal(workers[0].data.save,false);
  el("cancel").click(); assert(workers[0].stopped);
  el("colors").click();
  const active=workers[1];
  active.reply({type:"model",bundle:JSON.parse(active.data.json)});
  await el("saveModel").click();
  assert(records.has("Model · Example"));
  el("train").click(); el("cancel").click();
  assert(!active.stopped); assert(!el("generate").disabled);
  el("chat").value="hello";
  el("send").click();
  active.reply({type:"generated",text:active.data.prompt+"answer\nmore"});
  assert.equal(el("messages").textContent,"You: hello\nAI: answer");
  el("reset").click(); assert.equal(el("messages").textContent,"");
});

test("storage transaction aborts are surfaced to callers",async()=>{
  const tx={objectStore(){return {put(){queueMicrotask(()=>tx.onabort());return {};}};}};
  const indexedDB={open(){
    const request={result:{transaction:()=>tx}};
    queueMicrotask(()=>request.onsuccess());
    return request;
  }};
  const record=vm.runInNewContext(read("storage.js")+"\n;localRecord",{indexedDB});
  await assert.rejects(record("put","latest",{}),/Storage unavailable/);
});

test("offline cache serves studio files only",async()=>{
  const handlers={},scope="https://example.org/your_own_AI/";
  const self={registration:{scope},addEventListener:(key,fn)=>{handlers[key]=fn;}};
  const caches={open:async()=>({match:async()=>"cached"})};
  vm.runInNewContext(read("sw.js"),{self,caches,URL});
  for(const path of ["index.html","worker.js","vendor/tf.min.js","analytics-consent.js","index.html?private","https://example.org/other/"]) {
    let result;
    handlers.fetch({request:{method:"GET",url:new URL(path,scope).href},respondWith:p=>{result=p;}});
    assert.equal(await result,["index.html","worker.js","vendor/tf.min.js"].includes(path)?"cached":undefined);
  }
});

test("dashboard manages advanced mode, presets and archived runs without browser metrics",async()=>{
  const {el,records,workers}=mount(true);
  const settle=()=>new Promise(resolve=>setImmediate(resolve));
  await settle();
  el("advancedMode").click();
  assert.equal(el("overview").dataset.mode,"advanced");
  el("presetName").value="Test";
  await el("savePreset").click();
  assert(records.has("Preset/Test"));
  el("steps").value=123;await el("applyPreset").click();
  assert.equal(Number(el("steps").value),300);
  el("archive").checked=true;
  el("example").click();el("train").click();
  const w=workers.at(-1);
  const row={step:300,train:1.1,valid:1.3,tokens:28800};
  const bundle={config:{context:24,width:32,layers:2,heads:2},vocab:["a","b"],merges:[],
    training:{...w.data.settings,history:[row],validationLoss:1.3,bestStep:300,backend:"cpu",reason:"complete"}};
  w.reply({type:"progress",...row,steps:300});
  w.reply({type:"model",bundle,comparison:{before:"a",after:"b"}});
  await settle();
  assert([...records.keys()].some(k=>k.startsWith("Run/")));
  assert.match(el("runSummary").textContent,/best step 300/);
  assert.match(el("cursor").textContent,/1.3/);
  el("duplicate").click();
  assert.equal(el("backend").value,"cpu");
  el("train").click();
  workers.at(-1).reply({type:"model",bundle});
  await settle();
  assert.match(el("samples").children[0].textContent,/preview skipped/);
  assert.equal(el("restoreRun").disabled,false);
  el("resetLayout").click();
  assert.equal(el("overview").dataset.mode,"simple");
});

test("sample configures a learnable task and keeps the original story accessible",()=>{
  const {el,workers}=mount();
  el("story").click();
  assert.match(el("corpus").value,/Mara/);
  const oldStory=el("corpus").value;
  el("example").click();
  assert.equal(el("sampleHelp").hidden,false);
  assert.equal(el("prompt").value,"The night train ");
  assert.equal(Number(el("temperature").value),0);
  assert.equal(Number(el("count").value),19);
  el("train").click();
  const {text,settings,mode,kind,gpu}=workers[0].data;
  assert.equal(text,"The night train stops at the river.\nA red boat waits by the bridge.\n".repeat(24));
  assert.equal(settings.steps,300);
  assert.equal(mode,"char");
  assert.equal(kind,"attention");
  assert.equal(gpu,false);
  el("cancel").click();el("story").click();
  assert.equal(el("corpus").value,oldStory);
});

// The exact default walkthrough is slower than the unit tests. Run with
// YOAI_SAMPLE=1 node --test tests/workspace.cjs
test("Use sample learns the complete demonstration sentence on the CPU",{
  skip: process.env.YOAI_SAMPLE!=="1"
},async()=>{
  const tf=require("../docs/vendor/tf.min.js");
  const {el,workers}=mount();
  el("example").click();
  el("train").click();
  const {train,restore}=vm.runInNewContext(["settings","engine","worker"].map(name=>read(name+".js")).join("\n")+
    "\n;({train,restore})",{tf,self:{crypto:globalThis.crypto},crypto:globalThis.crypto,performance,TextEncoder,Int32Array,Float32Array,
      importScripts(){},postMessage(){}});
  const bundle=await train(workers[0].data);
  const model=restore(bundle);
  try {
    const result=model.generate(el("prompt").value,Number(el("count").value),Number(el("temperature").value));
    assert.equal(result,el("corpus").value.split("\n")[0]);
  } finally { model.dispose(); }
});

test("Library runs a built-in through the active worker without writing personal records",()=>{
  const {el,workers,records}=mount();
  el("taskModel").value="1";el("taskModel").onchange();
  el("taskDataset").click();
  assert(el("corpus").value.includes("cat=gato"));
  el("runTask").click();
  const worker=workers[0];
  const bundle=JSON.parse(worker.data.json);
  worker.reply({type:"model",bundle});
  assert.equal(worker.data.type,"generate");
  assert.equal(worker.data.prompt,"cat=");
  assert.equal(worker.data.stops[0],"\n");
  assert.equal(worker.data.settings.temperature,0);
  assert.equal(records.size,0);
});

test("Lite and local task controls work without starting a worker",()=>{
  const {el,workers}=mount(true);
  el("backend").value="gpu";el("tokenizer").value="bpe";
  el("liteSetup").click();
  assert.equal(el("backend").value,"cpu");
  assert.equal(el("tokenizer").value,"char");
  assert.equal(+el("batchSize").value,1);
  assert.equal(+el("workload").value,0);
  el("docExample").click();
  assert.match(el("extract").textContent,/beside the pond/);
  assert.match(el("evidence").children[0].textContent,/Garden guide/);
  el("eraseSources").click(); assert.equal(el("extract").textContent,"");
  el("classSample").click();
  assert.equal(el("prediction").textContent,"Shipping");
  assert.match(el("classStats").textContent,/3 held-out/);
  el("clearClass").click();assert.equal(el("classify").disabled,true);
  assert.equal(workers.length,0);
});

test("Query 10M only downloads when requested, supports cancellation and reuses its worker",()=>{
  const {el,workers}=mount(true);
  assert.equal(workers.length,0);
  el("queryInput").value="List name from games with price below 40";
  el("queryRun").click();
  assert.equal(workers[0].data.asset,"query10m");
  assert.equal(workers[0].data.examplePrompt,"list name from games with price below 40:");
  el("queryCancel").click();
  assert(workers[0].stopped);
  el("queryRun").click();
  const w=workers[1];
  w.reply({type:"queryProgress",loaded:7,total:14});
  assert.match(el("queryState").textContent,/7 \/ 14/);
  w.reply({type:"model",bundle:{config:{context:32,width:320,layers:8,heads:4},vocab:["a","b"],merges:[]}});
  assert.equal(w.data.type,"generate");
  assert.equal(w.data.settings.temperature,0);
  w.reply({type:"generated",text:w.data.prompt+" SELECT name FROM games WHERE price < 40;"});
  assert.equal(el("queryOutput").textContent,"SELECT name FROM games WHERE price < 40;");
  assert.equal(el("queryOutput").hidden,false);
  el("queryInput").value="show count from films with score equal to 60:";
  el("queryRun").click();
  assert.equal(workers.length,2);
  assert.equal(w.data.prompt,el("queryInput").value);
});
