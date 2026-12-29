const test=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const fs=require("node:fs");
const tf=require("../docs/vendor/tf.min.js");
const read=name=>fs.readFileSync(require.resolve("../docs/"+name),"utf8");

test("control IDs, script order and offline shell agree",()=>{
  const html=read("index.html");
  const ids=Array.from(html.matchAll(/ id="([^"]+)"/g),m=>m[1]);
  assert.equal(ids.length,new Set(ids).size);
  const fields=vm.runInNewContext(read("settings.js")+";Object.keys(FIELDS)");
  for (const name of ["app.js","workspace.js","tasks.js"]) {
    for (const [,id] of read(name).matchAll(/el\("([^"]+)"\)/g)) assert(ids.includes(id)||fields.includes(id),id);
  }
  const scripts=Array.from(html.matchAll(/<script src="([^"]+)"/g),m=>m[1]);
  assert.deepEqual(scripts,["settings.js","storage.js","app.js","gallery.js","workspace.js","monitor.js","studio.js","tasks.js"]);
  new vm.Script(scripts.map(read).join("\n"));
  const shell=vm.runInNewContext(read("sw.js").split("const allowed")[0]+";shell");
  for (const name of [...scripts,"worker.js","engine.js","wiki.html","index.html","style.css","manifest.webmanifest","icon.svg"])
    assert(shell.includes(name)&&read(name).length>0,name);
  assert(!shell.includes("analytics-consent.js"));
  JSON.parse(read("manifest.webmanifest"));
});

test("gallery, failed import, generation and the guided training protocol",async()=>{
  const messages=[],self={crypto:globalThis.crypto};
  const examples=vm.runInNewContext(["settings","engine","worker","gallery"].map(name=>read(name+".js")).join("\n")+
    "\n;({exhibits,presetValues,dispose:()=>active.dispose()})",{tf,self,crypto:globalThis.crypto,performance,TextEncoder,Int32Array,Float32Array,
      importScripts(){},postMessage(m){messages.push(m);}});
  async function send(data,type) {
    await self.onmessage({data});
    const last=messages.at(-1);
    assert.equal(last.type,type,last.message);
    return last;
  }
  for (const bundle of examples.exhibits) {
    await send({type:"load",json:JSON.stringify(bundle)},"model");
    await send({type:"load",json:"{}"},"error");
    const response=await send({type:"generate",prompt:"red ",settings:{temperature:0,topK:0,count:8}},"generated");
    assert.equal(response.text.length,12);
    const token=messages.at(-2);
    assert.equal(token.type,"token");
    assert.equal(token.text,response.text);
    assert(token.probability>0 && token.probability<=1);
  }
  const result=await send({type:"train",text:"red blue green\nblue green red\ngreen red blue\n".repeat(60),
    settings:{...examples.presetValues("quick"),steps:10}},"model");
  assert.equal(result.comparison.after.length,17);
  assert.equal(result.comparison.before.length,17);
  const view=await send({type:"inspect",prompt:"red ",layer:0,head:0},"inspection");
  assert.equal(view.top.length,6);
  const long=await send({type:"ground",question:"a".repeat(50),evidence:"red blue"},"draft");
  assert.match(long.warning,/context/);
  const grounded=await send({type:"ground",question:"red",evidence:"blue"},"draft");
  assert(grounded.text || grounded.warning);
  examples.dispose();
});

test("worker pauses, saves manually, continues, finishes and benchmarks independently",async()=>{
  const self={crypto:globalThis.crypto},events=[];
  function postMessage(m) {
    events.push(m.type==="error"?m.message:m.type);
    const action={paused:"save",checkpoint:"continue",continued:"stop"}[m.type];
    if (action) self.onmessage({data:{type:"control",action}});
    if (m.type==="progress" && m.step===0 && !events.includes("paused"))
      self.onmessage({data:{type:"control",action:"pause"}});
  }
  const {settings,dispose}=vm.runInNewContext(["settings","engine","worker"].map(name=>read(name+".js")).join("\n")+
    "\n;({settings:presetValues('quick'),dispose:()=>active?.dispose()})",{tf,self,crypto:globalThis.crypto,performance,TextEncoder,Int32Array,Float32Array,setTimeout,
      importScripts(){},postMessage});
  const data={type:"train",settings,text:"abc ".repeat(180)};
  await self.onmessage({data});
  assert.deepEqual(events,["progress","progress","paused","checkpoint","continued","progress","model"]);
  await self.onmessage({data:{...data,benchmark:true}});
  dispose();
  assert.equal(events.at(-1),"benchmark");
});

test("local coach requires evidence and detects pressure and overfitting",()=>{
  const coach=vm.runInNewContext(read("studio.js")+"\n;advise");
  const rows=Array.from({length:5},(_,i)=>({train:5-i,valid:1+i*0.03}));
  assert.match(coach(rows.slice(1)),/Collecting/);
  assert.match(coach(rows),/overfitting/);
  assert.match(coach(rows,"critical"),/Eco/);
});
