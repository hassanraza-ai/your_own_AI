// Browser-independent controller tests. No network, DOM library or real IndexedDB.
const test=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const fs=require("node:fs");
const read=name=>fs.readFileSync(require.resolve("../docs/"+name),"utf8");

function mount() {
  const nodes=new Map(),records=new Map(),workers=[];
  class Control {
    constructor(text="",value="") {
      this.children=[]; this.value=value; this.textContent=text;
      this.validity={valid:true};
    }
    set id(id){nodes.set(id,this);}
    add(child){this.children.push(child);}
    append(...children){this.children.push(...children);}
    replaceChildren(...children){this.children=children;}
    setAttribute(){}
    addEventListener(){}
    focus(){}
    click(){return this.onclick();}
    getContext(){return {canvas:this,clearRect(){},beginPath(){},moveTo(){},lineTo(){},stroke(){}};}
  }
  for (const [,id] of read("index.html").matchAll(/ id="([^"]+)"/g)) new Control().id=id;
  const el=id=>nodes.get(id);
  const document={getElementById:el,createElement:()=>new Control()};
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
  const code=["settings","app","gallery","workspace"].map(name=>read(name+".js")).join("\n");
  vm.runInNewContext(code,{Worker,document,localRecord,navigator:{},Option:Control,
    TextEncoder,confirm:()=>true,setTimeout(){},clearTimeout(){}});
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
