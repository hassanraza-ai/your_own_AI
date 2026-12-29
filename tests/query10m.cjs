const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const tf=require("../docs/vendor/tf.min.js");
const read=p=>fs.readFileSync(require.resolve("../docs/"+p),"utf8");
const source=["settings","engine","worker"].map(s=>read(s+".js")).join("\n");
function mount(damage=false){
  const messages=[];
  const self={crypto:globalThis.crypto};
  const fetch=async path=>{
    const data=read(path);
    return {ok:true,json:async()=>JSON.parse(data),text:async()=>
      damage && path.endsWith("part-0.txt") ? (data[0]==="A"?"B":"A")+data.slice(1) : data};
  };
  const api=vm.runInNewContext(source+"\n;({loadQuery10M,restore,checkBudget,encode,dispose:()=>active?.dispose()})",{
    self,tf,fetch,crypto:globalThis.crypto,atob,btoa,Int32Array,Float32Array,TextEncoder,TextDecoder,
    performance,importScripts(){},postMessage(m){messages.push(m);}
  });
  return {api,messages,send:async data=>{await self.onmessage({data});return messages.at(-1);}};
}

test("Query 10M is optional, portable and exactly at the parameter limit",async()=>{
  const {api,messages}=mount();
  assert(!read("sw.js").includes("models/query-10m"));
  const b=await api.loadQuery10M();
  assert.equal(messages.filter(m=>m.type==="queryProgress").length,14);
  assert.equal(api.checkBudget(b.config,b.vocab.length).parameters,10000000);
  assert.throws(()=>api.checkBudget(b.config,b.vocab.length+1),/10 million/);
  const json=JSON.stringify(b);
  assert(Buffer.byteLength(json)<64*1024*1024);
  const model=api.restore(JSON.parse(json));
  try {
    assert.equal(Object.values(model.weights).reduce((n,v)=>n+v.size,0),10000000);
    const ids=api.encode("list name from games with price below 40:",b.vocab,b.merges);
    assert(!ids.includes(0));assert.equal(ids.length,11);
  } finally {model.dispose();}
  await assert.rejects(mount(true).api.loadQuery10M(),/damaged/);
});

test("Query 10M generates the five held-out SQL queries with Studio CPU inference",
  {skip:process.env.YOAI_QUERY!=="1"},async()=>{
    const {send,api}=mount();
    const result=await send({type:"load",asset:"query10m"});
    assert.equal(result.type,"model",result.message);
    const prompts=read("index.html").split('id="queryExamples">')[1].split("</select>")[0];
    const rows=[...prompts.matchAll(/<option>([^<]+)<\/option>/g)].map(m=>m[1]);
    const answers=[
      " SELECT name FROM games WHERE price < 40;",
      " SELECT id FROM books ORDER BY score DESC LIMIT 10;",
      " SELECT COUNT(*) FROM films WHERE score = 60;",
      " SELECT * FROM cars ORDER BY id ASC LIMIT 3;",
      " SELECT stock FROM tools WHERE price = 80;"
    ];
    try {
      assert.equal(rows.length,answers.length);
      for(const [i,prompt] of rows.entries()){
        const m=await send({type:"generate",prompt,settings:{temperature:0,count:18,topK:0},stops:["\n"]});
        assert.equal(m.type,"generated",m.message);
        assert.equal(m.text,prompt+answers[i]);
      }
    } finally {api.dispose();}
});
