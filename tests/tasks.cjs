const test=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const fs=require("node:fs");
const code=fs.readFileSync(require.resolve("../docs/tasks.js"),"utf8");
const api=vm.runInNewContext(code+"\n;({indexSources,answerQuestion,retrieve})");
test("rank passages and cite the matching sentence from the right source",()=>{
  const index=api.indexSources([{name:"North",text:"The tower opens at noon.\nThe ferry departs at 6 pm."},
    {name:"South",text:"The greenhouse opens at noon. The orchid room is beside the pond."}]);
  const a=api.answerQuestion(index,"Where is the orchid room?");
  assert.equal(a.sentence,"The orchid room is beside the pond.");
  assert.equal(a.source.name,"South");
  assert.equal(api.answerQuestion(index,"When does the ferry depart?").source.number,2);
  assert.equal(api.answerQuestion(index,"Who painted the submarine?"),null);
  assert.equal(api.answerQuestion(index,"the"),null);
  assert.throws(()=>api.indexSources([{text:"x".repeat(500001)}]),/Limit/);
});
