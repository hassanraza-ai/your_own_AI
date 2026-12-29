const test=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const fs=require("node:fs");
const code=fs.readFileSync(require.resolve("../docs/tasks.js"),"utf8");
const api=vm.runInNewContext(code+"\n;({indexSources,answerQuestion,retrieve,trainClassifier,classExample,classify,readClassifier})");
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

test("classifier holds out each label, ignores unknown words and reloads",()=>{
  const {classifier,count,accuracy}=api.trainClassifier(api.classExample);
  assert.equal(count,3);
  assert.equal(accuracy,1);
  assert.ok(!classifier.vocab.has("request"));
  const model=api.readClassifier(JSON.parse(JSON.stringify(classifier.data)));
  assert.equal(api.classify(model,"help track my parcel").label,"Shipping");
  assert.equal(api.classify(model,"request submarine").label,null);
  const scores=api.classify(model,"reset login").scores;
  assert.equal(scores[0].label,"Account");
  assert.ok(Math.abs(scores.reduce((n,s)=>n+s.score,0)-1)<1e-8);
  const bad=JSON.parse(JSON.stringify(model.data));
  bad.labels[0].terms[0][1]=-1;
  assert.throws(()=>api.readClassifier(bad),/Invalid/);
  assert.throws(()=>api.readClassifier({}),/Invalid/);
});
test("classifier validates labels, handles class imbalance and reports errors",()=>{
  assert.throws(()=>api.trainClassifier(" | example"),/Line/);
  assert.throws(()=>api.trainClassifier("a | a\nb | b"),/three/);
  const result=api.trainClassifier("A|one\n".repeat(9)+"A|two\n"+"B|two\n".repeat(3));
  assert.equal(result.count,3);
  assert.equal(result.errors.length,1);
  assert.equal(result.errors[0].prediction,"B");
  const tie=api.trainClassifier("A|same\n".repeat(3)+"B|same\n".repeat(3));
  assert.equal(api.classify(tie.classifier,"same").label,null);
});
