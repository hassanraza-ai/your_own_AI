// Run with node --test tests/model.cjs. Exercise the same engine shipped to browsers.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const tf = require("../docs/vendor/tf.min.js");
const sources = ["settings","engine"].map(name => fs.readFileSync(require.resolve("../docs/"+name+".js"), "utf8"));
const engine = new vm.Script(sources.join("\n")
  + "\n;({Transformer,prepare,restore,FORMAT,CONFIG,randomSource,presetValues,checkedValues,TRAIN_KEYS})")
  .runInNewContext({tf,TextEncoder,Int32Array,Float32Array});
test("held-out characters use the unknown token", () => {
  const data = engine.prepare("ab".repeat(450) + "Ω".repeat(100));
  assert.deepEqual([...data.vocab], ["a","b"]);
  assert(data.valid.every(id => id === 0));
});
test("future characters cannot change the first prediction; exported weights reproduce logits", () => {
  const model = new engine.Transformer(["a","b"], null, engine.randomSource(42));
  const first = (m,seq) => tf.tidy(() => Array.from(m.forward(tf.tensor2d(seq,[1,3],"int32"))
    .slice([0,0,0],[1,1,3]).dataSync()));
  const before = first(model,[1,1,2]);
  assert.deepEqual(first(model,[1,2,1]),before);
  const bundle = {format:engine.FORMAT,config:engine.CONFIG,vocab:model.vocab,weights:model.snapshot()};
  const loaded = engine.restore(JSON.parse(JSON.stringify(bundle)));
  assert.deepEqual(first(loaded,[1,1,2]),before);
  model.dispose(); loaded.dispose();
  bundle.weights.tokens.pop();
  assert.throws(() => engine.restore(bundle), /weights/);
});

test("all templates satisfy the training bounds and alternate architectures round-trip", () => {
  for (const id of ["quick","balanced","extended"]) {
    const settings = engine.checkedValues(engine.TRAIN_KEYS,engine.presetValues(id));
    const {context,width,layers,heads} = settings;
    const config = {context,width,layers,heads,expansion:2};
    const model = new engine.Transformer(["a","b"],null,engine.randomSource(settings.seed),config);
    const loaded = engine.restore({format:engine.FORMAT,vocab:model.vocab,config,weights:model.snapshot()});
    assert.equal(loaded.generate("ab",5,1,()=>0.4,1),model.generate("ab",5,0));
    model.dispose(); loaded.dispose();
  }
});
test("invalid settings and a holdout shorter than one window are rejected", () => {
  assert.throws(() => engine.checkedValues(["steps"],{steps:10.5}), /whole number/);
  assert.throws(() => engine.checkedValues(["learningRate"],{learningRate:NaN}), /number/);
  assert.throws(() => engine.checkedValues(["heads"],{heads:3}), /one of/);
  assert.throws(() => engine.prepare("abcd".repeat(128),5,64), /Each split/);
});
