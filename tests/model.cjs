// Run with node --test tests/model.cjs. Exercise the same engine shipped to browsers.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const tf = require("../docs/vendor/tf.min.js");
const engine = new vm.Script(fs.readFileSync(require.resolve("../docs/engine.js"), "utf8")
  + "\n;({Transformer,prepare,restore,FORMAT,CONFIG,randomSource})")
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
