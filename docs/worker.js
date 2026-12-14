importScripts("vendor/tf.min.js","engine.js");
let active = null;
let bundle = null;
const ready = tf.setBackend("cpu").then(() => tf.ready());

async function train({text,steps}) {
  if (![100,300,1000].includes(steps)) throw Error("Choose a training duration.");
  const data = prepare(text);
  const rng = randomSource(42);
  const model = new Transformer(data.vocab,null,rng);
  const optimizer = tf.train.adam(0.003);
  const offsets = Array.from({length:8},(_,i) => Math.floor(i*(data.valid.length-CONFIG.context-1)/7));
  const validate = () => tf.tidy(() => model.loss(data.valid,offsets).dataSync()[0]);
  let best = validate(), bestStep = 0, weights = model.snapshot();
  const history = [{step:0,valid:best}];
  try {
    postMessage({type:"progress",step:0,steps,valid:best,trainTokens:data.train.length,validTokens:data.valid.length});
    let total = 0;
    for (let step=1; step<=steps; step++) {
      const batch = Array.from({length:4},() => Math.floor(rng()*(data.train.length-CONFIG.context)));
      const loss = tf.tidy(() => optimizer.minimize(() => model.loss(data.train,batch),true,Object.values(model.weights)).dataSync()[0]);
      if (!Number.isFinite(loss)) throw Error("Training diverged. Try another corpus.");
      total += loss;
      if (step%10 === 0) {
        const valid = validate();
        if (!Number.isFinite(valid)) throw Error("Validation loss became non-finite.");
        history.push({step,train:total/10,valid});
        if (valid < best || bestStep === 0) { best=valid; bestStep=step; weights=model.snapshot(); }
        postMessage({type:"progress",step,steps,train:total/10,valid});
        total = 0;
      }
    }
    const next = {format:FORMAT,config:CONFIG,vocab:data.vocab,weights,
      training:{steps,bestStep,validationLoss:best,trainTokens:data.train.length,validationTokens:data.valid.length,seed:42,history}};
    adopt(next);
  } finally { optimizer.dispose(); model.dispose(); }
}

function adopt(next) {
  const restored = restore(next);
  active?.dispose();
  active = restored;
  bundle = next;
  postMessage({type:"model",bundle});
}

self.onmessage = async ({data}) => {
  try {
    await ready;
    if (data.type === "train") await train(data);
    if (data.type === "load") adopt(JSON.parse(data.json));
    if (data.type === "generate") {
      if (!active) throw Error("Train or import a model first.");
      postMessage({type:"generated",text:active.generate(data.prompt,96,data.temperature)});
    }
  } catch (error) { postMessage({type:"error",message:error.message}); }
};
