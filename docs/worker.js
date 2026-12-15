importScripts("vendor/tf.min.js","settings.js","engine.js");
let active = null;
let bundle = null;
const ready = tf.setBackend("cpu").then(() => tf.ready());

async function train({text,settings}) {
  const options = checkedValues(TRAIN_KEYS,settings);
  const {steps,batchSize,learningRate,validationPercent,seed,context} = options;
  const config = {...checkedValues(ARCH_KEYS,options), expansion:CONFIG.expansion};
  const data = prepare(text,validationPercent,context);
  const rng = randomSource(seed);
  const model = new Transformer(data.vocab,null,rng,config);
  const optimizer = tf.train.adam(learningRate);
  const offsets = Array.from({length:8},(_,i) => Math.floor(i*(data.valid.length-context-1)/7));
  const validate = () => tf.tidy(() => model.loss(data.valid,offsets).dataSync()[0]);
  let best = validate(), bestStep = 0, weights = model.snapshot();
  const history = [{step:0,valid:best}];
  try {
    postMessage({type:"progress",step:0,steps,valid:best,trainTokens:data.train.length,validTokens:data.valid.length});
    let total = 0;
    for (let step=1; step<=steps; step++) {
      const batch = Array.from({length:batchSize},() => Math.floor(rng()*(data.train.length-context)));
      const loss = tf.tidy(() => optimizer.minimize(() => model.loss(data.train,batch),true,Object.values(model.weights)).dataSync()[0]);
      if (!Number.isFinite(loss)) throw Error("Training diverged. Try another corpus.");
      total += loss;
      if (step%10 === 0 || step === steps) {
        const trainLoss = total/(step-history.at(-1).step);
        const valid = validate();
        if (!Number.isFinite(valid)) throw Error("Validation loss became non-finite.");
        history.push({step,train:trainLoss,valid});
        if (valid < best || bestStep === 0) { best=valid; bestStep=step; weights=model.snapshot(); }
        postMessage({type:"progress",step,steps,train:trainLoss,valid});
        total = 0;
      }
    }
    const next = {format:FORMAT,config,vocab:data.vocab,weights,
      training:{...options,bestStep,validationLoss:best,trainTokens:data.train.length,validationTokens:data.valid.length,history}};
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
      const {temperature,count,topK} = checkedValues(GENERATION_KEYS,data.settings);
      postMessage({type:"generated",text:active.generate(data.prompt,count,temperature,Math.random,topK)});
    }
  } catch (error) { postMessage({type:"error",message:error.message}); }
};
