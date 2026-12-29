importScripts("vendor/tf.min.js","settings.js","engine.js");
let active = null;

async function scalar(tensor) {
  try { return (await tensor.data())[0]; }
  finally { tensor.dispose(); }
}

async function numbers(tensor) {
  try { return Array.from(await tensor.data()); }
  finally {tensor.dispose();}
}

function vectorNorm(items) {
  return tf.addN(Object.values(items).map(t=>t.square().sum())).sqrt();
}

function resources(model) {
  const {numBytes,numTensors,unreliable}=tf.memory();
  const parameters=Object.values(model.weights).reduce((n,t)=>n+t.size,0);
  return {tensorBytes:numBytes,tensors:numTensors,approximate:!!unreliable,weightBytes:parameters*4,parameters};
}

async function weightsOf(model) {
  return Object.fromEntries(await Promise.all(Object.entries(model.weights)
    .map(async ([name,t])=>[name,Array.from(await t.data())])));
}

async function captureAdam(optimizer) {
  const entries=await optimizer.getWeights();
  try {
    return await Promise.all(entries.map(async ({name,tensor})=>({
      name, values:Array.from(await tensor.data())
    })));
  } finally { entries[0].tensor.dispose(); }
}

async function restoreAdam(optimizer,slots,model,step) {
  const vars=Object.values(model.weights);
  const shapes=[[],...vars.map(t=>t.shape),...vars.map(t=>t.shape)];
  if (!Array.isArray(slots) || slots.length!==shapes.length || slots[0]?.values?.[0]!==step ||
      !shapes.every((shape,i)=>typeof slots[i]?.name==="string" &&
      Array.isArray(slots[i].values) && slots[i].values.length===shape.reduce((x,y)=>x*y,1)
      && slots[i].values.every(Number.isFinite))) throw Error("Invalid optimizer checkpoint.");
  const entries=slots.map(({name,values},i)=>({name,tensor:tf.tensor(values,shapes[i],i?"float32":"int32")}));
  try { await optimizer.setWeights(entries); }
  finally { entries.forEach(e=>e.tensor.dispose()); }
}

async function fingerprint(text) {
  if (!self.crypto?.subtle) return null;
  const bytes=new TextEncoder().encode(text.replace(/\r\n?/g,"\n"));
  return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes))).join(".");
}

async function train({text,settings,mode,kind,source,recovery,save}) {
  const options=checkedValues(TRAIN_KEYS,{...defaultsFor(TRAIN_KEYS),...(recovery?.options || settings)});
  const {steps,batchSize,learningRate,validationPercent,seed}=options;
  const digest=save || recovery ? await fingerprint(text) : null;
  if (recovery && (!digest || recovery.digest!==digest)) throw Error("Resume needs the original training text.");
  if (save && !digest) postMessage({type:"warning",message:"Recovery requires HTTPS or localhost."});
  if (recovery && (!recovery.latest || !Number.isInteger(recovery.random) ||
      !Number.isFinite(recovery.best) || !Number.isInteger(recovery.bestStep) ||
      !Array.isArray(recovery.history) || recovery.history.at(-1)?.step!==recovery.step ||
      !recovery.weights)) throw Error("Incomplete recovery checkpoint.");
  const initial=recovery?.latest || source;
  const prior=initial ? restore(initial) : null;
  const config=prior?.config || checkedValues([...ARCH_KEYS,...DESIGN_KEYS],options);
  if (!prior && kind==="mean") Object.assign(config,{kind,heads:1});
  const {context,width,layers}=config;
  Object.assign(options,config);
  Object.assign(config,checkedValues(DESIGN_KEYS,{...defaultsFor(DESIGN_KEYS),...config}));
  const data=prepare(text,validationPercent,context,mode,prior,options.merges);
  if (batchSize*context*(data.vocab.length+layers*(width*(6+config.expansion)+context*config.heads))>4000000)
    throw Error("Reduce batch size or context to fit the training memory budget.");
  const rng=randomSource(recovery?.random ?? seed);
  const model=prior || new Transformer(data.vocab,null,rng,config);
  model.merges=data.merges;
  const optimizer=tf.train.adam(learningRate);
  const offsets=Array.from({length:8},(_,i)=>Math.floor(i*(data.valid.length-context-1)/7));
  const validate=()=>numbers(tf.tidy(()=>model.loss(data.valid,offsets,true)));
  const bundle={format:STUDIO_FORMAT,config,vocab:data.vocab,merges:data.merges};
  const start=recovery?.step || 0;
  const end=start===steps ? Math.min(2000,start+steps) : steps;
  options.steps=end;
  if (end>2000 || !Number.isInteger(start) || start<0 || start>=end) throw Error("Run limit reached. Fine-tune to start another run.");
  try {
    if (recovery) await restoreAdam(optimizer,recovery.slots,model,start);
    const [baseline,baselineAccuracy]=await validate();
    let best=recovery?.best ?? Infinity, bestStep=recovery?.bestStep || 0, weights=recovery?.weights;
    const history=recovery?.history?.slice() || [{step:0,valid:baseline,accuracy:baselineAccuracy}];
    const unknown=data.train.reduce((n,id)=>n+(id===0),0);
    const started=performance.now();
    postMessage({type:"progress",step:start,steps:end,valid:baseline,backend:tf.getBackend(),unknown,accuracy:baselineAccuracy,...resources(model)});
    let total=0;
    for (let step=start+1;step<=end;step++) {
      const batch=Array.from({length:batchSize},()=>Math.floor(rng()*(data.train.length-context)));
      const evaluate=step%10===0 || step===end;
      const [loss,gradientNorm,weightNorm]=await numbers(tf.tidy(()=>{
        const {value,grads}=tf.variableGrads(()=>model.loss(data.train,batch,false,{dropout:options.dropout,rng}),Object.values(model.weights));
        optimizer.applyGradients(grads);
        return evaluate ? tf.stack([value,vectorNorm(grads),vectorNorm(model.weights)]) : value.reshape([1]);
      }));
      if (!Number.isFinite(loss)) throw Error("Training diverged. Try a lower learning rate.");
      total+=loss;
      if (evaluate) {
        const trainLoss=total/(step-history.at(-1).step);
        const [valid,accuracy]=await validate();
        if (!Number.isFinite(valid)) throw Error("Non-finite validation loss.");

        const checkpoint=save && digest && (step%50===0 || step===end || step===10);
        const current=valid<best || checkpoint ? await weightsOf(model) : null;
        if (valid<best) {best=valid;bestStep=step;weights=current;}
        const elapsed=performance.now()-started, updates=step-start;
        const rate=updates*1000/Math.max(1,elapsed);
        const work=batchSize*context;
        const row={step,train:trainLoss,valid,accuracy,bestStep,learningRate,gradientNorm,weightNorm,
          perplexity:Math.exp(valid),gap:valid-trainLoss,elapsed,updates,rate,msPerStep:elapsed/updates,
          tokensPerSecond:rate*work,tokens:step*work,passes:step*work/data.train.length,...resources(model)};
        history.push(row);
        postMessage({type:"progress",steps:end,...row});
        if (checkpoint) postMessage({type:"checkpoint",state:{step,options,digest,random:rng.state(),
          latest:{...bundle,weights:current},slots:await captureAdam(optimizer),best,bestStep,weights,history}});
        total=0;
      }
    }
    return {...bundle,weights,training:{...options,bestStep,validationLoss:best,unknown,
      trainTokens:data.train.length,validationTokens:data.valid.length,history}};
  } finally {optimizer.dispose();model.dispose();}
}

async function run(data) {
  if (data.gpu && self.navigator?.gpu) {
    try {
      importScripts("https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgpu@4.22.0/dist/tf-backend-webgpu.min.js");
      if (await tf.setBackend("webgpu")) return await train(data);
    } catch (err) {
      postMessage({type:"warning",message:"GPU attempt stopped. Restarting on CPU. "+err.message});
    } finally {await tf.setBackend("cpu");}
  }
  if (data.gpu) postMessage({type:"fallback"});
  return train(data);
}

self.onmessage=async ({data})=>{
  try {
    await tf.setBackend("cpu");
    if (data.type==="train" || data.type==="load") {
      const bundle=data.type==="train" ? await run(data) : restoreBundle(data.json);
      const restored=restore(bundle);
      active?.dispose(); active=restored;
      let comparison;
      if (data.type==="train") {
        const start=data.recovery?.latest || data.source;
        const before=start ? restore(start) : new Transformer(bundle.vocab,null,randomSource(data.settings.seed),bundle.config);
        before.merges=active.merges;
        const prompt=bundle.vocab[0];
        try {
          comparison={prompt,before:before.generate(prompt,16,0),after:active.generate(prompt,16,0)};
        } finally {before.dispose();}
      }
      postMessage({type:"model",bundle,comparison,resources:resources(active)});
    }
    if (data.type==="inspect") {
      const view=active.inspect(data.prompt,data.layer,data.head);
      const top=view.probabilities.map((p,i)=>({token:active.vocab[i],p})).sort((a,b)=>b.p-a.p).slice(0,6);
      delete view.probabilities;
      postMessage({type:"inspection",view,top});
    }
    if (data.type==="generate") {
      if (!active) throw Error("Train or import a model first.");
      const {temperature,count,topK}=checkedValues(GENERATION_KEYS,data.settings);
      let last=0;
      const stream=({index,result,token,probability})=>{
        if (index!==count && index!==1 && performance.now()-last<80) return;
        last=performance.now();
        postMessage({type:"token",index,text:result,token,probability});
      };
      const text=active.generate(data.prompt,count,temperature,Math.random,topK,stream);
      postMessage({type:"generated",text});
    }
  } catch (error) {postMessage({type:"error",message:error.message});}
};
function restoreBundle(json) {return JSON.parse(json);}
