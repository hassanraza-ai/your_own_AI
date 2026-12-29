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
  const packed=resources(model).parameters>=1000000;
  return Object.fromEntries(await Promise.all(Object.entries(model.weights)
    .map(async ([name,t])=>[name,packed?packFloats(await t.data()):Array.from(await t.data())])));
}

async function captureSlots(optimizer) {
  const entries=await optimizer.getWeights();
  try {
    return await Promise.all(entries.map(async ({name,tensor})=>({
      name, values:tensor.size>32768 ? new Float32Array(await tensor.data()) : Array.from(await tensor.data())
    })));
  } finally { entries[0].tensor.dispose(); }
}

async function restoreSlots(optimizer,slots,model,step,kind) {
  const vars=model.trainable;
  const shapes=kind===2 ? [[]] : [[],...vars.map(t=>t.shape),...vars.map(t=>t.shape)];
  if (!Array.isArray(slots) || slots.length!==shapes.length || slots[0]?.values?.[0]!==step ||
      !shapes.every((shape,i)=>typeof slots[i]?.name==="string" &&
      (Array.isArray(slots[i].values)||slots[i].values instanceof Float32Array) && slots[i].values.length===shape.reduce((x,y)=>x*y,1)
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

let controls={paused:false,stop:false,save:false};
const waitForControl=ms=>typeof setTimeout==="undefined" ? Promise.resolve() : new Promise(resolve=>setTimeout(resolve,ms));

function scheduledRate(o,step,end) {
  if (step<=o.warmup) return o.learningRate*step/o.warmup;
  const t=(step-o.warmup)/Math.max(1,end-o.warmup);
  const factor=o.schedule===1?1-t:o.schedule===2?(1+Math.cos(Math.PI*t))/2:1;
  return o.learningRate*(0.1+0.9*factor);
}

function updateWeights(model,data,rng,o,optimizer,rate,measure) {
  if (o.optimizer===2) optimizer.setLearningRate(rate);
  else optimizer.learningRate=rate;
  const variables=model.trainable;
  // Release each microbatch tape before constructing the next one.
  return tf.tidy(()=>{
    let sum=null,total=null;
    for (let micro=0;micro<o.accumulation;micro++) {
      const batch=Array.from({length:o.batchSize},()=>Math.floor(rng()*(data.train.length-o.context)));
      const {value,grads}=tf.variableGrads(()=>model.loss(data.train,batch,false,{dropout:o.dropout,rng}),variables);
      total=total ? total.add(value) : value;
      if (!sum) sum=grads;
      else for (const name in grads) {
        const previous=sum[name];
        sum[name]=previous.add(grads[name]);
        previous.dispose(); grads[name].dispose();
      }
    }
    for (const variable of variables) {
      let g=sum[variable.name].div(o.accumulation);
      if (o.decay && o.optimizer!==1) g=g.add(variable.mul(o.decay));
      sum[variable.name]=g;
    }
    const norm=measure || o.clip ? vectorNorm(sum) : null;
    if (o.clip) {
      const scale=tf.minimum(1,tf.scalar(o.clip).div(norm.add(1e-12)));
      for (const name in sum) sum[name]=sum[name].mul(scale);
    }
    if (o.optimizer===1 && o.decay) {
      for (const v of variables) v.assign(v.mul(1-rate*o.decay));
    }
    optimizer.applyGradients(sum);
    const loss=total.div(o.accumulation);
    return measure ? tf.stack([loss,norm,vectorNorm(model.weights)]) : loss.reshape([1]);
  });
}

// Scan once for vocabulary, deterministic byte ranges and a recovery fingerprint.
// Keep only the current character block and a bounded validation prefix resident.
async function prepareStream(file,options,source,blockBytes=262144) {
  if (!file || file.size<512 || file.size>512*1024*1024) throw Error("Stream a UTF-8 file of 512 bytes to 512 MiB.");
  if (source?.merges?.length) throw Error("Stream training requires a character checkpoint.");
  const decode=bytes=>new TextDecoder("utf-8",{fatal:true,ignoreBOM:true}).decode(bytes).replace(/\r\n?/g,"\n");
  async function boundary(n) {
    if (n>=file.size) return file.size;
    const bytes=new Uint8Array(await file.slice(n,n+5).arrayBuffer());
    let i=0;
    while ((bytes[i]&192)===128 && i<3) i++;
    if (bytes[i]===10) i++;
    return n+i;
  }
  const split=await boundary(Math.floor(file.size*(100-options.validationPercent)/100));
  const symbols=new Set(source?.vocab||[]), ranges=[],digests=[];
  let length=0,total=0,unknown=0,validation="";
  for (const [a,b,holdout] of [[0,split,false],[split,file.size,true]]) {
    for (let left=a;left<b;) {
      const right=b-left<=blockBytes+Math.max(4*options.context+8,blockBytes/4)?b:
        Math.min(b,await boundary(left+blockBytes));
      const bytes=await file.slice(left,right).arrayBuffer();
      if (self.crypto?.subtle) digests.push(Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes))).join("."));
      const part=decode(bytes);
      if (part.includes("\0")) throw Error("Stream a plain UTF-8 file.");
      if (holdout && !validation) validation=part;
      let count=0;
      for (const ch of part) {
        count++;total++;
        if (!holdout) {
          if (!source) symbols.add(ch);
          else if (!symbols.has(ch)) unknown++;
          if (symbols.size>VOCAB_LIMIT) throw Error("Stream has more than 8,192 training symbols.");
        }
      }
      if (!holdout) {ranges.push([left,right]);length+=count;}
      left=right;
      if (ranges.length%8===1 || left===b) postMessage({type:"scan",fraction:left/file.size});
    }
  }
  if (total<512 || length<=options.context || symbols.size<2 || length===unknown)
    throw Error("The stream needs more training text or a matching vocabulary.");
  const vocab=[...symbols],valid=encode(validation,vocab);
  if (valid.length<=options.context) throw Error("Validation prefix is too short. Increase the validation share.");
  let current=-1;
  const data={vocab,merges:[],valid,length,unknown,blocks:ranges.length,
    digest:digests.length?await fingerprint("stream/"+split+"/"+digests.join("/")):null,
    async select(step,end) {
      const index=Math.min(ranges.length-1,Math.floor((step-1)*ranges.length/end));
      if (index===current) return;
      const [a,b]=ranges[index];
      data.train=encode(decode(await file.slice(a,b).arrayBuffer()),vocab);
      if (data.train.length<=options.context) throw Error("Chunk too short for the chosen context.");
      current=index;
    }};
  return data;
}

async function train({text,file,settings,mode,kind,source,recovery,save,benchmark=false,tuning="full"}) {
  const options=checkedValues(TRAIN_KEYS,{...defaultsFor(TRAIN_KEYS),...(recovery?.options || settings)});
  const {batchSize,validationPercent,seed}=options;
  const initial=recovery?.latest || source;
  if (file && !initial && mode==="bpe") throw Error("Choose Characters to stream a file.");
  if (file && initial?.config) {
    checkedValues(ARCH_KEYS,initial.config);
    if (!Array.isArray(initial.vocab)) throw Error("Invalid stream checkpoint.");
  }
  const stream=file ? await prepareStream(file,{...options,context:initial?.config.context||options.context},initial) : null;
  const digest=benchmark ? null : stream ? stream.digest : await fingerprint(text);
  if (recovery && (!digest || recovery.digest!==digest)) throw Error("Resume needs the original training text.");
  if (save && !digest) postMessage({type:"warning",message:"Recovery requires HTTPS or localhost."});
  if (recovery && (!recovery.latest || !Number.isInteger(recovery.random) ||
      !Number.isFinite(recovery.best) || !Number.isInteger(recovery.bestStep) ||
      !Array.isArray(recovery.history) || recovery.history.at(-1)?.step!==recovery.step ||
      !recovery.weights)) throw Error("Incomplete recovery checkpoint.");
  const strategy=recovery ? recovery.strategy ?? "full" : source ? tuning : "full";
  if (!["full","last","head"].includes(strategy)) throw Error("Unknown tuning strategy.");
  const prior=initial ? restore(initial,batchSize) : null;
  const config=prior?.config || checkedValues([...ARCH_KEYS,...DESIGN_KEYS],options);
  if (!prior && kind==="mean") Object.assign(config,{kind,heads:1});
  const {context,width,layers}=config;
  Object.assign(config,checkedValues(DESIGN_KEYS,{...defaultsFor(DESIGN_KEYS),...config}));
  Object.assign(options,config);
  let data;
  try {
    data=stream || prepare(text,validationPercent,context,mode,prior,options.merges);
  } catch (error) {
    prior?.dispose();
    throw error;
  }
  const totalTokens=stream?.length ?? data.train.length;
  checkBudget(config,data.vocab.length,batchSize);
  const rng=randomSource(recovery?.random ?? seed);
  const model=prior || new Transformer(data.vocab,null,rng,config);
  model.merges=data.merges;
  const lastBlock=String(layers-1);
  model.trainable=Object.entries(model.weights).filter(([name])=>
    strategy==="full" || ["gain","bias","readout"].includes(name) ||
    (strategy==="last" && name.match(/^\d+/)?.[0]===lastBlock)).map(([,v])=>v);
  const trainable=model.trainable.reduce((n,t)=>n+t.size,0);
  const optimizer=[tf.train.adam,tf.train.adam,tf.train.sgd,tf.train.rmsprop][options.optimizer](options.learningRate);
  const offsets=Array.from({length:8},(_,i)=>Math.floor(i*(data.valid.length-context-1)/7));
  const validate=async()=>{
    // Large logits and quadratic masks can dwarf training memory during validation.
    const chunk=checkBudget(config,data.vocab.length,1).trainingBytes>12*1048576 || context>=256 ? 1 : 8;
    let loss=0,accuracy=0;
    for (let i=0;i<8;i+=chunk) {
      const [l,a]=await numbers(tf.tidy(()=>model.loss(data.valid,offsets.slice(i,i+chunk),true)));
      loss+=l*chunk/8; accuracy+=a*chunk/8;
    }
    return [loss,accuracy];
  };
  const bundle={format:STUDIO_FORMAT,config,vocab:data.vocab,merges:data.merges};
  const work=batchSize*context*options.accumulation;
  const start=recovery?.step || 0;
  const steps=!recovery && options.epochs ? Math.min(2000,Math.max(10,Math.ceil(options.epochs*totalTokens/work))) : options.steps;
  const end=benchmark ? 5 : start===steps ? Math.min(2000,start+steps) : steps;
  options.steps=end;
  try {
    if (!Number.isInteger(start) || start<0 || start>=end) throw Error("Run limit reached. Fine-tune to start another run.");
    if (recovery) await restoreSlots(optimizer,recovery.slots,model,start,options.optimizer);
    const [baseline,baselineAccuracy]=await validate();
    let best=recovery?.best ?? Infinity, bestStep=recovery?.bestStep || 0, weights=recovery?.weights;
    const history=recovery?.history?.slice() || [{step:0,valid:baseline,accuracy:baselineAccuracy}];
    const unknown=stream?.unknown ?? data.train.reduce((n,id)=>n+(id===0),0);
    const started=performance.now();
    postMessage({type:"progress",step:start,steps:end,valid:baseline,backend:tf.getBackend(),unknown,trainable,totalTokens,strategy,accuracy:baselineAccuracy,...resources(model)});
    let pendingLoss=null,pendingSteps=0;
    let total=0,pausedMs=0,stale=recovery?.stale||0,reason="complete";
    const elapsedMs=()=>performance.now()-started-pausedMs;
    const delay=[40,4,0,options.idle][options.workload];
    let lastYield=performance.now();
    for (let step=start+1;step<=end;step++) {
      if (delay || performance.now()-lastYield>40) {
        await waitForControl(delay);
        lastYield=performance.now();
      }
      if (stream) await stream.select(step,end);
      const timeLimit=options.seconds && elapsedMs()>=options.seconds*1000;
      const automatic=save && (step%options.saveEvery===0 || step===10);
      const evaluate=step%options.evaluateEvery===0 || step===end || automatic ||
        controls.paused || controls.stop || controls.save || timeLimit;
      const learningRate=scheduledRate(options,step,benchmark?steps:end);
      let packet=updateWeights(model,data,rng,options,optimizer,learningRate,evaluate);
      // Accumulate scalar losses on the GPU between evaluations to avoid per-step sync.
      if (tf.getBackend()==="webgpu" && !evaluate && pendingSteps<7) {
        const last=pendingLoss;
        pendingLoss=last ? last.add(packet) : packet;
        if (last) {last.dispose();packet.dispose();}
        pendingSteps++;
        continue;
      }
      if (pendingLoss) {
        const original=packet;
        packet=tf.tidy(()=>evaluate ? original.add(tf.concat([pendingLoss,tf.zeros([2])])) : original.add(pendingLoss));
        original.dispose();pendingLoss.dispose();pendingLoss=null;pendingSteps=0;
      }
      const [loss,gradientNorm,weightNorm]=await numbers(packet);
      if (!Number.isFinite(loss)) throw Error("Training diverged. Try a lower learning rate.");
      total+=loss;
      if (evaluate) {
        const trainLoss=total/(step-history.at(-1).step);
        const [valid,accuracy]=await validate();
        if (!Number.isFinite(valid)) throw Error("Non-finite validation loss.");

        stale=valid<best ? 0 : stale+1;
        if (controls.stop) reason="stopped";
        else if (timeLimit) reason="time limit";
        else if (options.patience && stale>=options.patience) reason="early stop";
        const done=step===end || reason!=="complete";
        const checkpoint=digest && (controls.save || (save && (automatic || done || controls.paused)));
        const current=valid<best || checkpoint ? await weightsOf(model) : null;
        if (valid<best) {best=valid;bestStep=step;weights=current;}
        const elapsed=elapsedMs(), updates=step-start;
        const rate=updates*1000/Math.max(1,elapsed);
        const row={step,train:trainLoss,valid,accuracy,bestStep,learningRate,gradientNorm,weightNorm,
          perplexity:Math.exp(valid),gap:valid-trainLoss,elapsed,updates,rate,msPerStep:elapsed/updates,
          tokensPerSecond:rate*work,tokens:step*work,passes:step*work/totalTokens,...resources(model)};
        history.push(row);
        postMessage({type:"progress",steps:end,...row});
        const checkpointNow=async()=>{
          controls.save=false;
          if (!digest) return postMessage({type:"warning",message:"Recovery requires HTTPS or localhost."});
          postMessage({type:"checkpoint",state:{step,options,strategy,digest,random:rng.state(),stale,
            latest:{...bundle,weights:current || await weightsOf(model)},slots:await captureSlots(optimizer),best,bestStep,weights,history}});
        };
        if (checkpoint || controls.save) await checkpointNow();
        total=0;
        if (done) break;
        if (controls.paused) {
          const pauseAt=performance.now();
          postMessage({type:"paused",step});
          while (controls.paused && !controls.stop) {
            if (controls.save) await checkpointNow();
            await waitForControl(50);
          }
          pausedMs+=performance.now()-pauseAt;
          if (controls.stop) {reason="stopped"; if (save) await checkpointNow();break;}
          postMessage({type:"continued"});
        }
      }
    }
    return {...bundle,weights,training:{...options,reason,strategy,trainable,backend:tf.getBackend(),datasetId:digest,target:steps,bestStep,validationLoss:best,unknown,
      streamBlocks:stream?.blocks||0,trainTokens:totalTokens,validationTokens:data.valid.length,history}};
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
  if (data.type==="control") {
    if (data.action==="pause") controls.paused=true;
    if (data.action==="continue") controls.paused=false;
    if (data.action==="save") controls.save=true;
    if (data.action==="stop") controls.stop=true;
    return;
  }
  try {
    await tf.setBackend("cpu");
    if (data.type==="train" || data.type==="load") {
      controls={paused:false,stop:false,save:false};
      const bundle=data.type==="train" ? await run(data)
        : data.asset==="query10m" ? await loadQuery10M() : restoreBundle(data.json);
      if (data.benchmark) return postMessage({type:"benchmark",target:bundle.training.target,rate:bundle.training.history.at(-1).rate,backend:tf.getBackend(),device:bundle.training.backend});
      // Keep the comparison fingerprint in the local run record only.
      let datasetId;
      if (data.type==="train") {
        datasetId=bundle.training.datasetId;
        delete bundle.training.datasetId;
      }
      const restored=restore(bundle);
      active?.dispose(); active=restored;
      let comparison;
      // Avoid allocating a second large model solely for a preview.
      if (data.type==="train" && resources(active).parameters<1000000 && active.config.context<512) {
        const start=data.recovery?.latest || data.source;
        const before=start ? restore(start) : new Transformer(bundle.vocab,null,randomSource(data.settings.seed),bundle.config);
        before.merges=active.merges;
        const prompt=bundle.vocab[0];
        try {
          comparison={prompt,before:before.generate(prompt,16,0),after:active.generate(prompt,16,0)};
        } finally {before.dispose();}
      }
      postMessage({type:"model",bundle,comparison,datasetId,resources:resources(active)});
    }
    if (data.type==="inspect") {
      const view=active.inspect(data.prompt,data.layer,data.head);
      const top=view.probabilities.map((p,i)=>({token:active.vocab[i],p})).sort((a,b)=>b.p-a.p).slice(0,6);
      delete view.probabilities;
      postMessage({type:"inspection",view,top});
    }
    if (data.type==="ground") {
      if (!active) throw Error("Load a model first.");
      const {question,evidence}=data;
      const encodeText=text=>Array.from(encode(text,active.vocab,active.merges));
      const all=encodeText(question+"\n"+evidence+"\n");
      const send=extra=>postMessage({type:"draft",question,evidence,...extra});
      if (all.length>active.config.context)
        return send({warning:"This question and evidence need "+all.length+" tokens. The loaded context is "+active.config.context+". Use a longer-context model or the extract."});
      if (all.filter(id=>!id).length>all.length*0.1)
        return send({warning:"Too many unknown symbols for this model. Use the extract or a compatible vocabulary."});
      const prefix=question+"\n"+evidence+"\n";
      const text=active.generate(prefix,48,0,Math.random,0,null,{stops:["\n"]}).slice(prefix.length);
      send(text.trim()?{text}:{warning:"No draft generated. Use the extract."});
    }
    if (data.type==="generate") {
      if (!active) throw Error("Train or import a model first.");
      const options=checkedValues(GENERATION_KEYS,{...defaultsFor(Object.keys(SAMPLING)),...data.settings});
      const {temperature,count,topK}=options;
      const stops=data.stops ?? [];
      if (!Array.isArray(stops) || stops.length>8 || stops.some(s=>typeof s!=="string" || s.length<1 || s.length>64))
        throw Error("Use up to eight stop strings of 1–64 characters each.");
      options.stops=stops;
      let last=0;
      const stream=({index,result,token,probability,chance})=>{
        if (index!==count && index!==1 && performance.now()-last<80) return;
        last=performance.now();
        postMessage({type:"token",index,text:result,token,probability,chance});
      };
      const text=active.generate(data.prompt,count,temperature,Math.random,topK,stream,options);
      postMessage({type:"generated",text});
    }
  } catch (error) {postMessage({type:"error",message:error.message});}
};
function restoreBundle(json) {return JSON.parse(json);}

// Optional example. Decode int8 weights once to the portable Studio v4 format.
async function loadQuery10M() {
  const folder="models/query-10m/";
  const read=async path=>{
    const response=await fetch(folder+path);
    if (!response.ok) throw Error("Query 10M download failed. Check the connection and retry.");
    return response;
  };
  const {model,tensors,sha256}=await (await read("model.json")).json();
  const fail=()=>{throw Error("Incomplete or damaged Query 10M checkpoint. Reload and try again.");};
  if (!model || model.format!==STUDIO_FORMAT || !Array.isArray(tensors) || tensors.length!==69 ||
      !model.config || !Array.isArray(model.vocab) || typeof sha256!=="string" ||
      modelCost(model.config,model.vocab.length).parameters!==10000000) fail();
  const bytes=new Int8Array(10000000),total=14;
  for (let i=0;i<total;i++) {
    const payload=await (await read("part-"+i+".txt")).text();
    const raw=atob(payload.trim());
    const start=i*750000;
    if (raw.length!==Math.min(bytes.length-start,750000)) fail();
    for (let j=0;j<raw.length;j++) bytes[start+j]=raw.charCodeAt(j);
    postMessage({type:"queryProgress",loaded:i+1,total});
  }
  if (self.crypto?.subtle) {
    const hash=await self.crypto.subtle.digest("SHA-256",bytes);
    const hex=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,"0")).join("");
    if (hex!==sha256) fail();
  }
  model.weights=Object.create(null);
  let offset=0;
  for (const [name,count,scale] of tensors) {
    if (typeof name!=="string" || model.weights[name] || !Number.isInteger(count) ||
        count<1 || count>bytes.length-offset || !(scale>0) || !Number.isFinite(scale)) fail();
    const values=new Float32Array(count);
    for (let i=0;i<count;i++) values[i]=bytes[offset+i]*scale;
    model.weights[name]=packFloats(values);
    offset+=count;
  }
  if (offset!==bytes.length) fail();
  return model;
}
