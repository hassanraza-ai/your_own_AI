"use strict";
const el = id => document.getElementById(id);
const originalStory = `The night train stopped at the river. From the last carriage, Mara could see a line of lanterns moving along the bank. Each light belonged to a boat, and each boat carried a letter for someone in the city.
At first light she walked down to the landing. A ferryman in a green coat was tying his rope to a post. "Do you have a letter for me?" she asked. He looked at the river before he answered.
"The river carries what we give it," he said. "Take a lamp and wait."
All morning the boats came in. A baker received a map. A teacher received a leaf folded in paper. A child received a blue stone still cold from the water. When the last boat reached the landing, Mara found a letter in her own handwriting.
She sat on the steps with the lamp beside her. Above the river the night train crossed the bridge, its windows bright against the trees. She opened the letter and began to read.\n`;
// Two repeated lines give the small character model many examples of each transition.
const sample = "The night train stops at the river.\nA red boat waits by the bridge.\n".repeat(24);
const samplePrompt = "The night train ";
let modelWorker, job, model, busy = false, points = [], noticeTimer;
function addFields(container, keys) {
  for (const key of keys) {
    const definition = FIELDS[key];
    const group = document.createElement("div");
    const label = document.createElement("label");
    label.htmlFor = key;
    label.textContent = definition.label;
    const field = document.createElement(definition.choices ? "select" : "input");
    field.id = key;
    if (definition.choices) {
      for (const value of definition.choices) field.add(new Option(definition.names?.[value] ?? value,value));
    } else {
      field.type = "number";
      field.required = true;
      field.min = definition.min;
      field.max = definition.max;
      field.step = definition.decimal ? "any" : "1";
    }
    field.value = definition.default;
    const hint=document.createElement("small");
    hint.id=key+"Hint"; hint.textContent=definition.hint || fieldTips[key];
    field.setAttribute("aria-describedby",hint.id);
    group.append(label,field,hint);
    el(container).append(group);
  }
}
function readValues(keys) {
  return Object.fromEntries(keys.map(key => [key,el(key).value === "" ? NaN : Number(el(key).value)]));
}
let baseVocabulary=0;
function previewCost(values) {
  const mean=el("kind").value==="mean";
  const subwords=el("tokenizer").value==="bpe";
  const vocab=Math.min(VOCAB_LIMIT,baseVocabulary+(subwords?values.merges:0));
  const preview=el("modelCost"),flow=el("designFlow");
  flow.textContent=(subwords?"BPE":"Characters")+" → "+values.width+" features → "+values.layers+" × "+
    (mean?"mean":values.heads+" heads")+" → "+values.width*values.expansion+" hidden → "+vocab+" outputs";
  if (!Number.isFinite(vocab)) {preview.textContent="Check the BPE budget.";return;}
  if (typeof streamFile!=="undefined" && streamFile) {preview.textContent="The worker checks stream vocabulary and cost before training.";return;}
  if (!baseVocabulary) {preview.textContent="Add training text to estimate the cost.";return;}
  if (baseVocabulary>VOCAB_LIMIT) {preview.textContent="Too many symbols. Limit the training vocabulary to 8,192.";return;}
  try {checkBudget({...values,kind:mean?"mean":"attention"},vocab,values.batchSize);}
  catch (err) {preview.textContent=err.message+" Estimate uses the full alphabet.";return;}
  const c=modelCost(values,vocab,mean);
  const mib=n=>(n/1048576).toFixed(2)+" MiB";
  const large=c.trainingBytes>128*1048576 || c.trainingBytes>(navigator.deviceMemory||8)*1073741824*0.1;
  preview.textContent="≈ "+c.parameters.toLocaleString()+" parameters · "+mib(c.weightBytes)+" weights · "+
    mib(c.trainingBytes)+" training estimate · "+(c.macs/1e6).toFixed(2)+"M forward multiply-adds per update. "+
    (large?"Large allocation. Try a smaller context or batch. ":"")+"Uses the full text alphabet and BPE budget. Actual vocabulary and memory vary.";
}
function updatePlan() {
  const values = readValues(TRAIN_KEYS);
  const match = Object.keys(PRESETS).find(id => {
    const preset = presetValues(id);
    return TRAIN_KEYS.every(key => values[key] === preset[key]);
  });
  el("preset").value = match || "custom";
  el("presetHint").textContent = match ? PRESETS[match].hint : "Custom settings. Choose a template to restore its defaults.";
  el("planTitle").textContent = match ? PRESETS[match].name : "Custom setup";
  previewCost(values);
  el("planSteps").textContent=values.epochs ? values.epochs+" corpus equivalents" : el("steps").value || "—";
  el("planLayers").textContent = values.layers + " / " + (el("kind").value==="mean"?"mean":values.heads);
  el("planContext").textContent = values.context + " tokens";
  el("planSplit").textContent = el("validationPercent").value ? values.validationPercent + "%" : "—";
}
function initSettings() {
  addFields("optimizerFields",OPTIMIZER_KEYS);
  addFields("architectureFields",[...ARCH_KEYS,...DESIGN_KEYS]);
  addFields("samplingFields",GENERATION_KEYS);
  for (const [id,preset] of Object.entries(PRESETS)) el("preset").add(new Option(preset.name,id));
  const custom = new Option("Custom setup","custom");
  custom.disabled = true;
  el("preset").add(custom);
  el("preset").onchange = () => {
    if (el("preset").value==="lite") {
      el("backend").value="cpu";el("tokenizer").value="char";el("kind").value="attention";el("heads").disabled=false;
    }
    for (const [key,value] of Object.entries(presetValues(el("preset").value))) el(key).value = value;
    updatePlan();
  };
  el("liteSetup").onclick=()=>{el("preset").value="lite";el("preset").onchange();};
  el("advanced").addEventListener("input",updatePlan);
  updatePlan();
}
function validatedControls(keys) {
  for (const key of keys) {
    if (!el(key).validity.valid) {
      if (TRAIN_KEYS.includes(key)) el("advanced").open = true;
      el(key).reportValidity();
      return null;
    }
  }
  return checkedValues(keys,readValues(keys));
}
function notice(message) {
  clearTimeout(noticeTimer);
  el("notice").textContent = message;
  el("notice").hidden = false;
  noticeTimer = setTimeout(() => { el("notice").hidden = true; },10000);
}
function controls() {
  el("streamFile").disabled=el("clearStream").disabled=busy;
  for (const id of ["open","file","train","settingsPanel","samplingFields","corpus","example"]) el(id).disabled = busy;
  for (const id of ["loadItem","runTask","taskDataset","taskModel","taskPrompt","queryRun","queryInput","queryExamples","routing","tuning","dialogue","patterns","story","clean","reset","chat"]) el(id).disabled=busy;
  el("head").disabled=busy || model?.config.kind==="mean";
  el("tune").disabled=el("saveModel").disabled=!model || busy;
  el("send").disabled=!modelWorker || busy;
  el("prompt").disabled=busy;
  el("inspect").disabled=!modelWorker || busy;
  el("generate").disabled = !modelWorker || busy;
  el("download").disabled = !model;
  el("benchmark").disabled=busy;
  el("cancel").hidden = !job;
  el("queryCancel").hidden=!job?.queryDownload;
  el("queryRun").textContent=modelWorker?.queryLoaded ? "Run Query 10M" : "Load & run Query 10M";
  if (!job) el("runActions").hidden=true;
}
function draw() {
  const ctx = el("chart").getContext("2d");
  const {width:w,height:h} = ctx.canvas;
  ctx.clearRect(0,0,w,h);
  ctx.strokeStyle = "#dde5da";
  for (let y=10; y<h; y+=40) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(w,y); ctx.stroke(); }
  if (points.length < 2) return;
  const values=points.flatMap(p=>[p.valid,p.train]).filter(Number.isFinite);
  const min=Math.min(...values),range=Math.max(...values)-min||1;
  const first=points[0].step,span=points.at(-1).step-first || 1;
  for (const [key,color] of [["train","#d77c36"],["valid","#54985d"]]) {
    ctx.strokeStyle=color;ctx.lineWidth=3;ctx.beginPath();
    points.filter(p=>Number.isFinite(p[key])).forEach((p,i)=>{
      const x=(p.step-first)/span*(w-4)+2,y=h-8-(p[key]-min)/range*(h-16);
      if (i) ctx.lineTo(x,y);else ctx.moveTo(x,y);
    });
    ctx.stroke();
  }
  ctx.lineWidth=1;
}
function cleanJob() {
  globalThis.finishLive?.();
  if (job?.queryDownload) el("queryState").textContent="Download stopped. Check your connection and retry.";
  job?.terminate(); job = undefined; busy=false; controls();
}
function failure(message) {
  if (modelWorker?.queryPrompt) {modelWorker.queryPrompt=null;el("queryState").textContent=message;}
  chatPrefix="";
  cleanJob(); el("status").textContent=model ? "Previous model ready" : "Stopped"; notice(message);
}
function start(data) {
  if (busy) return;
  const worker = new Worker("worker.js");
  globalThis.studioMeter?.reset();
  el("runActions").hidden=data.type!=="train" || data.tutorial;
  el("pauseRun").textContent="Pause";
  el("pauseRun").disabled=false;
  worker.queryDownload=data.asset==="query10m";
  job = worker; busy = true; controls();
  el("notice").hidden=true;
  el("status").textContent=data.type === "load" ? "Reading model…" : "Preparing dataset…";
  el("coach").textContent="";el("eta").textContent=""; el("runtime").textContent="";
  points=[]; draw(); el("bar").value=0; el("progressText").textContent="0 steps";
  el("loss").textContent=el("val").textContent="—";
  worker.onerror = event => failure(event.message || "The training worker could not start.");
  worker.onmessage = ({data:m}) => {
    globalThis.studioMeter?.update(m,data);
    if (m.type==="queryProgress") {
      const label="Loading Query 10M · "+m.loaded+" / "+m.total+" parts";
      el("queryState").textContent=el("status").textContent=label;
    }
    if (m.type==="scan") el("status").textContent="Scanning file · "+Math.round(m.fraction*100)+"%";
    if (m.type === "error") return failure(m.message);
    if (m.type==="paused" || m.type==="continued") {
      const paused=m.type==="paused";
      el("pauseRun").disabled=false;
      el("pauseRun").textContent=paused?"Continue":"Pause";
      el("status").textContent=paused?"Paused":"Training";
    }
    if (m.type==="warning") notice(m.message);
    if (m.type==="fallback") {points=[]; notice("WebGPU unavailable. Using CPU.");}
    if (m.type==="checkpoint") {
      localRecord("put","latest",m.state).then(()=>{
        el("recoveryInfo").textContent="Saved step "+m.state.step+". Resume with the original text.";
      }).catch(()=>notice("Recovery failed. Download the model when training finishes."));
    }
    if (m.type === "progress") {
      if (m.backend) {
        el("runtime").textContent=m.backend.toUpperCase()+" · "+m.unknown+" unknown training tokens";
        el("runtime").textContent+=" · "+m.trainable.toLocaleString()+" / "+m.parameters.toLocaleString()+" trainable";
        if (m.unknown) notice((100*m.unknown/m.totalTokens).toFixed(1)+"% unknown training tokens. Start a new model to learn new symbols.");
      }
      if (m.elapsed>0) {
        const rate=m.updates*1000/m.elapsed;
        el("eta").textContent=Math.round(m.elapsed/1000)+"s elapsed · "+rate.toFixed(1)+" steps/s · ~"+Math.ceil((m.steps-m.step)/rate)+"s left";
      }
      el("status").textContent="Training";
      el("progressText").textContent=m.step+" / "+m.steps+" steps";
      el("bar").value=100*m.step/m.steps;
      if (m.train !== undefined) el("loss").textContent=m.train.toFixed(3);
      el("val").textContent=m.valid.toFixed(3);
      points.push(m); draw();
    }
    if (m.type === "model") {
      if (worker.queryDownload) {
        worker.queryLoaded=true;
        el("queryState").textContent="Loaded. Edit your request above to try another query without downloading again.";
      } else if (modelWorker?.queryLoaded) {
        el("queryState").textContent="Query 10M is available to load again.";
      }
      modelWorker?.terminate();
      modelWorker=worker; model=m.bundle; job=undefined; busy=false; controls();
      const reason=model.training?.reason;
      el("status").textContent=data.type==="load" ? "Imported model ready" : reason && reason!=="complete" ? "Model ready · "+reason : "Model ready";
      resetConversation(); buildNetwork();
      if (data.tutorial) lesson(2,"2 / 3 · Training finished. Start with “red ” and predict 24 tokens at temperature zero.","Generate a sample →");
      else if (tutorial) lesson(0,"A new model is active. Start again to try the guided experiment.","Restart tutorial →");
      el("compare").hidden=!m.comparison;
      if (m.comparison) {
        el("compared").textContent="16 greedy tokens from "+JSON.stringify(m.comparison.prompt)+" · best step "+model.training.bestStep;
        el("before").textContent=m.comparison.before;
        el("after").textContent=m.comparison.after;
      }
      const meta=model.training;
      if (data.type==="train" && meta?.history) {
        points=meta.history;draw();
        if (meta.reason!=="complete") el("eta").textContent="Finished at step "+meta.history.at(-1).step+" of "+meta.steps;
      }
      const {context,layers,heads,width}=model.config;
      el("activeSpec").textContent=(model.config.kind==="mean"?"Causal mean":"Transformer")+" · "+(model.merges?.length?"BPE":"characters")+" · " + context + "-token context · width " + width + " · " + layers + " blocks · " + heads + " heads";
      el("activeSpec").hidden=false;
      if (Number.isInteger(meta?.bestStep) && Number.isFinite(meta?.validationLoss)) {
        el("progressText").textContent="Checkpoint · step "+meta.bestStep;
        el("val").textContent=meta.validationLoss.toFixed(3);
      } else el("progressText").textContent="Ready";
      el("bar").value=100; el("output").hidden=el("tokenInfo").hidden=true;
      modelWorker.onerror = () => {
        modelWorker.terminate(); modelWorker=undefined; busy=false; controls();
        el("generate").disabled=true;
        notice("Generation stopped. Download and import the model to restart it.");
      };
      if (worker.queryLoaded) {
        runQueryPrompt(data.examplePrompt);
      } else if (data.examplePrompt) {
        el("prompt").value=data.examplePrompt;
        for (const key of GENERATION_KEYS) el(key).value=FIELDS[key].default;
        el("temperature").value=0;el("count").value=18;
        el("stopStrings").value="\\n";
        el("generate").click();
        el("playground").scrollIntoView({block:"start"});
      }
    }
    if (m.type==="draft") {busy=false;controls();globalThis.renderDraft?.(m);}
    if (m.type==="inspection") {busy=false;controls();showInspection(m);}
    if (m.type==="token" && !chatPrefix) {
      el("output").textContent=m.text; el("output").hidden=false;
      el("tokenInfo").hidden=false;
      el("tokenInfo").textContent="Token "+m.index+" · "+JSON.stringify(m.token)+" · "+(100*m.probability).toFixed(2)+"% raw · "+(100*m.chance).toFixed(2)+"% sampled";
    }
    if (m.type === "generated") {
      busy=false; controls();
      if (worker.queryPrompt) {
        el("queryOutput").textContent=m.text.slice(worker.queryPrompt.length).trim() || "No SQL generated.";
        el("queryOutput").hidden=false;
        el("queryState").textContent="Query 10M · generated locally. Edit the request and run again.";
        worker.queryPrompt=null;
      }
      if (chatPrefix) {
        conversation=(chatPrefix+m.text.slice(chatPrefix.length).split("\n")[0]).slice(-6000);
        chatPrefix="";
        el("messages").textContent=conversation; el("messages").hidden=false; el("chat").value="";
        el("status").textContent="Model ready";
        return;
      }
      el("output").textContent=m.text; el("output").hidden=false;
      el("status").textContent="Model ready";
    }
  };
  worker.postMessage(data);
}
let streamFile=null;
function clearStream() {
  streamFile=null;el("streamFile").value="";el("streamState").hidden=true;
  el("corpus").readOnly=false;
}
el("streamFile").onchange=()=>{
  const file=el("streamFile").files[0];
  if (!file) return clearStream();
  if (file.size>512*1048576) {clearStream();return notice("Choose a file no larger than 512 MiB.");}
  streamFile=file;el("tokenizer").value="char";el("corpus").readOnly=true;
  el("streamState").hidden=false;
  el("streamState").textContent="Training from "+file.name+" · "+(file.size/1048576).toFixed(2)+" MiB. Choose Use editor or load a sample to switch back.";
  el("modelCost").textContent="Exact stream vocabulary is checked by the worker before training.";
};
el("clearStream").onclick=()=>{clearStream();updatePlan();};
let previousText=null;
function count(allowUndo=false) {
  if (streamFile) clearStream();
  if (allowUndo!==true) previousText=null;
  el("undo").disabled=previousText===null || busy;
  const text=el("corpus").value;
  el("sampleHelp").hidden=text!==sample && text!==originalStory;
  el("sampleHelp").textContent=text===sample
    ? "Pattern demo · Two lines repeat 24 times. Start training, then select Generate in Try your model. The prompt “The night train ” is ready. High accuracy here shows memorization."
    : text===originalStory ? "Challenge · This short story contains many unique phrases. A tiny character model may produce broken words even when training loss falls." : "";
  let chars=0,lines=1;
  for (const c of text) {chars++; if (c==="\n") lines++;}
  baseVocabulary=new Set(text).size; previewCost(readValues(TRAIN_KEYS));
  el("chars").textContent=chars.toLocaleString()+" characters";
  el("stats").textContent=lines.toLocaleString()+" lines · "+new TextEncoder().encode(text).length.toLocaleString()+" bytes. Cleanup trims lines and collapses extra spaces and blank lines.";
}
async function readText(file) {
  if (!file || busy) return;
  try {
    if (file.size > 8388608) throw Error("Choose a text file under 8 MiB.");
    const text = new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
    if (text.includes("\0")) throw Error("Choose a plain text file.");
    if (!busy) {el("corpus").value=text; count();}
  } catch (err) { notice(err instanceof TypeError ? "Save the text file as UTF-8 and try again." : err.message); }
}
el("file").onchange = async e => { await readText(e.target.files[0]); e.target.value=""; };
el("drop").ondragover = e => {e.preventDefault(); el("drop").classList.add("active");};
el("drop").ondragleave = () => el("drop").classList.remove("active");
el("drop").ondrop = e => {e.preventDefault(); el("drop").classList.remove("active"); readText(e.dataTransfer.files[0]);};
el("corpus").oninput=count;
el("tokenizer").onchange=updatePlan;
el("train").onclick=() => {
  if (!streamFile && el("corpus").value.length < 512) return notice("Add at least 512 characters or choose Use sample.");
  const settings = validatedControls(TRAIN_KEYS);
  if (settings) start(trainingRequest(settings));
};
function trainingRequest(settings) {
  return {type:"train",file:streamFile,text:streamFile?"":el("corpus").value,settings,kind:el("kind").value,mode:el("tokenizer").value,
    gpu:el("backend").value==="gpu",save:el("autosave").checked};
}
el("resume").onclick=async ()=>{
  try {
    const recovery=await localRecord("get","latest");
    if (!recovery) return notice("No recovery checkpoint on this device.");
    start({...trainingRequest(recovery.options),recovery});
  } catch {notice("Cannot read recovery storage.");}
};
el("forget").onclick=async ()=>{
  if (!confirm("Delete the latest training checkpoint?")) return;
  try {await localRecord("delete","latest"); el("recoveryInfo").textContent="Recovery cleared.";}
  catch {notice("Cannot clear recovery storage.");}
};
el("pauseRun").onclick=()=>{
  if (!job) return;
  el("pauseRun").disabled=true;
  job.postMessage({type:"control",action:el("pauseRun").textContent==="Pause"?"pause":"continue"});
};
el("saveRun").onclick=()=>job?.postMessage({type:"control",action:"save"});
el("stopRun").onclick=()=>job?.postMessage({type:"control",action:"stop"});
el("benchmark").onclick=()=>{
  if (busy) return;
  const settings=validatedControls(TRAIN_KEYS);
  if (!settings) return;
  const worker=new Worker("worker.js");
  job=worker; busy=true; controls();
  el("runActions").hidden=true;
  const result=el("benchmarkResult");
  result.textContent="Timing five updates…";
  worker.onerror=()=>{cleanJob();result.textContent="Benchmark failed.";};
  worker.onmessage=({data:m})=>{
    if (m.type==="error") {cleanJob();result.textContent=m.message;}
    if (m.type==="benchmark") {
      cleanJob();
      result.textContent=m.device.toUpperCase()+" · "+m.rate.toFixed(2)+" steps/s · about "+Math.ceil(m.target/m.rate)+" s for "+m.target+" steps. Short sample, actual time varies.";
    }
  };
  worker.postMessage({...trainingRequest(settings),settings:{...settings,patience:0,seconds:0},save:false,benchmark:true});
};
el("cancel").onclick=() => {if(el("benchmarkResult").textContent==="Timing five updates…") el("benchmarkResult").textContent="Benchmark canceled.";cleanJob(); el("status").textContent=model ? "Canceled · previous model ready" : "Canceled";};
el("open").onclick=() => el("modelFile").click();
el("modelFile").onchange=async e => {
  const file=e.target.files[0]; e.target.value="";
  if (!file) return;
  if (file.size > 64*1024*1024) return notice("Choose a model JSON under 64 MiB.");
  try {start({type:"load",json:await file.text()});} catch (err) {notice(err.message);}
};
function requestGeneration(prompt,settings) {
  const stops=el("stopStrings").value.split("\n").filter(Boolean).map(s=>s.replaceAll("\\n","\n"));
  el("tokenInfo").hidden=true;
  modelWorker.postMessage({type:"generate",prompt,settings,stops});
}
el("generate").onclick=() => {
  const prompt=el("prompt").value;
  if (!prompt) {el("prompt").focus(); return notice("Enter a prompt to start generation.");}
  const settings = validatedControls(GENERATION_KEYS);
  if (!settings) return;
  busy=true; controls(); el("status").textContent="Generating…";
  requestGeneration(prompt,settings);
};
el("download").onclick=() => {
  const url=URL.createObjectURL(new Blob([JSON.stringify(model)],{type:"application/json"}));
  const a=document.createElement("a"); a.href=url; a.download="your-own-ai.model.json"; a.click();
  setTimeout(() => URL.revokeObjectURL(url),60000);
};
const fieldTips={
  steps:"Number of weight updates.", batchSize:"Windows averaged per update.", learningRate:"How far Adam moves weights.",
  validationPercent:"Final portion reserved for evaluation.",seed:"Repeat initialization and batch choices.",
  context:"Maximum visible tokens.",width:"Features per token.",layers:"Successive processing stages.",
  heads:"Parallel attention patterns.",temperature:"Zero picks the most likely token. Higher adds variety.",
  topK:"Keep only the K likeliest tokens. Zero keeps all.",count:"Length of the continuation."
};
let selectedLayer=0;
function buildNetwork() {
  selectedLayer=0;
  el("lens").hidden=false; el("inspection").hidden=true;
  const {layers,heads,width}=model.config;
  const flow=el("network");
  flow.replaceChildren("Tokens → "+width+" features → ");
  const mean=model.config.kind==="mean";
  el("head").hidden=el("headLabel").hidden=mean;
  el("inspectHint").textContent=mean
    ? "Each block averages visible positions equally. Inspect the next token distribution below."
    : "Enter a prompt above, then choose a decoder block and head to inspect its attention.";
  for (let i=0;i<layers;i++) {
    if (mean) {flow.append("Mean "+(i+1)+" → ");continue;}
    const button=document.createElement("button");
    button.textContent="Block "+(i+1);
    button.setAttribute("aria-pressed",String(i===0));
    button.onclick=()=>{
      if (busy) return;
      selectedLayer=i;
      for (const b of flow.children) b.setAttribute("aria-pressed",String(b===button));
      inspectPrompt();
    };
    flow.append(button);
  }
  flow.append((mean?"":" → ")+model.vocab.length+" outputs");
  el("head").disabled=model.config.kind==="mean";
  el("head").replaceChildren();
  for (let i=0;i<heads;i++) el("head").add(new Option(i+1,i));
}
function inspectPrompt() {
  if (busy || !modelWorker) return;
  if (!el("prompt").value) return notice("Enter a prompt first.");
  busy=true; controls();
  modelWorker.postMessage({type:"inspect",prompt:el("prompt").value,layer:selectedLayer,head:Number(el("head").value)});
}
el("inspect").onclick=el("head").onchange=inspectPrompt;
el("prompt").oninput=()=>{el("inspection").hidden=true;};
function showInspection({view,top}) {
  el("inspection").hidden=false;
  el("odds").replaceChildren();
  for (const {token,p} of top) {
    const row=document.createElement("div"),meter=document.createElement("meter");
    meter.value=p; meter.setAttribute("aria-label",token);
    row.append(meter," "+JSON.stringify(token)+" · "+(100*p).toFixed(2)+"%");
    el("odds").append(row);
  }
  el("attention").hidden=!view.matrix;
  const table=el("heat"); table.replaceChildren();
  if (!view.matrix) return;
  const header=table.insertRow();
  for (const token of ["↓ / →",...view.labels]) {
    const th=document.createElement("th"); th.textContent=JSON.stringify(token); header.append(th);
  }
  view.matrix.forEach((values,i)=>{
    const row=table.insertRow(), th=document.createElement("th");
    th.textContent=JSON.stringify(view.labels[i]); row.append(th);
    values.forEach((p,j)=>{
      const cell=row.insertCell(); cell.textContent=j>i?"—":(100*p).toFixed(1)+"%";
      cell.style.backgroundColor="rgba(24,79,58,"+Math.sqrt(p)+")";
      if (p>.3) cell.style.color="white";
    });
  });
}
initSettings(); draw(); controls();

