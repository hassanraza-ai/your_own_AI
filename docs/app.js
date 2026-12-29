"use strict";
const el = id => document.getElementById(id);
const sample = `The night train stopped at the river. From the last carriage, Mara could see a line of lanterns moving along the bank. Each light belonged to a boat, and each boat carried a letter for someone in the city.
At first light she walked down to the landing. A ferryman in a green coat was tying his rope to a post. "Do you have a letter for me?" she asked. He looked at the river before he answered.
"The river carries what we give it," he said. "Take a lamp and wait."
All morning the boats came in. A baker received a map. A teacher received a leaf folded in paper. A child received a blue stone still cold from the water. When the last boat reached the landing, Mara found a letter in her own handwriting.
She sat on the steps with the lamp beside her. Above the river the night train crossed the bridge, its windows bright against the trees. She opened the letter and began to read.\n`;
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
      for (const value of definition.choices) field.add(new Option(value,value));
    } else {
      field.type = "number";
      field.required = true;
      field.min = definition.min;
      field.max = definition.max;
      field.step = definition.decimal ? "any" : "1";
    }
    field.value = definition.default;
    group.append(label,field);
    el(container).append(group);
  }
}
function readValues(keys) {
  return Object.fromEntries(keys.map(key => [key,el(key).value === "" ? NaN : Number(el(key).value)]));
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
  el("planSteps").textContent = el("steps").value || "—";
  el("planLayers").textContent = values.layers + " / " + values.heads;
  el("planContext").textContent = values.context + " tokens";
  el("planSplit").textContent = el("validationPercent").value ? values.validationPercent + "%" : "—";
}
function initSettings() {
  addFields("optimizerFields",OPTIMIZER_KEYS);
  addFields("architectureFields",ARCH_KEYS);
  addFields("samplingFields",GENERATION_KEYS);
  for (const [id,preset] of Object.entries(PRESETS)) el("preset").add(new Option(preset.name,id));
  const custom = new Option("Custom setup","custom");
  custom.disabled = true;
  el("preset").add(custom);
  el("preset").onchange = () => {
    for (const [key,value] of Object.entries(presetValues(el("preset").value))) el(key).value = value;
    updatePlan();
  };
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
  for (const id of ["open","file","train","settingsPanel","samplingFields","corpus","example"]) el(id).disabled = busy;
  el("generate").disabled = !modelWorker || busy;
  el("download").disabled = !model;
  el("cancel").hidden = !job;
}
function draw() {
  const ctx = el("chart").getContext("2d");
  const {width:w,height:h} = ctx.canvas;
  ctx.clearRect(0,0,w,h);
  ctx.strokeStyle = "#dde5da";
  for (let y=10; y<h; y+=40) { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(w,y); ctx.stroke(); }
  if (points.length < 2) return;
  const vals = points.map(p => p.valid);
  const min = Math.min(...vals), range = Math.max(...vals)-min || 1;
  ctx.strokeStyle="#48814a"; ctx.lineWidth=3; ctx.beginPath();
  points.forEach((p,i) => {
    const x = p.step/points.at(-1).step*(w-4)+2, y = h-8-(p.valid-min)/range*(h-16);
    if (i) ctx.lineTo(x,y); else ctx.moveTo(x,y);
  });
  ctx.stroke(); ctx.lineWidth=1;
}
function cleanJob() {
  job?.terminate(); job = undefined; busy=false; controls();
}
function failure(message) {
  cleanJob(); el("status").textContent=model ? "Previous model ready" : "Stopped"; notice(message);
}
function start(data) {
  if (busy) return;
  const worker = new Worker("worker.js");
  job = worker; busy = true; controls();
  el("notice").hidden=true;
  el("status").textContent=data.type === "load" ? "Reading model…" : "Preparing dataset…";
  points=[]; draw(); el("bar").value=0; el("progressText").textContent="0 steps";
  el("loss").textContent=el("val").textContent="—";
  worker.onerror = event => failure(event.message || "The training worker could not start.");
  worker.onmessage = ({data:m}) => {
    if (m.type === "error") return failure(m.message);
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
        if (m.unknown) notice("Some training tokens are outside the model vocabulary.");
      }
      el("status").textContent="Training";
      el("progressText").textContent=m.step+" / "+m.steps+" steps";
      el("bar").value=100*m.step/m.steps;
      if (m.train !== undefined) el("loss").textContent=m.train.toFixed(3);
      el("val").textContent=m.valid.toFixed(3);
      points.push({step:m.step,valid:m.valid}); draw();
    }
    if (m.type === "model") {
      modelWorker?.terminate();
      modelWorker=worker; model=m.bundle; job=undefined; busy=false; controls();
      el("status").textContent=data.type==="load" ? "Imported model ready" : "Model ready";
      const meta=model.training;
      const {context,layers,heads,width}=model.config;
      el("activeSpec").textContent="Loaded model · " + context + "-token context · width " + width + " · " + layers + " blocks · " + heads + " heads";
      el("activeSpec").hidden=false;
      if (Number.isInteger(meta?.bestStep) && Number.isFinite(meta?.validationLoss)) {
        el("progressText").textContent="Checkpoint · step "+meta.bestStep;
        el("val").textContent=meta.validationLoss.toFixed(3);
      } else el("progressText").textContent="Ready";
      el("bar").value=100; el("output").hidden=true;
      modelWorker.onerror = () => {
        modelWorker.terminate(); modelWorker=undefined; busy=false; controls();
        el("generate").disabled=true;
        notice("Generation stopped. Download and import the model to restart it.");
      };
    }
    if (m.type === "generated") {
      busy=false; controls(); el("output").textContent=m.text; el("output").hidden=false;
      el("status").textContent="Model ready";
    }
  };
  worker.postMessage(data);
}
function count() { el("chars").textContent=Array.from(el("corpus").value).length.toLocaleString()+" characters"; }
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
el("example").onclick=() => { el("corpus").value=sample; count(); };
el("train").onclick=() => {
  if (Array.from(el("corpus").value).length < 512) return notice("Add at least 512 characters or choose Use sample.");
  const settings = validatedControls(TRAIN_KEYS);
  if (settings) start(trainingRequest(settings));
};
function trainingRequest(settings) {
  return {type:"train",text:el("corpus").value,settings,mode:el("tokenizer").value,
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
el("cancel").onclick=() => {cleanJob(); el("status").textContent=model ? "Canceled · previous model ready" : "Canceled";};
el("open").onclick=() => el("modelFile").click();
el("modelFile").onchange=async e => {
  const file=e.target.files[0]; e.target.value="";
  if (!file) return;
  if (file.size > 32*1024*1024) return notice("Choose a model JSON under 32 MiB.");
  try {start({type:"load",json:await file.text()});} catch (err) {notice(err.message);}
};
el("generate").onclick=() => {
  const prompt=el("prompt").value;
  if (!prompt) {el("prompt").focus(); return notice("Enter a prompt to start generation.");}
  const settings = validatedControls(GENERATION_KEYS);
  if (!settings) return;
  busy=true; controls(); el("status").textContent="Generating…";
  modelWorker.postMessage({type:"generate",prompt,settings});
};
el("download").onclick=() => {
  const url=URL.createObjectURL(new Blob([JSON.stringify(model)],{type:"application/json"}));
  const a=document.createElement("a"); a.href=url; a.download="your-own-ai.model.json"; a.click();
  setTimeout(() => URL.revokeObjectURL(url),60000);
};
initSettings(); draw(); controls();
