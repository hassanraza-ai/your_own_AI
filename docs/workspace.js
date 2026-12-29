"use strict";
let conversation="",chatPrefix="";
function resetConversation() {
  conversation=chatPrefix="";
  el("messages").textContent=el("chat").value="";
  el("messages").hidden=true;
}
el("reset").onclick=resetConversation;
el("send").onclick=()=>{
  const message=el("chat").value.trim();
  if (!message) return notice("Write a message first.");
  const settings=validatedControls(GENERATION_KEYS);
  if (!settings) return;
  chatPrefix=(conversation?conversation+"\n":"")+"You: "+message+"\nAI: ";
  busy=true; controls(); el("status").textContent="Generating…";
  requestGeneration(chatPrefix,settings);
};

el("tune").onclick=()=>{
  const settings=validatedControls(TRAIN_KEYS);
  if (settings && model) start({...trainingRequest(settings),source:model,tuning:el("tuning").value || "full"});
};
el("kind").onchange=()=>{
  el("heads").disabled=el("kind").value==="mean";
  updatePlan();
};

const dialogue=[
  ["Where are we?","We are by the sea."],["What do you hear?","I hear the tide."],
  ["Where is the moon?","The moon is over the hill."],["What do you see?","I see a red sail."],
  ["Where is the boat?","The boat is near the shore."],["What time is it?","It is time for tea."]
].map(([q,a])=>"You: "+q+"\nAI: "+a+"\n").join("").repeat(8);
const patterns=["red blue green","blue green red","green red blue"].join("\n").concat("\n").repeat(60);
function replaceCorpus(text) {
  if (busy) return;
  if (el("corpus").value && !confirm("Replace the current text? Save it first if you need a copy.")) return;
  el("corpus").value=text; count();
}
el("example").onclick=()=>{
  if (busy) return;
  if ((el("corpus").value || el("prompt").value || el("preset").value!=="balanced" || model)
      && !confirm("Load the pattern demo? This replaces your text, prompt and training and generation settings. Save work you want to keep first.")) return;
  el("preset").value="balanced"; el("preset").onchange();
  el("tokenizer").value="char"; el("backend").value="cpu";
  el("kind").value="attention"; el("kind").onchange();
  el("corpus").value=sample; count();
  el("prompt").value=samplePrompt;
  el("temperature").value=0;
  el("count").value=sample.split("\n")[0].length-samplePrompt.length;
  el("topK").value=0;el("stopStrings").value="";
  for (const key of Object.keys(SAMPLING)) el(key).value=FIELDS[key].default;
  el("output").hidden=el("tokenInfo").hidden=el("inspection").hidden=true;
  if (tutorial) lesson(0,"Pattern demo loaded. Start training below or restart the color tutorial.","Restart tutorial →");
};
el("story").onclick=()=>replaceCorpus(originalStory);
el("dialogue").onclick=()=>replaceCorpus(dialogue);
el("patterns").onclick=()=>replaceCorpus(patterns);
el("clean").onclick=()=>{
  previousText=el("corpus").value;
  el("corpus").value=previousText.replace(/[ \t]+/g," ").replace(/^ | $/gm,"").replace(/\n{3,}/g,"\n\n").trim();
  count(true);
};
el("undo").onclick=()=>{
  if (busy || previousText===null) return;
  el("corpus").value=previousText; count();
};
const report=message=>{el("libraryStatus").textContent=message;};
async function refreshLibrary(selected) {
  const keys=(await localRecord("getAllKeys")).filter(k=>k.startsWith("Model · ") || k.startsWith("Dataset · "));
  el("records").replaceChildren(...keys.map(k=>new Option(k,k)));
  if (keys.includes(selected)) el("records").value=selected;
  if (!keys.length) el("records").add(new Option("No saved items",""));
}
async function saveItem(isModel) {
  const name=el("recordName").value.trim();
  const value=isModel ? model : el("corpus").value;
  if (!name || !value) return report("Add a name and content first.");
  if (!isModel && new TextEncoder().encode(value).length>8388608) return report("Dataset exceeds 8 MiB.");
  const key=(isModel?"Model":"Dataset")+" · "+name;
  if ((await localRecord("getAllKeys")).includes(key) && !confirm("Replace "+key+"?")) return;
  await localRecord("put",key,value);
  await refreshLibrary(key);
  report("Saved "+key);
}
async function useItem(action) {
  const key=el("records").value;
  if (!key) return report("Select a saved item.");
  if (action==="delete") {
    if (!confirm("Delete "+key+"?")) return;
    await localRecord("delete",key);
    await refreshLibrary(); report("Deleted "+key); return;
  }
  const value=await localRecord("get",key);
  if (!value) return report("That item is no longer available.");
  const isModel=key.startsWith("Model");
  if (action==="load") {
    el("recordName").value=key.split(" · ").slice(1).join(" · ");
    if (isModel) start({type:"load",json:JSON.stringify(value)});
    else replaceCorpus(value);
    return;
  }
  const url=URL.createObjectURL(new Blob([isModel?JSON.stringify(value):value],{type:isModel?"application/json":"text/plain"}));
  const link=document.createElement("a");
  link.href=url; link.download=key+(isModel?".json":".txt"); link.click();
  setTimeout(()=>URL.revokeObjectURL(url),60000);
}
function storageError() {report("Library unavailable. Check browser storage or download your model directly.");}
for (const [id,fn] of Object.entries({saveText:()=>saveItem(false),saveModel:()=>saveItem(true),
  loadItem:()=>useItem("load"),exportItem:()=>useItem("export"),removeItem:()=>useItem("delete")})) {
  el(id).onclick=()=>fn().catch(storageError);
}
refreshLibrary().catch(storageError);

function exhibit(index,prompt) {
  if (busy) return notice("Wait for the current task to finish.");
  if (model && !confirm("Replace the active model? Save a copy first if needed.")) return;
  el("prompt").value=prompt; el("temperature").value=0;
  start({type:"load",json:JSON.stringify(exhibits[index])});
  el("prompt").focus();
}
el("colors").onclick=()=>exhibit(0,"red ");
el("sky").onclick=()=>exhibit(1,"sun ");

let tutorial=0;
function lesson(step,message,label) {
  tutorial=step; el("lesson").textContent=message; el("guide").textContent=label;
}
el("guide").onclick=()=>{
  if (busy) return notice("Wait for the current task to finish.");
  if (tutorial===0) {
    if (el("corpus").value && !confirm("Replace the current text and switch to the quick settings?")) return;
    el("corpus").value=patterns; count();
    el("preset").value="quick"; el("preset").onchange();
    el("tokenizer").value="char"; el("kind").value="attention"; el("kind").onchange();
    el("backend").value="cpu";
    lesson(1,"1 / 3 · Look at the lines below. Each one rotates the colors. Train for 100 steps on CPU. The tutorial leaves your recovery slot untouched.","Train the pattern →");
  } else if (tutorial===1) {
    if (model && !confirm("Replace the active model after training? Save it first if needed.")) return;
    const request=trainingRequest(presetValues("quick"));
    start({...request,mode:"char",kind:"attention",gpu:false,save:false,tutorial:true});
    lesson(1,"Watch validation loss in the monitor. A lower value means the held-out patterns were easier to predict.","Train again");
  } else if (tutorial===2) {
    el("prompt").value="red "; el("temperature").value=0; el("count").value=24;
    el("topK").value=0;el("stopStrings").value="";
    for(const k in SAMPLING) el(k).value=FIELDS[k].default;
    el("generate").click();
    lesson(3,"3 / 3 · Compare the continuation with the training lines. Explore the network to see which letters were likely after the space.","Inspect prediction →");
    el("prompt").focus();
  } else {
    el("lens").open=true; inspectPrompt(); el("lens").scrollIntoView();
    lesson(0,"Change the prompt or temperature and generate again. Download your model to reuse it.","Restart tutorial →");
  }
};
if (typeof workerURL==="undefined" && "serviceWorker" in navigator && !document.querySelector('meta[name="studio-desktop"]') && /^https?:$/.test(location.protocol)) {
  navigator.serviceWorker.register("./sw.js").then(()=>navigator.serviceWorker.ready).then(()=>{
    el("offline").textContent="Offline studio ready · Use your browser’s install menu where supported.";
  }).catch(()=>{el("offline").textContent="Offline caching unavailable. Use the standalone build.";});
}

// Built-ins are immutable assets. They remain usable when IndexedDB is blocked.
function selectedTask() {
  return taskModels[Number(el("taskModel").value)];
}
function showTask() {
  const task=selectedTask();
  const parameters=Object.values(task.bundle.weights).reduce((n,row)=>n+row.length,0);
  el("taskDescription").textContent=task.description+" "+parameters.toLocaleString()+" parameters · step "+task.bundle.training.bestStep+".";
  el("taskPrompt").replaceChildren(...task.prompts.map(p=>new Option(p,p)));
}
taskModels.forEach((task,index)=>el("taskModel").add(new Option(task.title,index)));
el("taskModel").onchange=showTask;
showTask();
el("runTask").onclick=()=>{
  if (busy || (model && !confirm("Replace the active model and generation settings? Save your current model first if needed."))) return;
  const task=selectedTask();
  start({type:"load",json:JSON.stringify(task.bundle),examplePrompt:el("taskPrompt").value});
};
el("taskDataset").onclick=()=>{
  const task=selectedTask();
  replaceCorpus((task.lines.join("\n")+"\n").repeat(task.repeats));
  el("dataset").scrollIntoView({block:"start"});
};

el("routing").onclick=()=>{
  if (busy) return;
  if ((model || el("corpus").value || streamFile) && !confirm("Replace the active model, text and settings with the transfer exercise? Save important work first.")) return;
  el("preset").value="quick";el("preset").onchange();
  const overrides={steps:80,context:8,learningRate:0.02,schedule:2,workload:2};
  for (const [key,value] of Object.entries(overrides)) el(key).value=value;
  el("kind").value="attention";el("kind").onchange();
  el("tokenizer").value="char";el("backend").value="cpu";
  el("tuning").value="head";
  el("corpus").value="fee=C\ncard=C\nlogin=A\nreset=A\nbox=B\nship=B\n".repeat(36);
  count();updatePlan();
  el("prompt").value="fee=";
  for (const key of GENERATION_KEYS) el(key).value=FIELDS[key].default;
  el("temperature").value=0;el("count").value=1;el("stopStrings").value="";
  el("routeNote").textContent="Try Generate first. You should see fee=A. Select Fine-tune loaded model, then Generate again. The new target is fee=C. Try login= or box= too.";
  start({type:"load",json:JSON.stringify(routingBase)});
};

// The large checkpoint never enters the default offline cache.
function runQueryPrompt(prompt) {
  modelWorker.queryPrompt=prompt;
  el("queryState").textContent="Generating SQL locally…";
  el("prompt").value=prompt;
  for (const key of GENERATION_KEYS) el(key).value=FIELDS[key].default;
  el("temperature").value=0;el("count").value=18;el("stopStrings").value="\\n";
  el("generate").click();
}
el("queryInput").oninput=()=>{el("queryOutput").hidden=true;};
el("queryExamples").onchange=()=>{
  el("queryInput").value=el("queryExamples").value;
  el("queryInput").oninput();
};
el("queryCancel").onclick=()=>{
  if (job?.queryDownload) {
    el("cancel").click();
    el("queryState").textContent="Download cancelled.";
  }
};
el("queryRun").onclick=()=>{
  if (busy) return;
  const text=el("queryInput").value.trim().toLowerCase().replace(/\s+/g," ").replace(/\s*:\s*$/,"");
  if (!text) return notice("Enter a request for Query 10M.");
  const prompt=text+":";
  el("queryOutput").hidden=true;
  if (modelWorker?.queryLoaded) return runQueryPrompt(prompt);
  if (model && !confirm("Replace the active model and generation settings? Save your work first.")) return;
  el("queryState").textContent="Starting download…";
  start({type:"load",asset:"query10m",examplePrompt:prompt});
};
if (typeof workerURL!=="undefined") {
  el("query10m").hidden=true;
}
