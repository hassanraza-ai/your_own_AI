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
  modelWorker.postMessage({type:"generate",prompt:chatPrefix,settings});
};

el("tune").onclick=()=>{
  const settings=validatedControls(TRAIN_KEYS);
  if (settings && model) start({...trainingRequest(settings),source:model});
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
el("example").onclick=()=>replaceCorpus(sample);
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
