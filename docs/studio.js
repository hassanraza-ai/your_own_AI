"use strict";
function advise(history,pressure,limit) {
  if (["critical","serious"].includes(pressure)) return "CPU pressure is "+pressure+". Try Eco workload or pause this run.";
  const last=history.at(-1);
  if (!last) return "";
  if (limit && last.gradientNorm>limit*3) return "Gradient norm "+last.gradientNorm.toFixed(2)+" exceeds your clip limit of "+limit+". Check the learning rate.";
  const window=history.filter(p=>Number.isFinite(p.train)).slice(-5);
  if (window.length<5) return "Collecting five evaluations to check validation trends.";
  const first=window[0];
  if (last.train<first.train && last.valid>first.valid*1.03)
    return "Possible overfitting. Training loss fell while validation loss rose "+Math.round(100*(last.valid/first.valid-1))+"% across five evaluations. Try dropout or an earlier checkpoint.";
  if (last.rate<first.rate*0.65) return "Update speed has fallen by more than 35%. Check device pressure and competing work.";
  const losses=window.map(p=>p.valid);
  if (Math.max(...losses)-Math.min(...losses)<0.005) return "Validation loss changed by less than 0.005 over five evaluations. Consider finishing this run.";
  return "Validation loss moved from "+first.valid.toFixed(3)+" to "+last.valid.toFixed(3)+" across five evaluations.";
}

function setupStudio() {
  const root=document.body;
  const system=matchMedia("(prefers-color-scheme: dark)");
  const keys=["theme","accent","density","split","layout","readings","cadence"];
  const defaults=Object.fromEntries(keys.map(k=>[k,el(k).value]));
  const loadPrefs=()=>{try{return JSON.parse(localStorage.getItem("yoai-layout-v3"))||{};}catch{return {};}};
  let prefs=loadPrefs();
  function apply() {
    for (const k of keys) {
      const field=el(k);
      field.value=prefs[k] ?? defaults[k];
      if (!field.value) field.value=defaults[k];
      root.dataset[k]=field.value;
    }
    root.dataset.theme=(el("theme").value==="System"?(system.matches?"dark":"light"):el("theme").value.toLowerCase());
    root.style.setProperty("--monitor",Number(el("split").value)+"%");
    root.dataset.mode=prefs.mode==="advanced"?"advanced":"simple";
    root.dataset.rail=prefs.collapsed?"off":"on";
    el("toggleRail").setAttribute("aria-expanded",String(!prefs.collapsed));
    for(const m of ["simple","advanced"]) el(m+"Mode").setAttribute("aria-pressed",String(root.dataset.mode===m));
    try{localStorage.setItem("yoai-layout-v3",JSON.stringify(prefs));}catch{}
  }
  for(const k of keys) el(k).oninput=()=>{prefs[k]=el(k).value;apply();};
  system.addEventListener?.("change",apply);
  el("toggleRail").onclick=()=>{prefs.collapsed=!prefs.collapsed;apply();};
  el("preferences").onclick=()=>{el("appearance").open=!el("appearance").open;};
  el("resetLayout").onclick=()=>{prefs={};el("advanced").open=false;apply();};
  for(const m of ["simple","advanced"]) el(m+"Mode").onclick=()=>{
    prefs.mode=m;el("advanced").open=m==="advanced";apply();
  };
  apply();el("advanced").open=root.dataset.mode==="advanced";
  el("goInspect").onclick=e=>{
    if (!model) {e.preventDefault();notice("Load or train a model first.");}
    else el("lens").open=true;
  };
  const monitor=el("monitor");
  const focusText=()=>{el("focusMonitor").textContent=document.fullscreenElement||monitor.classList.contains("expanded")?"Exit":"Expand";};
  document.addEventListener("fullscreenchange",focusText);
  el("focusMonitor").onclick=async()=>{
    if (document.fullscreenElement) return document.exitFullscreen();
    if (!monitor.classList.contains("expanded") && monitor.requestFullscreen) {
      try {await monitor.requestFullscreen();return;}catch{}
    }
    monitor.classList.toggle("expanded");focusText();
  };
  document.addEventListener("keydown",e=>{
    if (e.key==="Escape") {monitor.classList.remove("expanded");focusText();}
    if (!e.altKey || e.ctrlKey || e.metaKey) return;
    const id={m:"monitor",p:"playground",b:"setup"}[e.key.toLowerCase()];
    if (id) {e.preventDefault();el(id).scrollIntoView();if(id==="setup") el("advanced").open=true;}
  });
  let lastPaint=0;
  globalThis.skipReading=m=>{
    const now=performance.now();
    if (m.step!==m.steps && m.step && now-lastPaint<Number(el("cadence").value)) return true;
    lastPaint=now;return false;
  };

  // Metrics survive for this session. Archiving the weights requires explicit opt-in.
  const titles={valid:"Validation loss",train:"Training loss",...liveLabels,rate:"Updates/s",elapsed:"Elapsed ms",tensors:"Tensors",tensorBytes:"Tensor bytes"};
  for(const [key,title] of Object.entries(titles)) el("metric").add(new Option(title,key));
  const safe=fn=>async(...args)=>{try{await fn(...args);}catch(e){notice("Local workspace error. "+e.message);}};
  const list=async prefix=>(await localRecord("getAllKeys")).filter(k=>k.startsWith(prefix)).sort().reverse();
  const presets=async()=>{
    el("presetList").replaceChildren(...(await list("Preset/")).map(k=>new Option(k.slice(7),k)));
  };
  function currentSetup() {
    const settings=validatedControls(TRAIN_KEYS);
    if (!settings) throw Error("Check the training settings.");
    return {settings,kind:el("kind").value,mode:el("tokenizer").value,device:el("backend").value};
  }
  function useSetup(setup) {
    if (!setup || busy) return;
    const values=checkedValues(TRAIN_KEYS,setup.settings);
    for (const k of TRAIN_KEYS) el(k).value=values[k];
    el("kind").value=setup.kind;el("tokenizer").value=setup.mode;
    // Keep a network-enabled backend an explicit choice.
    el("backend").value="cpu";el("kind").onchange();el("setup").scrollIntoView();
    notice("Applied training settings. Check the dataset and device before training.");
  }
  el("savePreset").onclick=safe(async()=>{
    const name=el("presetName").value.trim(); if (!name) return notice("Name the preset first.");
    const key="Preset/"+name;
    if (await localRecord("get",key) && !confirm("Replace "+name+"?")) return;
    await localRecord("put",key,currentSetup()); await presets();el("presetList").value=key;
  });
  el("deletePreset").onclick=safe(async()=>{
    if (el("presetList").value && confirm("Delete this preset?")) {
      await localRecord("delete",el("presetList").value);await presets();
    }
  });
  el("applyPreset").onclick=safe(async()=>useSetup(await localRecord("get",el("presetList").value)));
  let session=null,run=null,other=null,series=[],cursor=0;
  function allRows(item) {return item?.bundle.training.history || [];}
  const getRun=key=>key==="session"?session:key?localRecord("get",key):null;
  const summarize=item=>{
    const t=item.bundle.training;
    return item.name+" · "+t.backend+" · best step "+t.bestStep+" · validation "+t.validationLoss.toFixed(3)+" · "+t.reason;
  };
  function compare() {
    const summaries=[run,other].filter(Boolean);
    let label=summaries.map(summarize).join(" / ");
    if (run && other) {
      const a=run.bundle.training,b=other.bundle.training;
      if (!run.datasetId || run.datasetId!==other.datasetId || a.context!==b.context ||
          a.validationPercent!==b.validationPercent || JSON.stringify(run.bundle.vocab)!==JSON.stringify(other.bundle.vocab))
        label+=" · Data, split, vocabulary or context may differ. Avoid comparing absolute losses.";
    }
    el("runSummary").textContent=label || "Complete a training run to inspect it here.";
    el("samples").replaceChildren();
    for (const item of summaries) {
      const sample=document.createElement("pre");
      sample.textContent=item.comparison
        ? item.name+"\nBefore · "+item.comparison.before+"\nBest · "+item.comparison.after
        : item.name+"\nAutomatic preview skipped to save memory. Load the run to generate a sample.";
      el("samples").append(sample);
    }
    for (const k of ["duplicate","restoreRun","csv","reportRun"]) el(k).disabled=!run;
    el("clearRun").disabled=!el("runA").value;
    plot();
  }
  const selectRuns=safe(async()=>{
    const a=el("runA").value,b=el("runB").value;
    const pair=await Promise.all([getRun(a),getRun(b)]);
    if (a===el("runA").value && b===el("runB").value) {[run,other]=pair;compare();}
  });
  async function refreshRuns() {
    let keys=[];
    try {keys=await list("Run/");} catch {}
    const options=()=>keys.map(k=>new Option(k.slice(4),k));
    el("runA").replaceChildren(...(session?[new Option("Current session","session")]:[]),...options());
    el("runB").replaceChildren(new Option("No comparison",""),...options());
    await selectRuns();
  }
  el("runA").onchange=el("runB").onchange=selectRuns;
  el("duplicate").onclick=()=>useSetup(run?.setup);
  el("restoreRun").onclick=()=>{
    if (!busy && run && (!model || confirm("Replace active model with selected weights?"))) start({type:"load",json:JSON.stringify(run.bundle)});
  };
  el("clearRun").onclick=safe(async()=>{
    const key=el("runA").value;
    if (!key || !confirm("Remove this run from history? The active model is kept.")) return;
    if (key==="session") session=null;
    else await localRecord("delete",key);
    await refreshRuns();
  });
  const download=(content,type,ext)=>{
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob([content],{type}));a.download="studio-run."+ext;a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),5000);
  };
  el("reportRun").onclick=()=>download(JSON.stringify({name:run.name,setup:run.setup,training:run.bundle.training,
    comparison:run.comparison},null,2),"application/json","json");
  el("csv").onclick=()=>{
    const columns=["step",...Object.keys(titles)];
    const rows=allRows(run).map(row=>columns.map(k=>Number.isFinite(row[k])?row[k]:"").join(","));
    download([columns.join(","),...rows].join("\n"),"text/csv","csv");
  };

  const canvas=el("trend");
  function inspect(x) {
    cursor=Math.max(0,Math.min(1,x));
    const key=el("metric").value;
    el("cursor").textContent=series.map((rows,i)=>{
      if (!rows.length) return "";
      const target=cursor*Number(canvas.dataset.end)+Number(canvas.dataset.begin);
      const nearest=rows.reduce((a,b)=>Math.abs(a.step-target)<Math.abs(b.step-target)?a:b);
      return (i?"B":"A")+" · step "+nearest.step+" · "+formatMetric(key,nearest[key]);
    }).join("     ");
  }
  function plot() {
    const ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height,key=el("metric").value;
    ctx.clearRect(0,0,w,h);el("cursor").textContent="";
    const selected=liveRows.length ? [{bundle:{training:{history:liveRows}}},other] : [run,other];
    const last=Math.max(1,...selected.map(item=>allRows(item).at(-1)?.step||0));
    const begin=last*(1-1/Number(el("zoom").value));
    canvas.dataset.begin=begin;canvas.dataset.end=last-begin;
    series=selected.filter(Boolean).map(item=>allRows(item).filter(r=>r.step>=begin && Number.isFinite(r[key])));
    const values=series.flat().map(r=>r[key]);
    if (!values.length) return;
    const low=Math.min(...values),span=Math.max(...values)-low || 1;
    const tone=getComputedStyle(root).getPropertyValue("--muted");
    ctx.font="16px monospace";ctx.fillStyle=tone;
    for(let i=0;i<=4;i++){
      const y=22+(h-57)*i/4;
      ctx.fillText((low+span*(1-i/4)).toPrecision(3),2,y+4);
      ctx.fillStyle="#88998d44";ctx.fillRect(92,y,w-104,1);ctx.fillStyle=tone;
    }
    ctx.fillText("Step "+Math.ceil(begin),92,h-6);ctx.fillText(String(last),w-58,h-6);
    series.forEach((rows,i)=>{
      ctx.strokeStyle=ctx.fillStyle=i?"#d77729":getComputedStyle(root).getPropertyValue("--accent");
      ctx.lineWidth=3;ctx.beginPath();ctx.setLineDash(i?[9,5]:[]);
      rows.forEach((r,j)=>{
        const x=92+(w-104)*(r.step-begin)/(last-begin),y=22+(h-57)*(1-(r[key]-low)/span);
        if (!j) ctx.moveTo(x,y);else ctx.lineTo(x,y);
        if (rows.length<50) ctx.fillRect(x-3,y-3,6,6);
      });
      ctx.stroke();
    });
    inspect(1);
  }
  canvas.onpointermove=e=>inspect((e.offsetX*canvas.width/canvas.clientWidth-92)/(canvas.width-104));
  canvas.onkeydown=e=>{
    if (!["ArrowLeft","ArrowRight"].includes(e.key)) return;
    e.preventDefault();inspect(cursor+(e.key==="ArrowLeft"?-1:1)/Math.max(1,(series[0]?.length||1)-1));
  };
  el("metric").onchange=el("zoom").onchange=plot;
  const archive=safe(async item=>{
    const key="Run/"+item.name;
    await localRecord("put",key,item);
    for (const old of (await list("Run/")).slice(12)) await localRecord("delete",old);
    await refreshRuns();
  });
  let recent=[],liveRows=[],lastChart=0;
  globalThis.finishLive=()=>{liveRows=[];el("liveSeries").hidden=true;plot();};
  globalThis.recordEvent=(m,data)=>{
    if (m.type==="error") globalThis.finishLive();
    if (m.type==="progress") {
      if (m.backend) recent=[];
      recent.push(m);recent=recent.slice(-6);
      if (m.backend) liveRows=[];
      liveRows.push(m);el("liveSeries").hidden=false;
      if (performance.now()-lastChart>=Number(el("cadence").value)) {plot();lastChart=performance.now();}
      el("coach").textContent=advise(recent,devicePressure,data.settings?.clip);
    }
    if (m.type==="model" && data.type==="train") {
      globalThis.finishLive();
      const t=m.bundle.training;
      session={name:new Date().toISOString(),datasetId:m.datasetId,bundle:m.bundle,comparison:m.comparison,
        setup:{settings:checkedValues(TRAIN_KEYS,t),kind:t.kind||"attention",mode:m.bundle.merges.length?"bpe":"char",device:t.backend}};
      refreshRuns();
      if (el("archive").checked) archive(session);
    }
  };
  presets().catch(()=>{});refreshRuns();
}
if (typeof document!=="undefined") setupStudio();
