"use strict";
const liveLabels={
  tokensPerSecond:"Tokens/s",msPerStep:"ms/update",accuracy:"Validation accuracy",perplexity:"Perplexity",
  gap:"Loss gap",bestStep:"Best step",tokens:"Targets sampled",passes:"Corpus equivalents",
  gradientNorm:"Gradient L2",weightNorm:"Weight L2",learningRate:"Learning rate"
};
const deviceLabels={
  backend:"Worker backend",processors:"Logical processors",pressure:"CPU pressure",capacity:"Device RAM",
  tensorBytes:"Tracked tensor bytes",tensors:"Active tensors",weightBytes:"Weight footprint",
  checkpoint:"Recovery size",storage:"Origin storage",delay:"Timer delay",appMemory:"Page memory"
};
const hostSession=location.hostname==="127.0.0.1" && document.querySelector('meta[name="studio-desktop"]')?.content;
if (hostSession) Object.assign(deviceLabels,{hostCPU:"Host CPU load",hostRAM:"Host RAM use",hostFree:"Available RAM"});
function metricGrid(id,labels) {
  const grid=el(id),values={};
  for (const [key,name] of Object.entries(labels)) {
    const cell=document.createElement("div"),value=document.createElement("strong");
    cell.append(name,value); value.textContent="—"; grid.append(cell); values[key]=value;
  }
  return (key,value)=>{if (values[key]) values[key].textContent=value ?? "—";};
}
const liveReading=metricGrid("liveMetrics",liveLabels);
const deviceReading=metricGrid("hardwareMetrics",deviceLabels);
const bytes=n=>Number.isFinite(n)?(n<1048576?(n/1024).toFixed(1)+" KiB":(n/1048576).toFixed(1)+" MiB"):"—";
const formatMetric=(key,n)=>!Number.isFinite(n)?"—":key==="accuracy"?(100*n).toFixed(1)+"%":
  n.toLocaleString(undefined,{maximumFractionDigits:key==="learningRate"?7:3});
function showResources(r) {
  if (!r) return;
  deviceReading("tensorBytes",(r.approximate?"≈ ":"")+bytes(r.tensorBytes));
  deviceReading("tensors",r.tensors);
  deviceReading("weightBytes",bytes(r.weightBytes));
}
globalThis.studioMeter={
  reset() {
    for (const key in liveLabels) liveReading(key);
    for (const key of ["tensorBytes","tensors","backend","weightBytes","checkpoint"]) deviceReading(key);
  },
  update(m,data) {
    globalThis.recordEvent?.(m,data);
    if (m.type==="progress" && globalThis.skipReading?.(m)) return;
    if (m.type==="progress") {
      for (const key in liveLabels) liveReading(key,formatMetric(key,m[key]));
      if (m.backend) deviceReading("backend",m.backend.toUpperCase());
      showResources(m);
    }
    if (m.type==="checkpoint") {
      const weightSize=weights=>Object.values(weights).reduce((n,v)=>n+(v.f32?.length || v.length*8),0);
      const size=weightSize(m.state.latest.weights)+weightSize(m.state.weights)+
        m.state.slots.reduce((n,s)=>n+(s.values.byteLength || s.values.length*8),0);
      deviceReading("checkpoint","≈ "+bytes(size));
    }
    if (m.type==="model") {deviceReading("backend","CPU · inference");showResources(m.resources);}
  }
};

async function refreshDevice() {
  deviceReading("processors",navigator.hardwareConcurrency);
  deviceReading("capacity",navigator.deviceMemory?"≈ "+navigator.deviceMemory+" GiB":null);
  try {
    const {usage,quota}=await navigator.storage.estimate();
    deviceReading("storage",bytes(usage)+" / "+bytes(quota));
  } catch {deviceReading("storage");}
  try {
    if (globalThis.crossOriginIsolated && performance.measureUserAgentSpecificMemory) {
      const sample=await performance.measureUserAgentSpecificMemory();
      deviceReading("appMemory","≈ "+bytes(sample.bytes));
    }
  } catch {deviceReading("appMemory");}
}
el("refreshDevice").onclick=refreshDevice;
refreshDevice();
let cpuObserver,devicePressure;
function watchPressure() {
  if (!globalThis.PressureObserver) return;
  try {
    cpuObserver ??= new PressureObserver(rows=>deviceReading("pressure",devicePressure=rows.at(-1)?.state));
    cpuObserver.observe("cpu",{sampleInterval:2000}).catch(()=>deviceReading("pressure"));
  } catch {deviceReading("pressure");}
}
let previousTick=performance.now();
setInterval(()=>{
  const now=performance.now();
  if (!document.hidden) deviceReading("delay",Math.max(0,Math.round(now-previousTick-1000))+" ms");
  previousTick=now;
},1000);
document.addEventListener("visibilitychange",()=>{
  if (document.hidden) cpuObserver?.disconnect();
  else {previousTick=performance.now();watchPressure();}
});
watchPressure();

if (hostSession) {
  let sampling=false;
  async function refreshHost() {
    if (sampling || document.hidden) return;
    sampling=true;
    try {
      const response=await fetch("/host-sample",{headers:{"X-Studio-Session":hostSession},cache:"no-store",redirect:"error"});
      if (!response.ok) throw Error("Unavailable");
      const {cpu,percent,total,available}=await response.json();
      deviceReading("hostCPU",cpu+"%");
      deviceReading("hostRAM",percent+"% of "+(total/1073741824).toFixed(1)+" GiB");
      deviceReading("hostFree",(available/1073741824).toFixed(2)+" GiB");
    } catch {for (const k of ["hostCPU","hostRAM","hostFree"]) deviceReading(k);}
    finally {sampling=false;}
  }
  refreshHost();setInterval(refreshHost,2000);
}
