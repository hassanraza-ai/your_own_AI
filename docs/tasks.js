"use strict";
// The document index lives only in this tab. Source text is never interpreted as HTML.
const termList=text=>text.toLowerCase().normalize("NFKC").match(/[\p{L}\p{N}]+/gu)||[];
const stopWords=new Set("a an and are at by did do does for from how i in is it of on or s that the to was were what when where which who why with can you".split(" "));
const keywords=text=>termList(text).filter(t=>!stopWords.has(t))
  .map(t=>/^[a-z]{4,}s$/.test(t) && !/(ss|us|is)$/.test(t)?t.slice(0,-1):t);
function histogram(words) {
  const counts=new Map();
  for (const word of words) counts.set(word,(counts.get(word)||0)+1);
  return counts;
}

function indexSources(sources) {
  if (sources.length>12 || sources.reduce((n,s)=>n+s.text.length,0)>500000)
    throw Error("Limit this index to 12 sources and 500,000 characters.");
  const passages=[],df=new Map();
  let total=0;
  for (const {name,text} of sources) {
    let number=0;
    for (const paragraph of text.split(/\r?\n+/)) {
      const clean=paragraph.trim();
      for (let start=0;start<clean.length;) {
        let end=Math.min(clean.length,start+900);
        if (end<clean.length) {
          const space=clean.lastIndexOf(" ",end);
          if (space>start+450) end=space;
          if (/[\uD800-\uDBFF]/.test(clean[end-1])) end--;
        }
        const part=clean.slice(start,end).trim();
        start=end; number++;
        const words=keywords(part);
        if (!words.length) continue;
        const counts=histogram(words);
        for (const word of counts.keys()) df.set(word,(df.get(word)||0)+1);
        total+=words.length;
        passages.push({name,number,text:part,length:words.length,counts});
        if (passages.length>5000) throw Error("Use fewer than 5,000 passages.");
      }
    }
  }
  return {passages,df,avg:total/Math.max(1,passages.length)};
}

function retrieve(index,query) {
  const terms=[...new Set(keywords(query))];
  if (!terms.length) return [];
  return index.passages.map(p=>{
    let score=0;
    for (const term of terms) {
      const freq=p.counts.get(term)||0;
      if (!freq) continue;
      const idf=Math.log(1+(index.passages.length-index.df.get(term)+0.5)/(index.df.get(term)+0.5));
      score+=idf*freq*2.2/(freq+1.2*(0.25+0.75*p.length/index.avg));
    }
    return {name:p.name,number:p.number,text:p.text,score};
  }).filter(p=>p.score>0).sort((a,b)=>b.score-a.score).slice(0,4);
}

// Pairwise ranking of extractive answers. Features measure query overlap,
// ordering, specificity and whether the sentence supplies the requested type.
function answerFeatures(question,sentence) {
  const q=[...new Set(keywords(question))],s=keywords(sentence),seen=new Set(s);
  const hits=q.filter(word=>seen.has(word)).length;
  const ordered=q.length>1 && s.join(" ").includes(q.join(" "));
  const type=/\b(when|many|much|time|year)\b/i.test(question) ? /\d|monday|tuesday|wednesday|thursday|friday|saturday|sunday/i.test(sentence)
    : /\bwhere\b/i.test(question) ? /\b(at|in|near|beside|behind|inside|outside|under|on)\b/i.test(sentence) : false;
  return [hits/Math.max(1,q.length),Number(ordered),hits/Math.max(1,s.length),Number(type),Number(s.length>hits)];
}
const dot=(a,b)=>a.reduce((sum,x,i)=>sum+x*b[i],0);
function trainRanker() {
  const pairs=[
    ["Where is the lantern?","The lantern is on the pier.","The lantern glows."],
    ["When is the tour?","The tour begins at 9 am.","We offer a tour."],
    ["How many boats?","There are 5 boats.","The boats are blue."],
    ["Who leads the lab?","Ari leads the lab.","The lab is open."],
    ["What is the ink color?","Ink color is violet.","The color is red."],
    ["Which door opens?","The west door opens.","Door opens?"],
    ["Where is the hall?","The hall is in Elm Park.","The hall is old."],
    ["Who owns the van?","Mina owns the van.","The van is in the yard."],
    ["What is the project code?","The project code is Pine.","The project was named by a team of six designers last summer."]
  ];
  const weights=[0,0,0,0,0];
  const diffs=pairs.map(([q,yes,no])=>{
    const negative=answerFeatures(q,no);
    return answerFeatures(q,yes).map((v,i)=>v-negative[i]);
  });
  for(let epoch=0;epoch<80;epoch++) for (const diff of diffs) {
    const step=0.2/(1+Math.exp(dot(weights,diff)));
    diff.forEach((v,i)=>{weights[i]+=step*v;});
  }
  return weights;
}
let rankWeights;
function answerQuestion(index,query) {
  rankWeights??=trainRanker();
  const sources=retrieve(index,query),candidates=[];
  for (const source of sources) {
    for (const sentence of source.text.split(/(?<=[.!?])\s+/u)) {
      const features=answerFeatures(query,sentence);
      if (features[0]<0.65 || !features[4]) continue;
      candidates.push({sentence,source,score:dot(features,rankWeights)+Math.log1p(source.score)*0.1});
    }
  }
  return candidates.sort((a,b)=>b.score-a.score)[0]||null;
}

function mountDocuments() {
  let sources=[],index=indexSources([]),match=null;
  const reset=()=>{
    match=null;
    el("extract").textContent=el("draft").textContent="";
    el("evidence").replaceChildren();el("draftAnswer").disabled=true;
  };
  function replace(items) {
    const next=indexSources(items);
    sources=items;index=next;reset();
    el("sourceList").textContent=items.length ? items.map(x=>x.name).join(" · ")+" — "+index.passages.length+" passages" : "No documents in this tab.";
  }
  el("addSource").onclick=()=>{
    const name=el("sourceName").value.trim() || "Notes "+(sources.length+1);
    const text=el("sourceText").value.trim();
    if (!text) return notice("Paste text before adding a document.");
    try {replace([...sources,{name,text}]);el("sourceText").value=el("sourceName").value="";}
    catch(e){notice(e.message);}
  };
  el("sourceFiles").onchange=async event=>{
    const input=event.target,files=[...input.files];input.value="";
    if (files.length+sources.length>12 || files.reduce((n,f)=>n+f.size,0)>2000000) return notice("Choose up to 12 small UTF-8 documents.");
    try {
      const items=await Promise.all(files.map(async f=>({name:f.name,text:new TextDecoder("utf-8",{fatal:true}).decode(await f.arrayBuffer())})));
      replace([...sources,...items]);
    } catch(e) {notice(e.message);}
  };
  el("eraseSources").onclick=()=>{
    replace([]);el("sourceText").value=el("question").value=el("sourceName").value="";
  };
  el("docExample").onclick=()=>{
    if (sources.length && !confirm("Replace indexed documents with the example?")) return;
    replace([{name:"Harbor handbook",text:"The lighthouse opens at 9 am.\nThe ferry leaves from the east pier at 8 am."},
      {name:"Garden guide",text:"The greenhouse opens at noon. The orchid room is beside the pond."}]);
    el("question").value="Where is the orchid room?";el("askDocs").click();
  };
  el("question").oninput=reset;
  el("askDocs").onclick=()=>{
    reset();
    const query=el("question").value.trim();
    if (!query || !sources.length) return notice("Index a source and enter a question.");
    match=answerQuestion(index,query);
    if (!match) {el("extract").textContent="No close match. Try terms used in your documents.";return;}
    el("extract").textContent=match.sentence;
    const {name,number,text}=match.source;
    const cite=document.createElement("strong");
    cite.textContent=name+" · passage "+number;
    const quote=document.createElement("p");quote.textContent=text;
    el("evidence").append(cite,quote);el("draftAnswer").disabled=false;
  };
  el("draftAnswer").onclick=()=>{
    if (!match || busy || !modelWorker) return notice("Load a language model and finish other work before drafting.");
    const question=el("question").value.trim();
    busy=true;controls();el("draft").textContent="Generating…";
    modelWorker.postMessage({type:"ground",question,evidence:match.sentence});
  };
  globalThis.renderDraft=m=>{
    if (!match || match.sentence!==m.evidence || el("question").value.trim()!==m.question) return;
    el("draft").textContent=m.warning || "Generated draft · verify against the passage above\n"+m.text;
  };
}
if (typeof document!=="undefined") mountDocuments();


// Multinomial naive Bayes. The deterministic final fifth of each label is held out.
const CLASS_FORMAT="your-own-ai.naive-bayes.v1";
const classExample=[
  "Billing | card payment failed","Billing | card payment declined","Billing | refund my payment",
  "Billing | card charge issue","Billing | payment refund request",
  "Account | reset password please","Account | login password error","Account | cannot login",
  "Account | reset account password","Account | login reset request",
  "Shipping | track parcel","Shipping | delivery delay","Shipping | track delivery",
  "Shipping | parcel arrived late","Shipping | parcel delivery request"
].join("\n");
function trainClassifier(text) {
  if (typeof text!=="string" || text.length>200000) throw Error("Use at most 200,000 characters.");
  const groups=new Map();
  for (const [i,line] of text.split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    const split=line.indexOf("|"),label=line.slice(0,split).trim(),sample=line.slice(split+1).trim();
    if (split<1 || !label || label.length>48 || !termList(sample).length)
      throw Error("Line "+(i+1)+" needs Label | example text.");
    if (!groups.has(label)) groups.set(label,[]);
    groups.get(label).push(sample);
  }
  if (groups.size<2 || groups.size>32) throw Error("Use 2 to 32 labels.");
  const labels=[],holdout=[];
  for (const [label,samples] of groups) {
    if (samples.length<3) throw Error("Give "+label+" at least three examples.");
    const cut=samples.length-Math.ceil(samples.length/5);
    const tokens=samples.slice(0,cut).flatMap(termList);
    labels.push({label,documents:cut,terms:[...histogram(tokens)]});
    for (const sample of samples.slice(cut)) holdout.push({label,sample});
  }
  const classifier=readClassifier({format:CLASS_FORMAT,labels});
  const errors=[];
  for (const row of holdout) {
    const found=classify(classifier,row.sample);
    if (found.label!==row.label) errors.push({...row,prediction:found.label??"No match"});
  }
  return {classifier,accuracy:(holdout.length-errors.length)/holdout.length,count:holdout.length,errors};
}

function readClassifier(raw) {
  const fail=()=>{throw Error("Invalid Studio classifier file.");};
  if (raw?.format!==CLASS_FORMAT || !Array.isArray(raw.labels) || raw.labels.length<2 || raw.labels.length>32) fail();
  const names=new Set(),vocab=new Set(),rows=[];
  let documents=0,entries=0;
  for (const row of raw.labels) {
    if (!row || typeof row.label!=="string" || !row.label.trim() || row.label.length>48 ||
        names.has(row.label) || !Number.isInteger(row.documents) || row.documents<1 || row.documents>100000 ||
        !Array.isArray(row.terms) || !row.terms.length) fail();
    names.add(row.label);documents+=row.documents;
    let total=0;
    const counts=new Map();
    for (const pair of row.terms) {
      if (!Array.isArray(pair) || pair.length!==2) fail();
      const [word,count]=pair;
      if (typeof word!=="string" || !word || word.length>256 || counts.has(word) ||
          !Number.isInteger(count) || count<1 || count>200000 || ++entries>50000) fail();
      vocab.add(word);counts.set(word,count);total+=count;
    }
    rows.push({label:row.label,documents:row.documents,counts,total});
  }
  const data={format:CLASS_FORMAT,labels:rows.map(r=>({label:r.label,documents:r.documents,terms:[...r.counts]}))};
  return {data,rows,documents,vocab};
}

function classify(model,text) {
  const words=termList(text).filter(w=>model.vocab.has(w));
  if (!words.length) return {label:null,scores:[]};
  const scores=model.rows.map(row=>{
    let log=Math.log(row.documents/model.documents);
    for (const word of words) log+=Math.log(((row.counts.get(word)||0)+1)/(row.total+model.vocab.size));
    return {label:row.label,log};
  }).sort((a,b)=>b.log-a.log);
  const sum=scores.reduce((n,r)=>n+Math.exp(r.log-scores[0].log),0);
  for (const r of scores) r.score=Math.exp(r.log-scores[0].log)/sum;
  return {label:Math.abs(scores[0].log-scores[1].log)<1e-10?null:scores[0].label,scores};
}

function mountClassifier() {
  let activeClassifier;
  const clear=()=>{
    el("prediction").textContent=el("classScores").textContent="";
    el("exportClass").disabled=el("classify").disabled=!activeClassifier;
  };
  const describe=()=>{
    const c=activeClassifier;
    return c.rows.length+" classes · "+c.documents+" training rows · "+c.vocab.size+" terms";
  };
  el("classSample").onclick=()=>{
    if (el("labeled").value && !confirm("Replace labeled examples?")) return;
    el("labeled").value=classExample; el("unlabeled").value="track my parcel";
    el("fitClass").click();el("classify").click();
  };
  el("fitClass").onclick=()=>{
    try {
      const run=trainClassifier(el("labeled").value);
      activeClassifier=run.classifier;clear();
      el("classStats").textContent=describe()+" · "+(run.accuracy*100).toFixed(1)+"% on "+run.count+" held-out rows.";
      el("classErrors").textContent=run.errors.slice(0,8).map(r=>r.sample+" · expected "+r.label+" · got "+r.prediction).join("\n");
    } catch(error){notice(error.message);}
  };
  el("classify").onclick=()=>{
    if (!activeClassifier) return;
    const {label,scores}=classify(activeClassifier,el("unlabeled").value);
    el("prediction").textContent=label ?? "No clear match. Try words from the training examples.";
    el("classScores").textContent=scores.map(r=>r.label+" · "+(r.score*100).toFixed(1)+"%").join("\n");
  };
  el("unlabeled").oninput=clear;
  el("exportClass").onclick=()=>{
    if (!activeClassifier) return;
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob([JSON.stringify(activeClassifier.data)],{type:"application/json"}));
    a.download="studio-classifier.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),60000);
  };
  el("importClass").onchange=async event=>{
    const file=event.target.files[0];event.target.value="";
    if (!file) return;
    try {
      if (file.size>2*1024*1024) throw Error("Choose a classifier JSON under 2 MiB.");
      activeClassifier=readClassifier(JSON.parse(await file.text()));clear();
      el("classStats").textContent="Imported · "+describe();el("classErrors").textContent="";
    } catch(error){notice(error.message);}
  };
  el("clearClass").onclick=()=>{
    activeClassifier=null;clear();el("labeled").value=el("unlabeled").value="";
    el("classStats").textContent=el("classErrors").textContent="";
  };
}
if (typeof document!=="undefined") mountClassifier();

