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
const rankWeights=trainRanker();
function answerQuestion(index,query) {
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
