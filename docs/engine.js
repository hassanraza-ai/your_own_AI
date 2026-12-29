/* A small, pre-normalized decoder with learned absolute positions. */
const FORMAT = "your-own-ai.transformer.v1";
const MAX_TEXT_BYTES = 8 * 1024 * 1024;
let modelSerial = 0;

function randomSource(seed) {
  let state = seed >>> 0;
  const next = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  next.state = () => state;
  return next;
}

const PREVIOUS_FORMAT="your-own-ai.transformer.v3";
const STUDIO_FORMAT="your-own-ai.transformer.v4";

// Float32 little-endian data stays compact even inside a portable JSON checkpoint.
function packFloats(values) {
  const bytes=new Uint8Array(values.length*4);
  const view=new DataView(bytes.buffer);
  for (let i=0;i<values.length;i++) view.setFloat32(i*4,values[i],true);
  const chunks=[];
  for (let i=0;i<bytes.length;i+=16384) chunks.push(String.fromCharCode(...bytes.subarray(i,i+16384)));
  return {f32:btoa(chunks.join(""))};
}
function unpackFloats(value,n) {
  if (typeof value?.f32!=="string" || value.f32.length!==4*Math.ceil(n*4/3)) throw Error("Invalid packed weights.");
  const raw=atob(value.f32);
  if (raw.length!==4*n) throw Error("Invalid packed weights.");
  const bytes=Uint8Array.from(raw,c=>c.charCodeAt(0)),view=new DataView(bytes.buffer);
  const result=new Float32Array(n);
  for (let i=0;i<n;i++) result[i]=view.getFloat32(4*i,true);
  return result;
}
const SUBWORD_FORMAT = "your-own-ai.transformer.v2";

// Each merge references earlier token IDs only. Zero is always unknown.
function mergePair(ids, a, b, replacement) {
  let n=0;
  for (let i=0;i<ids.length;i++) {
    if (ids[i]===a && ids[i+1]===b) { ids[n++]=replacement; i++; }
    else ids[n++]=ids[i];
  }
  return ids.subarray(0,n);
}

function encode(text,vocab,merges=[]) {
  const first=vocab.length-merges.length;
  const lookup=new Map(vocab.slice(0,first).map((c,i)=>[c,i+1]));
  let ids=Int32Array.from(text,c=>lookup.get(c) ?? 0);
  merges.forEach(([a,b],i)=>{ids=mergePair(ids,a,b,first+i+1);});
  return ids;
}

function prepare(text, validationPercent = FIELDS.validationPercent.default, context = CONFIG.context, mode="char", source=null, budget=32) {
  if (new TextEncoder().encode(text).length > MAX_TEXT_BYTES) throw Error("Choose a corpus under 8 MiB.");
  const chars=text.replace(/\r\n?/g,"\n");
  let length=0;
  for (const c of chars) length++;
  if (length<512) throw Error("Add at least 512 characters.");
  const split=Math.floor(length*(100-validationPercent)/100);
  let boundary=0, seen=0;
  for (const c of chars) { boundary+=c.length; if (++seen===split) break; }
  const left=chars.slice(0,boundary),right=chars.slice(boundary);
  const vocab=source ? source.vocab.slice() : [...new Set(left)];
  if (vocab.length<2 || vocab.length>VOCAB_LIMIT) throw Error("Use 2 to 8,192 distinct training characters.");
  const merges=source?.merges?.slice() || [];
  let train=encode(left,vocab,merges);
  if (!source && mode==="bpe") {
    // Fit on a bounded training prefix, then apply to the whole partition.
    let prefix=train.slice(0,65536);
    const known=new Set(vocab);
    while (vocab.length<VOCAB_LIMIT && merges.length<budget) {
      const counts=new Map();
      let best=2, pair;
      for (let i=1;i<prefix.length;i++) {
        const a=prefix[i-1],b=prefix[i],key=a*(VOCAB_LIMIT+1)+b;
        const count=(counts.get(key)||0)+1;
        counts.set(key,count);
        if (count<=best) continue;
        const word=vocab[a-1]+vocab[b-1];
        if (word.length<=16 && !known.has(word)) {best=count;pair=[a,b,word];}
      }
      if (!pair) break;
      const [a,b,word]=pair;
      merges.push([a,b]); known.add(word); vocab.push(word);
      prefix=mergePair(prefix,a,b,vocab.length);
      train=mergePair(train,a,b,vocab.length);
    }
  }
  const valid=encode(right,vocab,merges);
  if (Math.min(train.length,valid.length)<=context)
    throw Error("Each split needs "+(context+1)+" tokens. Add text, change the split or use characters.");
  if (source && !train.some(id=>id)) throw Error("No training tokens match this model.");
  return {vocab,merges,train,valid};
}

function sampleToken(logits,window,rng,temperature,topK,{topP=1,repetition=1,presence=0,frequency=0}) {
  const counts=new Map();
  for (const id of window) counts.set(id-1,(counts.get(id-1)||0)+1);
  const scores=Array.from(logits,(value,i)=>{
    const count=counts.get(i);
    if (!count) return value;
    return (value<0?value*repetition:value/repetition)-presence-frequency*count;
  });
  const ranked=Array.from(scores.keys()).sort((a,b)=>scores[b]-scores[a]);
  const best=ranked[0];
  if (!temperature) return {id:best,chance:1};
  const candidates=ranked.slice(0,topK || ranked.length);
  const p=candidates.map(i=>Math.exp((scores[i]-scores[best])/temperature));
  const threshold=topP*p.reduce((a,b)=>a+b,0);
  let mass=0,n=0;
  do {mass+=p[n++];} while (n<p.length && mass<threshold);
  let draw=rng()*mass;
  for(let i=0;i<n;i++) {
    draw-=p[i];
    if (draw<0 || i===n-1) return {id:candidates[i],chance:p[i]/mass};
  }
}

function stopBoundary(text,stops,final) {
  let cut=text.length,done=false;
  for (const stop of stops) {
    const i=text.indexOf(stop);
    if (i>=0) {cut=Math.min(cut,i);done=true;}
  }
  if (!done && !final) for (const stop of stops) {
    for(let i=1;i<stop.length;i++) if (text.endsWith(stop.slice(0,i))) cut=Math.min(cut,text.length-i);
  }
  return {text:text.slice(0,cut),done};
}

class Transformer {
  constructor(vocab, values, rng = Math.random, config = CONFIG) {
    this.config = config;
    this.vocab = vocab;
    this.merges = [];
    this.size = vocab.length + 1;
    this.weights = {};
    const scope = ++modelSerial;
    const add = (name, shape, init = "random") => {
      const n = shape.reduce((a,b) => a*b, 1);
      let data;
      if (values) {
        data = values[name];
        if (!Array.isArray(data)) data=unpackFloats(data,n);
        if (data.length !== n || !data.every(x => Number.isFinite(x) && Math.abs(x) <= 1e6))
          throw Error("Invalid or missing model weights: " + name);
      }
      this.weights[name] = tf.tidy(() => {
        let t;
        if (data) t = tf.tensor(data, shape);
        else if (init === "one") t = tf.ones(shape);
        else if (init === "zero") t = tf.zeros(shape);
        else t = tf.randomNormal(shape, 0, config.initialization ? Math.sqrt(2/(shape[0]+shape[1])) : 0.04, "float32", Math.floor(rng()*1e8));
        return tf.variable(t, true, scope + "/" + name);
      });
    };
    const {width:d,context:t,layers,expansion} = this.config;
    try {
      add("tokens",[this.size,d]); if (!config.position) add("positions",[t,d]);
      for (let i=0; i<layers; i++) {
        for (const norm of ["a","f"]) {
          add(i+norm+"Gain",[d],"one"); add(i+norm+"Bias",[d],"zero");
        }
        if (config.kind!=="mean") add(i+"qkv",[d,3*d]);
        add(i+"out",[d,d]);
        add(i+"up",[d,expansion*d]); add(i+"down",[expansion*d,d]);
      }
      add("gain",[d],"one"); add("bias",[d],"zero"); if (!config.tied) add("readout",[d,this.size]);
      if (values && Object.keys(values).length !== Object.keys(this.weights).length) throw Error("Unexpected model weights.");
    } catch (error) { this.dispose(); throw error; }
  }

  forward(tokens,view=null,training=null) {
    const w = this.weights;
    const [b,t] = tokens.shape;
    const {width:d,heads:h,layers} = this.config;
    const project = (x,m) => x.reshape([-1,m.shape[0]]).matMul(m).reshape([b,t,m.shape[1]]);
    const norm = (x,gain,bias) => {
      if (this.config.normalization) return x.mul(x.square().mean(-1,true).add(1e-5).rsqrt()).mul(gain).add(bias);
      const {mean,variance} = tf.moments(x,-1,true);
      return x.sub(mean).mul(variance.add(1e-5).rsqrt()).mul(gain).add(bias);
    };
    const positions=this.config.position ? tf.tensor2d(Float32Array.from({length:t*d},(_,i)=>{
      const angle=Math.floor(i/d)/Math.pow(10000,2*Math.floor((i%d)/2)/d);
      return i%2 ? Math.cos(angle) : Math.sin(angle);
    }),[t,d]) : w.positions.slice([0,0],[t,d]);
    let x=tf.gather(w.tokens,tokens).add(positions);
    const mask = tf.tensor2d(Float32Array.from({length:t*t},(_,i) => i%t > Math.floor(i/t) ? -1e9 : 0),[t,t]);
    for (let i=0; i<layers; i++) {
      const a = norm(x,w[i+"aGain"],w[i+"aBias"]);
      let joined;
      if (this.config.kind==="mean") {
        const average=tf.softmax(mask).expandDims(0).tile([b,1,1]);
        joined=tf.matMul(average,a);
      } else {
        const [q,k,v] = tf.split(project(a,w[i+"qkv"]),3,-1).map(
          z => z.reshape([b,t,h,d/h]).transpose([0,2,1,3]));
        const attn = tf.softmax(tf.matMul(q,k,false,true).mul(1/Math.sqrt(d/h)).add(mask));
        if (view && view.layer===i) {
          const n=Math.min(t,16);
          view.matrix=attn.slice([0,view.head,t-n,t-n],[1,1,n,n]).reshape([n,n]).arraySync();
        }
        joined = tf.matMul(attn,v).transpose([0,2,1,3]).reshape([b,t,d]);
      }
      x = x.add(project(joined,w[i+"out"]));
      const f = norm(x,w[i+"fGain"],w[i+"fBias"]);
      const z=project(f,w[i+"up"]);
      let hidden=this.config.activation===1 ? z.mul(0.5).mul(tf.erf(z.div(Math.SQRT2)).add(1))
        : this.config.activation===2 ? z.mul(z.sigmoid()) : z.relu();
      if (training?.dropout) hidden=tf.dropout(hidden,training.dropout,undefined,1+Math.floor(training.rng()*1e8));
      x=x.add(project(hidden,w[i+"down"]));
    }
    return project(norm(x,w.gain,w.bias),this.config.tied?w.tokens.transpose():w.readout);
  }

  inspect(prompt,layer=0,head=0) {
    const ids=Array.from(encode(prompt,this.vocab,this.merges).slice(-this.config.context));
    if (!ids.length) throw Error("Enter a prompt to inspect.");
    const view={layer,head,labels:ids.slice(-16).map(i=>this.vocab[i-1] ?? "⁇")};
    tf.tidy(()=>{
      const logits=this.forward(tf.tensor2d(ids,[1,ids.length],"int32"),view)
        .slice([0,ids.length-1,1],[1,1,this.vocab.length]).flatten();
      view.probabilities=Array.from(tf.softmax(logits).dataSync());
    });
    return view;
  }

  snapshot() {
    return Object.fromEntries(Object.entries(this.weights).map(([k,v]) => [k,Array.from(v.dataSync())]));
  }

  loss(data, offsets, evaluate=false, training=null) {
    const t = this.config.context;
    const read = delta => tf.tensor2d(Int32Array.from({length:offsets.length*t},
      (_,i) => data[offsets[Math.floor(i/t)] + i%t + delta]),[offsets.length,t],"int32");
    const logits = this.forward(read(0),null,training).reshape([-1,this.size]);
    const targets=read(1).flatten();
    const loss=tf.losses.softmaxCrossEntropy(tf.oneHot(targets,this.size),logits);
    return evaluate ? tf.stack([loss,logits.argMax(1).equal(targets).toFloat().mean()]) : loss;
  }

  dispose() { Object.values(this.weights).forEach(v => v.dispose()); }

  generate(prompt,count,temperature,rng = Math.random,topK = 0,onToken=null,options={}) {
    const tokens = Array.from(encode(prompt,this.vocab,this.merges));
    if (!tokens.length) throw Error("Enter a prompt to start generation.");
    let result = prompt;
    const stops=options.stops || [];
    if (options.sampleSeed>=0) rng=randomSource(options.sampleSeed);
    for (let i=0; i<count; i++) {
      const window = tokens.slice(-this.config.context);
      const logits = tf.tidy(() => this.forward(tf.tensor2d(window,[1,window.length],"int32"))
        .slice([0,window.length-1,1],[1,1,this.vocab.length]).dataSync());
      const {id,chance}=sampleToken(logits,window,rng,temperature,topK,options);
      tokens.push(id+1);result+=this.vocab[id];
      const visible=stopBoundary(result.slice(prompt.length),stops,i===count-1);
      if (visible.done) return prompt+visible.text;
      if (onToken) {
        const peak=Math.max(...logits);
        const raw=Array.from(logits,n=>Math.exp(n-peak));
        const sum=raw.reduce((a,b)=>a+b,0);
        onToken({index:i+1,result:prompt+visible.text,token:this.vocab[id],probability:raw[id]/sum,chance});
      }
    }
    return result;
  }
}

function restore(bundle,batchSize=1) {
  const modern=[STUDIO_FORMAT,PREVIOUS_FORMAT].includes(bundle?.format);
  const merges = modern || bundle?.format===SUBWORD_FORMAT ? bundle.merges : [];
  if (![FORMAT,SUBWORD_FORMAT,PREVIOUS_FORMAT,STUDIO_FORMAT].includes(bundle?.format) || !Array.isArray(merges) || merges.length>(modern?512:32) || (!modern && bundle.config?.expansion !== CONFIG.expansion)
      || !Array.isArray(bundle.vocab) || bundle.vocab.length < 2 || bundle.vocab.length > VOCAB_LIMIT
      || bundle.vocab.length-merges.length<2
      || !bundle.vocab.every((c,i) => {
        if (typeof c!=="string" || !c.length || c.length>16) return false;
        const j=i-bundle.vocab.length+merges.length;
        if (j<0) return Array.from(c).length===1;
        const pair=merges[j];
        return Array.isArray(pair) && pair.length===2 && pair.every(k=>Number.isInteger(k)&&k>0&&k<=i)
          && c===bundle.vocab[pair[0]-1]+bundle.vocab[pair[1]-1];
      })
      || new Set(bundle.vocab).size !== bundle.vocab.length || !bundle.weights || typeof bundle.weights !== "object")
    throw Error("Choose a model JSON exported by this studio.");
  const config = {...checkedValues(ARCH_KEYS,bundle.config), expansion:CONFIG.expansion};
  if (modern) Object.assign(config,checkedValues(DESIGN_KEYS,bundle.config));
  if (bundle.config.kind!==undefined) {
    if (bundle.config.kind!=="mean" || config.heads!==1 || (!modern && bundle.format!==SUBWORD_FORMAT))
      throw Error("Unsupported architecture.");
    config.kind="mean";
  }
  checkBudget(config,bundle.vocab.length,batchSize);
  const model=new Transformer(bundle.vocab,bundle.weights,Math.random,config);
  model.merges=merges;
  return model;
}
