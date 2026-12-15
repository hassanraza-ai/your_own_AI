/* A small, pre-normalized decoder with learned absolute positions. */
const FORMAT = "your-own-ai.transformer.v1";
const MAX_TEXT_BYTES = 2 * 1024 * 1024;
let modelSerial = 0;

function randomSource(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function prepare(text, validationPercent = FIELDS.validationPercent.default, context = CONFIG.context) {
  if (new TextEncoder().encode(text).length > MAX_TEXT_BYTES) throw Error("Choose a corpus under 2 MiB.");
  const chars = Array.from(text.replace(/\r\n?/g, "\n"));
  if (chars.length < 512) throw Error("Add at least 512 characters so there is enough text to train and validate.");
  const split = Math.floor(chars.length * (100-validationPercent)/100);
  if (chars.length - split <= context || split <= context)
    throw Error("Each split needs at least " + (context+1) + " characters. Add text, shorten the context, or raise the validation share.");
  const vocab = [...new Set(chars.slice(0, split))];
  if (vocab.length < 2) throw Error("Include at least two distinct training characters.");
  if (vocab.length > 2048) throw Error("This trainer supports up to 2,048 distinct training characters.");
  const ids = new Map(vocab.map((c, i) => [c, i + 1]));
  const encode = part => Int32Array.from(part, c => ids.get(c) ?? 0);
  return {vocab, train: encode(chars.slice(0, split)), valid: encode(chars.slice(split))};
}

class Transformer {
  constructor(vocab, values, rng = Math.random, config = CONFIG) {
    this.config = config;
    this.vocab = vocab;
    this.size = vocab.length + 1;
    this.weights = {};
    const scope = ++modelSerial;
    const add = (name, shape, init = "random") => {
      const n = shape.reduce((a,b) => a*b, 1);
      let data;
      if (values) {
        data = values[name];
        if (!Array.isArray(data) || data.length !== n || !data.every(x => Number.isFinite(x) && Math.abs(x) <= 1e6))
          throw Error("Invalid or missing model weights: " + name);
      }
      this.weights[name] = tf.tidy(() => {
        let t;
        if (data) t = tf.tensor(data, shape);
        else if (init === "one") t = tf.ones(shape);
        else if (init === "zero") t = tf.zeros(shape);
        else t = tf.randomNormal(shape, 0, 0.04, "float32", Math.floor(rng()*1e8));
        return tf.variable(t, true, scope + "/" + name);
      });
    };
    const {width:d,context:t,layers,expansion} = this.config;
    try {
      add("tokens",[this.size,d]); add("positions",[t,d]);
      for (let i=0; i<layers; i++) {
        for (const norm of ["a","f"]) {
          add(i+norm+"Gain",[d],"one"); add(i+norm+"Bias",[d],"zero");
        }
        add(i+"qkv",[d,3*d]); add(i+"out",[d,d]);
        add(i+"up",[d,expansion*d]); add(i+"down",[expansion*d,d]);
      }
      add("gain",[d],"one"); add("bias",[d],"zero"); add("readout",[d,this.size]);
      if (values && Object.keys(values).length !== Object.keys(this.weights).length) throw Error("Unexpected model weights.");
    } catch (error) { this.dispose(); throw error; }
  }

  forward(tokens) {
    const w = this.weights;
    const [b,t] = tokens.shape;
    const {width:d,heads:h,layers} = this.config;
    const project = (x,m) => x.reshape([-1,m.shape[0]]).matMul(m).reshape([b,t,m.shape[1]]);
    const norm = (x,gain,bias) => {
      const {mean,variance} = tf.moments(x,-1,true);
      return x.sub(mean).mul(variance.add(1e-5).rsqrt()).mul(gain).add(bias);
    };
    let x = tf.gather(w.tokens,tokens).add(w.positions.slice([0,0],[t,d]));
    const mask = tf.tensor2d(Float32Array.from({length:t*t},(_,i) => i%t > Math.floor(i/t) ? -1e9 : 0),[t,t]);
    for (let i=0; i<layers; i++) {
      const a = norm(x,w[i+"aGain"],w[i+"aBias"]);
      const [q,k,v] = tf.split(project(a,w[i+"qkv"]),3,-1).map(
        z => z.reshape([b,t,h,d/h]).transpose([0,2,1,3]));
      const attn = tf.softmax(tf.matMul(q,k,false,true).mul(1/Math.sqrt(d/h)).add(mask));
      const joined = tf.matMul(attn,v).transpose([0,2,1,3]).reshape([b,t,d]);
      x = x.add(project(joined,w[i+"out"]));
      const f = norm(x,w[i+"fGain"],w[i+"fBias"]);
      x = x.add(project(project(f,w[i+"up"]).relu(),w[i+"down"]));
    }
    return project(norm(x,w.gain,w.bias),w.readout);
  }

  snapshot() {
    return Object.fromEntries(Object.entries(this.weights).map(([k,v]) => [k,Array.from(v.dataSync())]));
  }

  loss(data, offsets) {
    const t = this.config.context;
    const read = delta => tf.tensor2d(Int32Array.from({length:offsets.length*t},
      (_,i) => data[offsets[Math.floor(i/t)] + i%t + delta]),[offsets.length,t],"int32");
    const logits = this.forward(read(0)).reshape([-1,this.size]);
    return tf.losses.softmaxCrossEntropy(tf.oneHot(read(1).flatten(),this.size),logits);
  }

  dispose() { Object.values(this.weights).forEach(v => v.dispose()); }

  generate(prompt,count,temperature,rng = Math.random,topK = 0) {
    const ids = new Map(this.vocab.map((c,i) => [c,i+1]));
    const tokens = Array.from(prompt, c => ids.get(c) ?? 0);
    if (!tokens.length) throw Error("Enter a prompt to start generation.");
    let result = prompt;
    for (let i=0; i<count; i++) {
      const window = tokens.slice(-this.config.context);
      const logits = tf.tidy(() => this.forward(tf.tensor2d(window,[1,window.length],"int32"))
        .slice([0,window.length-1,1],[1,1,this.vocab.length]).dataSync());
      let id = logits.indexOf(Math.max(...logits));
      if (temperature > 0) {
        const peak = logits[id];
        const probs = logits.map(n => Math.exp((n-peak)/temperature));
        if (topK > 0 && topK < logits.length) {
          const ranked = Array.from(logits.keys()).sort((a,b) => logits[b]-logits[a]);
          for (const excluded of ranked.slice(topK)) probs[excluded] = 0;
        }
        let draw = rng()*probs.reduce((sum,n) => sum+n,0);
        for (let j=0; j<probs.length; j++) { draw -= probs[j]; if (draw < 0) { id=j; break; } }
      }
      tokens.push(id+1); result += this.vocab[id];
    }
    return result;
  }
}

function restore(bundle) {
  if (bundle?.format !== FORMAT || bundle.config?.expansion !== CONFIG.expansion
      || !Array.isArray(bundle.vocab) || bundle.vocab.length < 2 || bundle.vocab.length > 2048
      || !bundle.vocab.every(c => typeof c === "string" && Array.from(c).length === 1)
      || new Set(bundle.vocab).size !== bundle.vocab.length || !bundle.weights || typeof bundle.weights !== "object")
    throw Error("Choose a model JSON exported by this studio.");
  const config = {...checkedValues(ARCH_KEYS,bundle.config), expansion:CONFIG.expansion};
  return new Transformer(bundle.vocab,bundle.weights,Math.random,config);
}
