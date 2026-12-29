// Both the form and the training worker use these limits and defaults.
const FIELDS = {
  steps: {label:"Training steps", min:10, max:2000, default:300},
  batchSize: {label:"Batch size", choices:[1,2,4,8], default:4},
  learningRate: {label:"Learning rate", min:0.0001, max:0.02, decimal:true, default:0.003},
  validationPercent: {label:"Validation share (%)", min:5, max:30, default:10},
  seed: {label:"Training seed", min:0, max:2147483647, default:42},
  context: {label:"Context (tokens)", choices:[8,16,24,32,48,64,96,128,256,512,1024,2048], default:24},
  width: {label:"Embedding width", choices:[16,32,48,64,96,128,192,256,320], default:32},
  heads: {label:"Attention heads", choices:[1,2,4], default:2},
  layers: {label:"Decoder blocks", choices:[1,2,3,4,6,8,10,12], default:2},
  temperature: {label:"Temperature", min:0, max:2, decimal:true, default:0.7},
  count: {label:"New tokens", min:1, max:512, default:96},
  topK: {label:"Top-k (0 = all)", min:0, max:8192, default:0}
};
function choice(label,names,hint,initial=0) {
  return {label,names,choices:names.map((_,i)=>i),default:initial,hint};
}
const DESIGN={
  expansion:{label:"Feed-forward multiplier",choices:[1,2,3,4],default:2,hint:"Hidden units per input feature."},
  activation:choice("Activation",["ReLU","GELU","SiLU"],"Nonlinearity in each block."),
  normalization:choice("Normalization",["Layer norm","RMS norm"],"Center and scale, or scale by root mean square."),
  position:choice("Position encoding",["Learned","Sinusoidal"],"Fixed positions use fewer weights."),
  initialization:choice("Initialization",["Normal · 0.04","Xavier normal"],"Starting scale of random weights."),
  tied:choice("Output weights",["Independent","Tie to embeddings"],"Reuse token embeddings to predict scores.")
};
const DESIGN_KEYS=Object.keys(DESIGN);
Object.assign(FIELDS,DESIGN,{
  dropout:{label:"Dropout",min:0,max:0.8,default:0,decimal:true,hint:"Randomly mask feed-forward units during training."},
  merges:{label:"BPE merge budget",min:0,max:512,default:32,hint:"Maximum additional vocabulary entries in BPE mode."}
});
const RUN_FIELDS={
  optimizer:choice("Optimizer",["Adam","AdamW","SGD","RMSProp"],"AdamW uses decoupled weight decay."),
  schedule:choice("Rate schedule",["Constant","Linear","Cosine"],"Decay reaches 10% of the peak after warmup."),
  warmup:{label:"Warmup steps",min:0,max:2000,default:0,hint:"Ramp up the rate from zero."},
  decay:{label:"Weight decay",min:0,max:1,decimal:true,default:0,hint:"Set above zero to regularize weights. Coupled L2 except for AdamW."},
  clip:{label:"Gradient clip",min:0,max:100,decimal:true,default:0,hint:"Maximum global norm. Zero disables clipping."},
  accumulation:{label:"Accumulate batches",choices:[1,2,4,8],default:1,hint:"Average this many batches per update."},
  epochs:{label:"Epoch equivalents",min:0,max:100,default:0,decimal:true,hint:"Random samples equal to N corpus lengths. Overrides steps, bounded to 10–2,000."},
  evaluateEvery:{label:"Validate every",min:1,max:500,default:10,hint:"Updates between evaluations."},
  saveEvery:{label:"Save every",min:1,max:2000,default:50,hint:"Checkpoint updates also evaluate validation loss."},
  patience:{label:"Early stop patience",min:0,max:2000,default:0,hint:"Stop after this many evaluations without improvement. Zero disables."},
  seconds:{label:"Time limit (s)",min:0,max:86400,default:0,hint:"Active time per session. Zero disables."},
  workload:choice("Workload",["Eco","Balanced","Performance","Custom"],"Adjust idle time between steps, not a CPU cap.",1),
  idle:{label:"Custom idle (ms)",min:0,max:2000,default:20,hint:"Sleep after each update in Custom mode."}
};
Object.assign(FIELDS,RUN_FIELDS);
const OPTIMIZER_KEYS = ["steps","batchSize","learningRate","validationPercent","seed","dropout","merges",...Object.keys(RUN_FIELDS)];
const ARCH_KEYS = ["context","width","heads","layers"];
const TRAIN_KEYS = [...OPTIMIZER_KEYS,...ARCH_KEYS,...DESIGN_KEYS];
const SAMPLING={
  topP:{label:"Top-p",min:0.01,max:1,decimal:true,default:1,hint:"Keep the smallest set reaching this probability mass."},
  repetition:{label:"Repetition penalty",min:1,max:3,decimal:true,default:1,hint:"Dampen scores of tokens in context. One disables."},
  presence:{label:"Presence penalty",min:-2,max:2,decimal:true,default:0,hint:"Subtract once for each seen token."},
  frequency:{label:"Frequency penalty",min:-2,max:2,decimal:true,default:0,hint:"Subtract per occurrence in context."},
  sampleSeed:{label:"Generation seed",min:-1,max:2147483647,default:-1,hint:"Use −1 for fresh randomness, zero or higher to repeat."}
};
Object.assign(FIELDS,SAMPLING);
const GENERATION_KEYS = ["temperature","count","topK",...Object.keys(SAMPLING)];
const defaultsFor = keys => Object.fromEntries(keys.map(k => [k,FIELDS[k].default]));
const CONFIG = Object.freeze({...defaultsFor(ARCH_KEYS), expansion:2});
const PRESETS = {
  balanced: {name:"Balanced", hint:"A starting point for a first training run on your own text.", values:{}},
  lite: {name:"Lite · low memory",hint:"Local CPU, short windows, one block and Eco pacing. Start here on a phone or older laptop.",
    values:{steps:60,batchSize:1,context:8,width:16,heads:1,layers:1,workload:0,expansion:1,evaluateEvery:20}},
  scale: {name:"Scale · experimental",hint:"About 1.2M parameters on a small alphabet. Benchmark before training. Can be slow on CPU.",
    values:{steps:100,batchSize:1,context:32,width:128,heads:4,layers:6,expansion:4,learningRate:0.001,evaluateEvery:25}},
  windowed: {name:"Long window · experimental",hint:"512 tokens with one attention head. Use at least 5,130 tokens with the default split.",
    values:{steps:50,batchSize:1,context:512,width:32,heads:1,layers:1}},
  quick: {name:"Quick experiment", hint:"A small, fast run for testing a dataset or a slower device.",
    values:{steps:100,batchSize:2,context:16,width:16,heads:1,layers:1}},
  extended: {name:"Longer context", hint:"Explore longer patterns in a larger corpus. Allow more CPU time.",
    values:{steps:600,learningRate:0.002,context:48,width:48}}
};
function presetValues(id) {
  return {...defaultsFor(TRAIN_KEYS),...PRESETS[id].values};
}
function checkedValues(keys,values) {
  const result = {};
  for (const key of keys) {
    const field = FIELDS[key], value = values?.[key];
    if (field.choices) {
      if (!field.choices.includes(value)) throw Error(field.label + " must be one of " + field.choices.join(", ") + ".");
    } else if (!Number.isFinite(value) || value < field.min || value > field.max || (!field.decimal && !Number.isInteger(value))) {
      throw Error(field.label + " must be " + (field.decimal ? "a number" : "a whole number") + " from " + field.min + " to " + field.max + ".");
    }
    result[key] = value;
  }
  return result;
}

function modelCost(config,vocab,mean=false) {
  const {width:d,layers:l,context:t,expansion:e,batchSize:b,heads:h}=config;
  const parameters=(vocab+1)*d*(config.tied?1:2)+(config.position?0:t*d)
    +l*(4*d+(mean?1:4)*d*d+2*e*d*d)+2*d;
  const work=b*t*(config.accumulation||1);
  const macs=work*(l*((mean?1:4)*d*d+2*e*d*d+(mean?1:2)*t*d)+(vocab+1)*d);
  const activationBytes=4*b*t*(vocab+1+l*(d*(6+e)+t*(mean?1:h)));
  return {parameters,weightBytes:4*parameters,trainingBytes:16*parameters+activationBytes*3,macs};
}

const VOCAB_LIMIT=8192;
const PARAMETER_LIMIT=10000000;
function checkBudget(config,vocab,batchSize=1) {
  const cost=modelCost({...config,batchSize},vocab,config.kind==="mean");
  if (cost.parameters>PARAMETER_LIMIT) throw Error("Above 10 million parameters. Reduce width, layers or vocabulary, or tie embeddings.");
  if (cost.trainingBytes>256*1048576) throw Error("Estimated working set exceeds 256 MiB. Lower batch size, context or head count.");
  return cost;
}
