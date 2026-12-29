# Developer guide

Serve with `python3 -m http.server 8000 --directory docs`. Run `node --test tests/*.cjs` on Node 22+ and build a standalone file with `python3 scripts/standalone.py studio.html`. No dependency installation is required.

## Modules

- settings.js defines bounds, numeric presets and validation. app.js owns UI state, progress and the active worker. workspace.js binds the library, chat, tutorial and gallery. Keep these classic scripts in the order used by index.html and the bundler.
- storage.js wraps IndexedDB. Keys are “latest”, “Dataset · name” and “Model · name”. A single recovery slot contains the latest weights, optimizer iteration and slots, sampler state, split settings, history, best weights and SHA-256 of normalized input. Text is stored only with Save dataset. Browser storage is shared by origin, including other projects on the same Pages origin.
- engine.js implements tokenization, decoder layers, generation and restore. Worker training uses random contiguous windows, configurable optimizers and fixed validation positions. The step-zero baseline is excluded from best trained weights. The UI keeps the old worker until a new model is ready.
- The service worker caches an exact allowlist in its project scope. Change the version in sw.js with every shell update. Close old tabs to activate a new worker. Keep analytics, user records, and remote libraries outside this cache. File builds use an embedded worker and wiki. Browser storage for file URLs depends on browser policy.

## Inference in another page

Copy vendor/tf.min.js, settings.js and engine.js from docs and load them as classic scripts in that order. Follow the repository and dependency licenses. The example assumes a same-origin JSON file.

```js
async function complete(prompt) {
  const response = await fetch("./your-own-ai.model.json");
  if (!response.ok) throw Error("Model unavailable");
  const model = restore(await response.json());
  try {
    return model.generate(prompt, 48, 0.7, Math.random, 5);
  } finally {
    model.dispose();
  }
}
```

For a responsive page use worker.js instead. Send {type:"load", json} with a JSON string, await type "model", then send {type:"generate", prompt, settings:{temperature:0.7, count:48, topK:5}}. The generated response includes the original prompt. Handle type "error" and terminate idle workers. For inspection send {type:"inspect", prompt, layer:0, head:0}.

## Formats and limits

v1 holds character transformers. v2 adds ordered BPE merge ID pairs and optional config.kind "mean". Each base character has ID 1 onward. Every pair refers only to earlier IDs. ID zero is unknown and excluded from generation. Weights are flat finite arrays checked against the architecture. File import is limited to 32 MiB. Training metadata is informational. Keep optimizer state outside inference exports.

Inputs are UTF-8, at most 8 MiB, with at least 512 Unicode code points after newline normalization. Split before encoding. BPE learns up to 128 (32 by default) non-overlapping pair replacements using frequency counts over a prefix of 65,536 initial tokens. The vocabulary ceiling is 2,048 including merges. Each split must have more tokens than context. The training memory guard estimates activation sizes and cannot guarantee device capacity.

For QA and deployment see [verification](studio-3/verification.md). Use Pages from main /docs. Test explicit GPU selection on a supported secure origin. Inference returns to CPU. A failed accelerator attempt restarts from the supplied starting state, so compare end-to-end time including that cost.

## Studio 3.0 implementation notes

The training worker loads settings and engine after the bundled runtime. In the main document, settings → storage → app → gallery → workspace → monitor → studio is the dependency order. monitor.js binds feature-detected measurements. studio.js manages browser preferences, the local coach, charts, reports and opt-in archives. Add new dependencies to index.html, sw.js, standalone.py, the desktop asset allowlist and the shell tests.

### Versioned weights

The new your-own-ai.transformer.v3 format persists expansion, activation, normalization, position, initialization and tied embeddings as validated numeric fields. Read their mappings in DESIGN in settings.js. The default attention model retains learned positions and independent readout. Tied models reuse the transposed token matrix. Sinusoidal models omit position weights. Dropout masks feed-forward activations during training only. v1 and v2 use their original defaults. The extension to generate takes an optional callback after topK and an optional trailing object with topP, repetition, frequency, presence, sampleSeed and stops. Score penalties use the recent context, followed by temperature, top-k and nucleus sampling. Generation reports original and filtered probabilities separately.

### Measurement definitions

- A training target is a position in a sampled window. One update processes context × batch size × accumulation targets. Corpus equivalents divide the cumulative count by the encoded training length. Random windows overlap.
- The monitor measures recent mean batch cross-entropy, eight held-out windows, held-out top-1 accuracy including unknown IDs, perplexity exp(loss), and validation minus training loss. Compare results with the same tokenizer and split.
- Gradient L2 is measured on the accumulated update before clipping. Weight L2 follows the update. Timings use performance.now and exclude explicit pause intervals. Rate uses completed updates since the current session began, including workload delays. At resume, the elapsed clock restarts and cumulative step numbers continue.
- The estimate counts float32 parameters, four parameter-sized allocations and an approximate activation allowance. The work estimate covers dominant forward matrix multiplies. The training allocator, browser, snapshots, scratch buffers and memory duplication can raise actual peaks. Tracked tensor bytes are sampled after evaluation and may be marked approximate by TensorFlow.js.
- IndexedDB stores Preset/ and Run/ records alongside the original keys. Run archives include the portable model and generated examples. Dataset fingerprints remain in the recovery and comparison records. Reports exclude model weights. localStorage stores only layout preferences for this feature.

### Execution and recovery

A control message has type control and action pause, continue, stop or save. Commands apply at update boundaries. A pause, stop or checkpoint may cause an extra validation. The best checkpoint uses minimum evaluated validation loss after step zero. Periodic checkpoints contain the latest weights and the best weights, optimizer slots, validation history, sampler state, patience and dataset fingerprint. An AdamW step decouples weight decay. Adam, RMSProp and SGD apply an L2 term when decay is positive. Setting decay to zero makes AdamW equivalent to Adam. Workloads insert 40 ms (Eco), 4 ms (Balanced), occasional event-loop yields (Performance), or a user-specified delay.

### Desktop path

scripts/desktop.py serves allowlisted paths on 127.0.0.1. Each process generates a new session key included in the local HTML. The sample endpoint checks the Host header and session key and returns CPU percentage over 150 ms plus virtual memory total, available and percent from psutil. The page polls every two seconds while visible. No service worker or analytics is loaded by the launcher. Run python3 tests/desktop.py with psutil installed. Use a dedicated port, close the server after use and avoid forwarding the port.

### Maximum supported configuration

The current ceiling is **849,792 trainable parameters** for the attention decoder. Select context 128, width 96, four blocks, four heads, expansion 4, learned positions and independent output weights. Use a training vocabulary of 2,048 plus the reserved unknown ID. Fewer symbols mean fewer parameters. The number of heads changes attention memory without changing the parameter count at fixed width. The activation guard accepts batch 1 or 2 at these settings with four heads. Batch 4 exceeds the guard.

| Component | Parameters |
| --- | ---: |
| Token and output matrices, 2 × 2,049 × 96 | 393,408 |
| Position matrix, 128 × 96 | 12,288 |
| Four blocks including norms, 4 × (12 × 96² + 4 × 96) | 443,904 |
| Final normalization | 192 |
| **Total** | **849,792** |

Float32 weights occupy 3,399,168 bytes (3.24 MiB). A portable JSON file is larger. Optimizer state, activations, snapshots and browser overhead require additional memory. The input ceiling is 8 MiB of UTF-8 text per run. Training can process up to 2,000 optimizer steps per run, and fine-tuning starts a fresh optimizer. At the maximum sequence length the model sees only 128 tokens at once.

To exercise the ceiling, run `YOAI_MAX=1 node --test tests/examples.cjs` on a POSIX shell. This uses an artificial alphabet of 2,048 symbols and a batch size of one. It checks capacity and numerical stability for ten steps. It provides no evidence of language quality.
