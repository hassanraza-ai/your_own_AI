# Developer guide

Serve with `python3 -m http.server 8000 --directory docs`. Run `node --test tests/*.cjs` on Node 22+ and build a standalone file with `python3 scripts/standalone.py studio.html`. No dependency installation is required.

## Modules

- settings.js defines bounds, numeric presets and validation. app.js owns UI state, progress and the active worker. workspace.js binds the library, chat, tutorial and gallery. Keep these classic scripts in the order used by index.html and the bundler.
- storage.js wraps IndexedDB. Keys are “latest”, “Dataset · name” and “Model · name”. A single recovery slot contains the latest weights, Adam iteration and moments, sampler state, split settings, history, best weights and SHA-256 of normalized input. Text is stored only with Save dataset. Browser storage is shared by origin, including other projects on the same Pages origin.
- engine.js implements tokenization, decoder layers, generation and restore. Worker training uses random contiguous windows, Adam and fixed validation positions. The step-zero baseline is excluded from best trained weights. The UI keeps the old worker until a new model is ready.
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

Inputs are UTF-8, at most 8 MiB, with at least 512 Unicode code points after newline normalization. Split before encoding. BPE learns up to 32 non-overlapping pair replacements using frequency counts over a prefix of 65,536 initial tokens. The vocabulary ceiling is 2,048 including merges. Each split must have more tokens than context. The training memory guard estimates activation sizes and cannot guarantee device capacity.

For QA and deployment see [verification](plan/verification.md). Use Pages from main /docs. Test explicit GPU selection on a supported secure origin. Inference returns to CPU. A failed accelerator attempt restarts from the supplied starting state, so compare end-to-end time including that cost.
