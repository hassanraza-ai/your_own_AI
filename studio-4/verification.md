# Studio 4.0 release record

## Milestones on main

Each link points to the last commit of a group. The development branch was advanced in file-sized commits and main was updated after checking the group.

| Revision | Change |
| --- | --- |
| [0414932](https://github.com/hassanraza-ai/your_own_AI/commit/0414932ef09f7a41e0a60608193ce91315ee9838) | Modular plan before implementation |
| [3bcff60](https://github.com/hassanraza-ai/your_own_AI/commit/3bcff606ccc217ea38ce771cde43f72d8ad74035) | Lite, experimental sizes, budget checks and v4 weights |
| [677956f](https://github.com/hassanraza-ai/your_own_AI/commit/677956f5948206a4eefc0e7be39d3a7c00ba4c04) | Streaming UTF-8 worker and batched accelerator measurements |
| [3168a8b](https://github.com/hassanraza-ai/your_own_AI/commit/3168a8bc624bb9da2ba9832bde36acaae745c3b2) | Native pretrained checkpoint and partial fine-tuning |
| [8f80405](https://github.com/hassanraza-ai/your_own_AI/commit/8f804052080b8d78ae60d09d95e8d0c19efbd6ab) | Local document search, cited extracts and optional generation |
| [ff53036](https://github.com/hassanraza-ai/your_own_AI/commit/ff530364a5a13014f2b189bc385a6c211e0f9739) | Classifier training, evaluation and portable JSON |
| [ed904a1](https://github.com/hassanraza-ai/your_own_AI/commit/ed904a1d886cf0fa83e00879a6e377e5db642197) | Recovery, fallback and controller checks |
| [411178f](https://github.com/hassanraza-ai/your_own_AI/commit/411178f41954d5018bb181a8f6f8c338e0c8b61c) | Transfer allocation checks and larger CPU fixtures |
| [445a9bd](https://github.com/hassanraza-ai/your_own_AI/commit/445a9bddfddfd2ac92ceafc006beaeeb9eb00e5c) | Run history with optional previews |
| [1ba7b96](https://github.com/hassanraza-ai/your_own_AI/commit/1ba7b967e9922a6f53c79181afe5003af3c119f7) | Studio 4.0 shell, manifest, guides and gallery |

## Reproduce from a checkout

Use Node 22+, Python 3.10+ and psutil for desktop checks. The slow tests can take several minutes. Run the following on a POSIX shell.

```sh
node --test tests/*.cjs
YOAI_SAMPLE=1 YOAI_MAX=1 YOAI_SCALE=1 node --test tests/*.cjs
python3 tests/desktop.py
python3 scripts/standalone.py studio.html
python3 -m http.server 8000 --directory docs
```

## Observed results

The final run enabled all three slow-test switches. **41 JavaScript tests passed with zero failures and zero skips** in about 184 seconds. **Three Python desktop tests passed**. The standalone builder produced a single HTML document with no external script or stylesheet references. Both embedded worker and app scripts compiled.

The read-only environment used an in-memory file adapter for the repository sources, Node test modules, Python launcher tests and standalone builder. TensorFlow.js CPU training used the actual bundled runtime. Controller tests used simulated browser controls, workers and records. The Python tests exercised the launcher handlers and psutil without opening a desktop browser.

- The original sample completed “The night train stops at the river.” All 116 gallery fixtures produced their expected completions. The former 849,792-parameter configuration completed ten CPU updates.
- Lite trained and resumed a multi-block stream on CPU, detecting changes to the source and falling back when the simulated worker lacked WebGPU. The test includes invalid UTF-8, a boundary through a multi-byte character and a symbol confined to validation. The file limit of 512 MiB is a guard. The fixtures used smaller files.
- The Scale configuration with eight tokens, ten updates and an alphabet of six symbols trained **1,185,792 parameters** on CPU. The v4 JSON was about 6.33 MB and reloaded for generation. A separate small decoder completed ten updates with a **512-token context**. The 1,024 and 2,048 settings passed preparation and budget checks.
- The allocation test counted **9,999,872 parameters**. A separate CPU run trained all of them for ten steps. The final mean training loss was 8.668 and validation loss was 8.436. JSON size was 53,352,585 bytes. This synthetic test checks capacity and numerical stability. It provides no evidence of fluent language generation. Other hardware, longer contexts or different optimizers can exhaust memory.
- The support model changed all six routes with only 400 trainable parameters. Tests compared frozen weights, resumed optimizer slots, and checked that the last-block strategy keeps tied embeddings unchanged. This demonstrates adaptation on six known keywords.
- Document search selected the orchid sentence from the Garden guide and rejected an unrelated query. The worker refused an oversized draft request. The classifier held out three of 15 rows and classified all three correctly. Unknown-only inputs and tied scores produced no match. The tests also exercise malformed files, label imbalance, mistakes and JSON reload. A larger independent dataset would be necessary for a reliable quality estimate.

## Reproduce the near-limit training run

Use a machine with substantial free RAM. Paste the following into a Node 22+ REPL at the project root. The CPU test uses SGD to keep optimizer memory low. A different optimizer may consume additional memory. The character sequence repeats twice and is not a language benchmark.

```js
const fs = require("node:fs")
const vm = require("node:vm")
const tf = require("./docs/vendor/tf.min.js")
const source = ["settings","engine","worker"].map(name =>
  fs.readFileSync("docs/"+name+".js","utf8")).join("\n")
const api = vm.runInNewContext(source+"\n;({train,presetValues})", {
  tf, atob, btoa, crypto:globalThis.crypto, self:{crypto:globalThis.crypto},
  performance, TextEncoder, TextDecoder, Int32Array, Float32Array,
  importScripts(){}, postMessage(){}
})
const settings = {...api.presetValues("lite"), width:256, layers:10,
  expansion:4, steps:10, optimizer:2, learningRate:0.001, workload:2}
const text = Array.from({length:4145}, (_,i) =>
  String.fromCodePoint(0x4e00+i)).join("").repeat(2)
const model = await api.train({settings,text})
console.log(model.training.history.at(-1), JSON.stringify(model).length)
```

## Device and deployment follow-up

- On a low-memory phone or laptop, choose Lite and benchmark a small corpus. Check responsiveness, cancellation and download. Measure device memory independently where possible. Estimated costs can be lower than peak usage.
- On a WebGPU-compatible device, explicitly choose the accelerator and compare throughput with CPU on the same input. Verify fallback after blocking the optional backend. No physical GPU speedup was measured here.
- Install the offline app, close prior tabs, disconnect, and reload. Try the gallery, document lookup and classification. Verify the desktop launcher in a real browser with host readings and storage enabled.
- GitHub reported a [successful Pages deployment](https://github.com/hassanraza-ai/your_own_AI/actions/runs/52497173698) for the 4.0 shell and guides. All 33 changed files at that revision matched the working copies. A live browser visit and installation were unavailable here. Check [the studio](https://hassanraza-ai.github.io/your_own_AI/) for the 4.0 label and close older tabs if the prior service worker is still active.
