# 3.0 verification ledger

## Release checks

- Run the repository's Node tests and add focused regression coverage with each functional increment.
- Build standalone HTML. Parse the embedded worker, verify asset coverage and test the old and new model paths.
- Exercise controls and failure states with real browser testing when available. Distinguish isolated controller checks from browser results.
- Check local OS metrics, web-only fallbacks and no synthetic numbers in production.
- Verify the staged diff and main branch after each milestone. Record results, limitations and revision IDs here.

## Integration ledger

| Milestone | Revision on main | Focus |
| --- | --- | --- |
| Modular plan | [af0c76a](https://github.com/hassanraza-ai/your_own_AI/commit/af0c76a99dd1ac112a0dedb9f172f55d4c960087) | Seven planning files before implementation |
| Measurements | [cf9b524](https://github.com/hassanraza-ai/your_own_AI/commit/cf9b524c0075ff30effcce9c2cc77b0d54b01bb3) | 14 tests, including target count, tensor memory, accuracy and model footprint |
| Architecture | [10a2f78](https://github.com/hassanraza-ai/your_own_AI/commit/10a2f7813648b2b5a2c74b9041627ce879d1b932) | 15 tests, including parameter estimates and v3 reload |
| Training | [153069f](https://github.com/hassanraza-ai/your_own_AI/commit/153069f930809a9105dc0f6a399674d5b398e61a) | 17 tests, including resume across four optimizers, pause, manual save, finish and isolated benchmark |
| Workspace | [ed3cc31](https://github.com/hassanraza-ai/your_own_AI/commit/ed3cc3135c49f5c21b875d58e0a501a7641af511) | 18 tests, including coaching and shell integrity |
| Sampling | [656f638](https://github.com/hassanraza-ai/your_own_AI/commit/656f638d58e9f743772590a4cd422c77691b0fc0) | 19 tests, including repeats, penalties, stop boundaries and seeded generation |
| Desktop | [e637a29](https://github.com/hassanraza-ai/your_own_AI/commit/e637a2972d5e943b753e2707b615c0b2c66cfd03) | Three Python tests for live psutil reads, access checks and assets |
| Integration | [25af7c0](https://github.com/hassanraza-ai/your_own_AI/commit/25af7c0f890c86f5aed2eea350705811a8967583) | 21 JavaScript and three Python tests, including preset reuse, archiving and early stopping |

## Release verification

The read-only development workspace used an in-memory file adapter. Node 24.24.0 ran the JavaScript suites with the repository's TensorFlow.js CPU runtime. Python 3.12.16 and psutil 7.2.2 ran the desktop tests. All 24 passed. The Python standalone build produced a single document. The embedded application and decoded worker compiled and there were no external script or link tags. The browser tests use simulated controls, storage and worker messages. Python tests use direct HTTP handler calls and actual OS samples.

To reproduce from a checkout, run `node --test tests/*.cjs`, `python3 tests/desktop.py` with psutil installed, then `python3 scripts/standalone.py studio.html`.

## Device checks

Browser access to the published origin was unavailable and the cloud workspace could not create a local Chromium profile. Live Pages publication, rendered layout on desktop and mobile, actual browser storage, installed offline updates, real WebGPU performance and end-to-end launcher navigation remain unverified. The launcher targets desktop Python with a local browser. No installer or native executable is distributed.
