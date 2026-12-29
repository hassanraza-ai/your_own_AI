# Release checklist

For each milestone, record the checks actually run, environment and remaining risks. Keep these checks reproducible from a clean checkout.

1. Run the Node model tests with the bundled TensorFlow.js. Include seeded training, resume, inspection and validation regressions.
2. Run the Python standalone build and verify its embedded worker and asset references. Serve docs locally and test sample → train → inspect → export → import → generate.
3. Exercise a second model, cancel a run, reload a saved dataset, resume a checkpoint, fine-tune and reset the conversation. Check that the previous model survives invalid input.
4. Try offline startup, disabled storage and unavailable WebGPU. On a supported GPU compare validation results and elapsed time with the same CPU settings.
5. Check keyboard navigation, narrow viewports, accessible labels and explicit data retention controls. Review gallery provenance and cache updates.
6. Verify changed paths and the GitHub branch head after each push. Record untested browser or hardware cases separately from passing automated checks.

## Implementation record

| Delivery | Head at integration | Evidence |
| --- | --- | --- |
| Roadmap | [d82998f](https://github.com/hassanraza-ai/your_own_AI/commit/d82998f960a49c5a8388d661d58d43a35d139dbf) | Plan and acceptance criteria committed before code |
| Training | [cd36b7b](https://github.com/hassanraza-ai/your_own_AI/commit/cd36b7b6dd0ac1f392062c656cfcf36ef1844b1d) | Six tests passed, including a seeded 20-step CPU run resumed at step 10 with maximum weight difference below 0.00001 |
| Experiments | [0f8dc3e](https://github.com/hassanraza-ai/your_own_AI/commit/0f8dc3e08126acef51c287ca1bdd5d502840c7e9) | Seven tests passed, including attention masking, normalized probabilities and immutable inspection |
| Workspace | [17abf50](https://github.com/hassanraza-ai/your_own_AI/commit/17abf50ed1fd08046f8c1cfa71455d98fe646a6b) | Eight tests passed, including causal mean and fine-tuning |
| Distribution | [c55cc30](https://github.com/hassanraza-ai/your_own_AI/commit/c55cc305af97abd2645cb80c8e8a641eb4496276) | Ten tests passed, including gallery, worker protocol and asset checks. All 25 changed files read back from GitHub matched the source used for testing. |

### Final verification

Thirteen automated tests passed using Node 24.24.0 and bundled TensorFlow.js 4.22.0 with CPU. The read-only workspace required an in-memory file adapter for Node and Python. Additional checks exercised workspace controls with test doubles, storage abort handling, cache routing and streamed token probabilities. The Python standalone builder produced a single HTML document. Both embedded application code and decoded worker compiled, with no external script or stylesheet tags.

### Device checks still open

The test harness simulated the controls, IndexedDB transaction failure and service worker fetch events. Chromium could not create its local profile and the cloud browser could not access the Pages origin. Live deployment, visual layout, keyboard interaction, browser storage persistence, installed offline launch and physical WebGPU performance remain unverified. CPU fallback was exercised without a GPU. No speedup claim is made.
