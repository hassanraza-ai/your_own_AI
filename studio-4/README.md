# Your Own AI Studio 4.0

Keep a useful offline path on modest hardware. Add an explicit experimental path for higher capacity and separate lightweight tools for tasks where a small generative model is a poor fit.

| Order | Deliverable | Exit condition |
| --- | --- | --- |
| 1 | [Device profiles and scale](01-scale.md) | Small CPU runs stay available. Larger runs pass allocation guards and checkpoint tests. |
| 2 | [Streaming and acceleration](02-runtime.md) | Train from bounded data windows, handle accelerators and retain CPU recovery. |
| 3 | [Transfer learning](03-transfer.md) | Start with actual pretrained weights and verify selective updates. |
| 4 | [Document answers](04-documents.md) | Retrieve evidence, answer with citations and offer grounded generation. |
| 5 | [Classification](05-classification.md) | Train a supervised text classifier and evaluate held-out examples. |
| 6 | [Integration](06-release.md) | Ship complete browser, offline and desktop assets, documentation and test evidence. |

Commit this plan before code. Stage each coherent increment, inspect the diff and advance main without force. Preserve personal records and the existing gallery. Keep versioned imports readable and avoid changes to licensing or analytics. Record results in [verification](verification.md). Recover a faulty increment by restoring the previous files in a new commit and updating the cache.

## Product constraints

Keep training text, task data and weights local. No required account, hosted inference, paid API or automatic external model download. Explain when a selected accelerator needs an external runtime. Never assume that high device memory, WebGPU or durable storage is available. Clearly label estimates, known limits and experimental settings. Check quality with held-out or out-of-sample prompts where possible and distinguish memorization from generalization.
