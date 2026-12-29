# Your Own AI • Studio roadmap

The current release is [Studio 4.0](studio-4/README.md). See [release checks](studio-4/verification.md) for results and device limitations. The [Studio 3.0 plan](studio-3/README.md) and the original milestones below document earlier releases.

Help learners train, understand and reuse a small language model on their own device. Keep the first run simple. Preserve the GitHub Pages entry point, the offline HTML build, existing model files and the repository license.

## Delivery sequence

| Milestone | User outcome | Dependency |
| --- | --- | --- |
| [1 · Training and recovery](plan/01-engine.md) | Continue a run, train larger models, experiment with subwords and GPU | Existing CPU reference |
| [2 · Experiments](plan/02-experiments.md) | See what changed and inspect actual predictions | Model metadata and worker messages |
| [3 · Workspace](plan/03-workspace.md) | Manage local data and models, fine-tune and chat | Checkpoints and inspection |
| [4 · Distribution](plan/04-distribution.md) | Learn, share compatible models and use the studio offline | Stable formats and UI |

Commit the plan first. Ship coherent increments with tests and document verification in [the release checklist](plan/verification.md). Keep main usable between increments. If a change breaks the CPU path, revert the affected increment without rewriting history. Never use the user's private training data as sample material.

## Design boundaries

- A static, browser-first product with no mandatory service, account or subscription.
- Model quality depends on corpus and compute. Set expectations with measured losses and examples. Avoid promises of assistant-level reasoning.
- Keep optional features isolated. Storage failure must leave manual export available. A missing GPU must leave CPU training available.
- User-controlled sharing only. Curate contributions through repository review. No automatic uploads, public write endpoint or third-party model execution.
