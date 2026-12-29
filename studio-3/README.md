# Your Own AI Studio 3.0

Keep a first run as simple as selecting text and pressing Train. Give experienced users enough information to tune a model, understand resource use and reproduce an experiment. Preserve local training, the offline build, native JSON import and the GitHub Pages path.

## Delivery order

| Milestone | User outcome | Components |
| --- | --- | --- |
| [1. Measurement](01-measurement.md) | See what training costs and whether learning improves | Worker, metrics, hardware panel |
| [2. Training and model builder](02-training.md) | Tune architecture, control effort and recover a session | Settings, engine, trainer, preview |
| [3. Workspace](03-workspace.md) | Navigate, personalize and compare experiments | Dashboard, charts, library, coach |
| [4. Generation](04-generation.md) | Reproduce and steer completions and chat | Sampler, playground, inspector |
| [5. Desktop and release](05-release.md) | Run locally with optional OS measurements | Desktop launcher, offline packaging, tests |

Each milestone is integrated on main after its focused checks. Keep an audit trail in [verification](verification.md). Stage related edits together before advancing main. Preserve previous model files, user datasets, existing analytics controls and licensing. If a release regresses, restore affected files from the prior milestone and update the offline cache version. Never overwrite branch history.

## Success criteria

A learner can complete the tutorial, monitor a live run and export a portable checkpoint. An advanced user can preview costs, benchmark a configuration, pause and resume training, compare two saved runs, inspect their outputs, and export real measurements. Missing APIs have clear unavailable states. Hardware data and personal corpora stay local. No account or external AI service is required.
