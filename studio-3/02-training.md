# 2 · Training and model builder

## Architecture

Retain transformer and causal mean, context, embedding width, decoder depth and attention heads. Add feed-forward expansion, ReLU/GELU/SiLU, dropout during training, alternate normalization and positions, initialization choices, optional tied embeddings and BPE vocabulary control. Persist inference-relevant choices in a versioned format. Reject unknown shapes, invalid merges or unsupported enums and retain v1/v2 import.

Build a live diagram and cost preview with vocabulary assumptions, parameter count, weight footprint, training memory estimate, work estimate and device warnings. Benchmark the selected configuration on a short disposable run. Never replace the working model, recovery slot or history with a benchmark.

## Optimization and recovery

Offer Adam, AdamW, SGD and RMSProp, weight decay, clipping, gradient accumulation, warmup and rate schedules. Offer update and epoch budgets, validation cadence, checkpoint interval, patience and active time limit. Explain random-window epoch equivalents. Enforce safe bounds before expensive computation. Keep evaluation deterministic and use held-out loss for selection.

Make pause, continue, manual checkpoint, graceful stop and cancellation distinct. Yield to the worker event loop. Keep model weights, optimizer state, RNG state, history, validation best and data identity together for recovery. Support the existing Adam slot format or explicitly explain any incompatibility. Eco, Balanced, Performance and Custom regulate cooperative idle time. No promise of OS-level utilization limits.

## Acceptance

Round-trip old and new architectures, validate all optimizers, compare interrupted and uninterrupted training, and test unsupported settings. Verify pause and checkpoint handling, early exits and recovery with the wrong corpus. Compare actual and estimated parameter counts.
