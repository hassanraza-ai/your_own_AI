# 1 · Measurement

## Data contract

The worker owns training measurements. Send numeric samples at evaluation boundaries with optimizer step, elapsed active time, recent average train loss, validation loss, best step, current learning rate and tokens processed. Calculate validation accuracy from held-out next-token predictions. Perplexity is exp(validation loss). Gap is validation minus recent training loss. Report gradient and weight L2 norms with a clear sampling point.

Calculate updates per second, tokens per second, milliseconds per update and ETA from completed work. Count accumulation and actual batch sizes. Distinguish sampled tokens divided by training length from unique data coverage. Mark an elapsed-time or pause gap correctly. Preserve a bounded series suitable for charts and CSV.

## Resource panel

Show active backend, tensor count and tracked bytes from the training worker. Surface estimates and unreliable readings. Distinguish resident weight bytes, encoded checkpoint size, browser origin storage and approximate device capacity. Collect browser logical processor count, optional CPU pressure, app memory where supported and event-loop delay. Stop observers when appropriate. Never fabricate CPU, RAM or GPU percentages. Provide usage labels, units and a missing-data state.

## Acceptance

Check metric arithmetic on a known run. Exercise missing browser APIs and CPU fallback. Confirm the page remains usable with no measurements, no charts or denied storage. Keep the existing worker protocol compatible with pre-3.0 clients where practical.
