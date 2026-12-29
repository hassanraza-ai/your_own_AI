# 2 · Experiments and explanations

Show elapsed time, throughput and estimated time remaining alongside loss. Capture a deterministic continuation before and after optimization using a common prompt. Label which checkpoint produced each result.

Build an interactive model diagram from the active configuration. Let learners select a block and head to inspect a causal attention heatmap. Show the next-token distribution from the model and distinguish raw probabilities from temperature and top-k sampling. Provide readable token labels and numerical values. Explain every training and generation control in context.

## Exit checks
Verify that probabilities normalize, future attention is masked and inspection leaves weights unchanged. Bound the displayed window, preserve keyboard access and avoid unbounded DOM growth. Confirm that changing the selected layer or head re-runs inspection.
