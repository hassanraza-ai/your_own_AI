# 1 · Device profiles and model scale

## Low-resource path
Retain Quick, Balanced, Longer context, the CPU worker and the existing examples. Add an explicit lightweight setup with width 16, one block, batch one, short context and paced work. Keep defaults conservative and allow users to return to the small setup without reloading. Show costs before training and do not silently switch to a larger network.

## Experimental path
Extend the configurable decoder into the 1–10 million parameter range. Add 256, 512, 1,024 and 2,048 token windows and an expanded character and BPE vocabulary. Recompute the budget for embeddings, dense layers, activations and attention. Avoid collisions in pair counts. Enforce parameter and working-set guards before tensor allocation on import, training and recovery. Some maxima cannot be combined. Show why a configuration is rejected and how to reduce it.

## Format and tests
Keep v1–v3 JSON readable. Use a versioned format for expanded shapes, with bounded import and portable weights. Avoid duplicate large arrays where practical. Exercise the original CPU suite, an actual million-parameter update, the largest permitted configuration calculation, long context, large vocabulary, invalid dimensions and portable reload.
