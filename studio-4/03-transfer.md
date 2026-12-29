# 3 · Transfer learning

Use real Studio-format pretrained checkpoints, including local imports and bundled examples. Provide clear ways to select a starting model, view its architecture and train on new data. Offer full tuning and a lower-cost option that freezes the backbone and updates a small subset of weights. Report total and trainable parameters and warn when vocabulary coverage is weak. Restore only the slots that belong to trained variables.

Provide a reproducible transfer exercise with original data, expected behavior and a measured before/after comparison. Test frozen weight equality, changed trainable weights, export, reload and continuation. State compatible file formats plainly. Arbitrary external model architectures require separate converters and are outside the native format.
