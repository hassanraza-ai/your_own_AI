# Community gallery

The two seed models use original synthetic sequences, one rotation per line. No personal data or external weights are included.

| Model | Lines in order | Architecture | Suggested prompt |
| --- | --- | --- | --- |
| Colors | red blue green / blue green red / green red blue | Transformer | `red ` |
| Night sky | sun moon star / moon star sun / star sun moon | Causal mean | `sun ` |

To reproduce a dataset, replace each “ / ” with a newline, add a final newline, then repeat the three lines 60 times. Use Quick experiment, character tokens, CPU, seed 42 and 160 steps. The bundled snapshots retain the best validation weights rounded to six decimals. Training history was removed for size. Outputs can repeat, switch order or misspell words.

## Contribute a model

Open a pull request with a studio JSON export, suggested prompt, model name, compatible license, dataset source, training recipe and a short example of limitations. Use original or authorized data. Confirm that you have permission to redistribute the weights and that training material contains no secrets, personal information or unconsented contributions. Keep examples small enough for offline use.

Maintainers should review provenance, size and sample outputs, validate the file with restore(), and run the model tests. Treat submissions as data. Never run contributed scripts. Copy reviewed JSON into docs/gallery.js, add its button and prompt, update this table and bump the shell cache version. No uploads happen from the studio.
