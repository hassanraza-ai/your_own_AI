# Community gallery

The two seed models use original synthetic sequences, one rotation per line. No personal data or external weights are included.

| Model | Lines in order | Architecture | Suggested prompt |
| --- | --- | --- | --- |
| Colors | red blue green / blue green red / green red blue | Transformer | `red ` |
| Night sky | sun moon star / moon star sun / star sun moon | Causal mean | `sun ` |

To reproduce a dataset, replace each “ / ” with a newline, add a final newline, then repeat the three lines 60 times. Use Quick experiment, character tokens, CPU, seed 42 and 160 steps. The bundled snapshots retain the best validation weights rounded to six decimals. Training history was removed for size. Outputs can repeat, switch order or misspell words.

## Task models in the Library

Open **Library → Trained examples**, pick a task and prompt, and select **Load & run**. Change the prompt under **Try your model** or select **Download model** to keep the JSON. **Load training text** puts the original synthetic corpus into the editor without starting a run. The examples are bundled separately from personal IndexedDB records and work offline.

| Example | Training data | Exact completions after export and reload |
| --- | --- | --- |
| Even or odd | Two-digit inputs 00–79 in order, four repetitions | 80/80 seen inputs and 20/20 additional inputs 80–99 |
| Spanish flashcards | Eight English to Spanish pairs, 30 repetitions | 8/8 seen prompts |
| Capital cities | Eight country to capital pairs, 30 repetitions | 8/8 seen prompts |

These are character predictions from learned weights. The runner passes the prompt ending in `=` to the model with temperature zero, 18 new tokens and a newline stop. It does not look up the answer in the training lines. Prompt spelling and case matter. The parity check measures a narrow last-digit pattern. The other two tasks measure recall. The examples were tuned against these checks. Treat them as demonstrations rather than an independent evaluation of translation, geography or numerical reasoning.

### Reproduce the checkpoints

Use the bundled CPU trainer with Quick experiment, character mode, Transformer, seed 42, 1,200 updates, learning rate 0.01, cosine schedule, validation interval 50 and Performance workload. Use context 8 for parity and 16 for both flashcard sets. Keep batch size 2, one head, one layer, width 16 and all other template settings. Disable automatic recovery to match the evaluation cadence. Each record ends in a newline. The ordinary validation split contains repeated records, so its token accuracy does not measure generalization.

The highest-performing validation checkpoints are rounded to six decimal places. The training history and data fingerprint are omitted. Run `node --test tests/examples.cjs` to check the saved weights against the 116 expected completions and count the variables of the Studio 3.0 capacity fixture.

## Transfer learning exercise

Choose **Transfer learning → Load routing exercise** to try a pretrained support queue model. Generate one token after `fee=` before and after fine-tuning. The example reassigns six known keywords across three queues. All six test prompts use known words. See the [training recipe](DEVELOPMENT.md#transfer-recipe) and `tests/scale.cjs` for the frozen layer checks.

## Contribute a model

Open a pull request with a studio JSON export, suggested prompt, model name, compatible license, dataset source, training recipe and a short example of limitations. Use original or authorized data. Confirm that you have permission to redistribute the weights and that training material contains no secrets, personal information or unconsented contributions. Keep examples small enough for offline use.

Maintainers should review provenance, size and sample outputs, validate the file with restore(), and run the model tests. Treat submissions as data. Never run contributed scripts. Copy reviewed JSON into docs/gallery.js, add its button and prompt, update this table and bump the shell cache version. No uploads happen from the studio.
