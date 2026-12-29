# 2 · Streaming and acceleration

Allow large local UTF-8 files to train without putting their entire contents into the editor. Read sequential bounded chunks, preserve Unicode and line boundaries, and show progress. Use a deterministic split and training-only vocabulary. Document how windows are selected, what is held out, coverage and recovery requirements. Preserve the original paste and small-file workflow. Cancel must leave the previous model usable.

Keep GPU opt-in. Batch gradient operations on device, limit synchronous readbacks and bound validation memory at long context. Preserve a CPU retry from the original starting state if the backend fails. Show the actual backend and benchmark separately from training. Do not claim a speedup without hardware measurements.

Test chunks split across UTF-8 characters, invalid input, holdout handling, resumption, CPU fallback and numerical stability. Check that lightweight mode does not need network access.
