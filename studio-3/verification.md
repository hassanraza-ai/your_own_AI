# 3.0 verification ledger

## Release checks

- Run the repository's Node tests and add focused regression coverage with each functional increment.
- Build standalone HTML. Parse the embedded worker, verify asset coverage and test the old and new model paths.
- Exercise controls and failure states with real browser testing when available. Distinguish isolated controller checks from browser results.
- Check local OS metrics, web-only fallbacks and no synthetic numbers in production.
- Verify the staged diff and main branch after each milestone. Record results, limitations and revision IDs here.
