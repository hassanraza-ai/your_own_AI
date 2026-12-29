# Release checklist

For each milestone, record the checks actually run, environment and remaining risks. Keep these checks reproducible from a clean checkout.

1. Run the Node model tests with the bundled TensorFlow.js. Include seeded training, resume, inspection and validation regressions.
2. Run the Python standalone build and verify its embedded worker and asset references. Serve docs locally and test sample → train → inspect → export → import → generate.
3. Exercise a second model, cancel a run, reload a saved dataset, resume a checkpoint, fine-tune and reset the conversation. Check that the previous model survives invalid input.
4. Try offline startup, disabled storage and unavailable WebGPU. On a supported GPU compare validation results and elapsed time with the same CPU settings.
5. Check keyboard navigation, narrow viewports, accessible labels and explicit data retention controls. Review gallery provenance and cache updates.
6. Verify changed paths and the GitHub branch head after each push. Record untested browser or hardware cases separately from passing automated checks.
