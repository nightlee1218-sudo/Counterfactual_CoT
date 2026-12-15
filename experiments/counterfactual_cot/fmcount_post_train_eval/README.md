# FMcount 训练后的评测

This directory archives the evaluation code for the BAGEL Base versus FMcount 10K checkpoint comparison. It does not train models or change the original evaluation protocol.

- `analyze2.py`: layer and denoising-time feature analysis; fixed-state and free-trajectory results are separate. The prespecified quantity-versus-color output contrast is separate from the hidden-layer cosine curves.
- `blind2_r1.py`: anonymous packaging, two-review lock, and scoring for the natural and intervention runs. The visual reviewers were independent AI review tracks; this is not a human-evaluation claim.
- `direction.py`: aggregate directional checks from the sealed score and labels. Place the frozen scorer and analyzer beside it. The invocation and argument order are in the script header.
- `build_table.py`: uses the existing `bagel-count-trace-direction.json` in the working directory to render `direction-table.svg`.
- `reference/`: GPU inference source for the pilot and V2, and the original activation-patch runner. Machine paths were redacted in these reference files; they intentionally are not byte-identical production launchers. Do not use these copies to satisfy the original run's checksum guards. The executed 12-case color-control repair is referenced by the scorer's repair-manifest check and remains with the private run. This directory does not claim to contain that runner or a standalone GPU reproduction bundle.

The analysis scripts require the original frozen run or review artifacts as applicable; the blind workflow also uses Pillow. Prompts/manifests, images, checkpoints, review mappings and credentials are not included. `SHA256SUMS` identifies the code in this directory.
