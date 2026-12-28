---
"@magnitudedev/cli": patch
---

Split the output projection of attention over its depth by default on CUDA cards its columns leave idle: prompts and last chunks of up to 512 rows prefill faster when tuning stops at its budget.
