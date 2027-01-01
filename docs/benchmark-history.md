# Research benchmark history

These are historical development notes from private runs. Only the [final research results](benchmarks.md#reproduced-results) were independently rerun in the archived reproduction. Earlier implementations and working trees differed, and these figures cannot be reproduced from the public example.

## Changes in scoring

Early evaluations used inline flags for just 55 marker points. An earlier scoring method allowed interpolation between missing markers and counted gaps as supported span. Later scoring distinguished observations from within-segment curve estimates and withheld conflicting predictions. The separate annotation manifest increased the marker denominator to 154 and left 14 continuous references. Compare runs only under a common scoring protocol.

## Development checkpoints

| Mode | Direct markers / 154 | Total points / 168 | Assigned series / 20 | Exact labels among assigned |
|---|---:|---:|---:|---:|
| Combined | 49 → 115 | 55 → 121 | 8 → 19 | 5/8 → 16/19 |
| Pure OCR | 47 → 112 | 53 → 118 | 8 → 19 | 5/8 → 14/19 |

The table compares the 110-test and 132-test checkpoints. The subsequent 138-test checkpoint introduced physical tick refinement and recorded 121 combined and 134 pure OCR point matches. Its starting state included uncommitted work. The [final checkpoint](../battery_plot_extractor/CHECKPOINT.md) records the subsequent comparison. These are selected-point coverage figures. Changes in coverage alone cannot establish lower numerical error or improved precision.
