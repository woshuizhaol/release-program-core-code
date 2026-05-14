## Main Pipeline Entry Points

- `code/pipeline/00_audit_inputs.py` through `21_stage6_extended_benchmarks.py`: staged computational workflow.
- `code/pipeline/release_program_utils.py`: shared release-program primitives and helpers.
- `code/pipeline/recovery_benchmark_utils.py`: synthetic and recovery metric utilities.
- `code/pipeline/pbpk_osp_case.py`: public OSPSuite-R/PK-Sim coupling workflow.

## Environment

The study was run in a project-local Python environment with pandas, numpy, scikit-learn, scipy, ruptures, pyarrow, matplotlib, openpyxl and RDKit where available. PBPK coupling requires R and OSPSuite-R/PK-Sim support.
