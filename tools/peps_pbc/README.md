# Periodic PEPS quench checks

The [measurements and reference data](../../docs/development/notes/2026-12-29-peps-pbc/README.md)
compare sequential gate compression and simultaneous PEPO compression
on a 4×4 torus. These developer scripts exercise Pepsy's internal
contractions and reuse the circuit in [peps_patch_quench.py](../../examples/peps_patch_quench.py).

Run from the repository root in an environment with Pepsy's dependencies
and Matplotlib. The reference used Python 3.12, NumPy 2.5.5, Quimb 1.16.0,
Cotengra 0.8.4 and Autoray 0.11.0. Keep the output in a temporary directory.

```bash
bench="$PWD/tools/peps_pbc"
export PYTHONPATH="$PWD/src:$PWD/examples"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
cd "$work"
python "$bench/check_gate_queue.py"
python "$bench/check_gauges.py"
python "$bench/check_windows.py" > checks.csv
```

## Sequential gate updates

Continue in the same shell. The first command provides the independent
Quimb simple-update trajectory used by the summary check. The remaining
commands produce the single-gate, whole-period and trajectory comparisons.

```bash
python "$bench/gates.py" gate su period > gates.csv
python "$bench/gates.py" --reverse su period > reversed.csv
tail -n +2 reversed.csv >> gates.csv
python "$bench/su_gate.py" su square mixed bands
python "$bench/su_gate.py" --touching mixed square
python "$bench/su_gate.py" --refresh mixed su square
python "$bench/su_ref.py"
python "$bench/replay.py"
python "$bench/summarize.py"
```

The SU seed uses the full exterior weights before truncation. Each ALS
fit starts at that seed, updates one bond and restores the SU spectrum.
`--touching` keeps only windows containing both sites before pinning.
`--refresh` adds five SU gauge sweeps before each of the four disjoint
gate groups in periods 3–6. The default uses five ALS sweeps for each
truncated pair. The summary expects the default sweep count.

## Simultaneous PEPO compression

The exact check computes 32 separate environments and takes several
minutes on a CPU. The optional D = 6 dense readout can require tens of GB.

```bash
python "$bench/audit.py" > audit.csv
python "$bench/pure_bp.py" > pure_bp.csv
python "$bench/compare_exact.py" > frozen.csv
python "$bench/audit.py" --d6-only > d6.csv
tail -n +2 d6.csv >> audit.csv
```

The BP scripts retain initial convergence failures and report damped
retries. `fidelity` compares with the dense evolution from period zero.
`step_fidelity` compares with exact evolution of the incoming compressed
state for just the current period.
