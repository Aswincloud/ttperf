# ttperf - TT-Metal Performance Profiler

<div align="center">

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
[![PyPI version](https://img.shields.io/pypi/v/ttperf.svg)](https://pypi.org/project/ttperf/)
[![GitHub issues](https://img.shields.io/github/issues/Aswincloud/ttperf)](https://github.com/Aswincloud/ttperf/issues)
[![GitHub stars](https://img.shields.io/github/stars/Aswincloud/ttperf)](https://github.com/Aswincloud/ttperf/stargazers)
[![Website](https://img.shields.io/badge/website-ttperf.aswincloud.com-FFC061)](https://ttperf.aswincloud.com)

**A streamlined CLI tool for profiling Tenstorrent's TT-Metal tests and extracting device kernel performance metrics**

[**Website**](https://ttperf.aswincloud.com) · [PyPI](https://pypi.org/project/ttperf/) · [Issues](https://github.com/Aswincloud/ttperf/issues)

</div>

## ✨ Features

- **Automated Profiling**: Seamlessly runs Tenstorrent's TT-Metal profiler with pytest
- **CSV Analysis**: Automatically extracts and parses performance CSV files
- **Real-time Output**: Shows profiling progress in real-time
- **Performance Metrics**: Calculates total DEVICE KERNEL DURATION
- **Simple CLI**: Easy-to-use command-line interface
- **Flexible**: Supports named profiles and various test paths
- **Operation-based Profiling**: Profile specific operations by name (e.g., `ttperf add`), one or several per run
- **Dynamic Configuration**: Customize tensor shape, dtype, and layout for operations
- **Config File Support**: Set defaults via `~/.ttperf.yaml` or `./.ttperf.yaml`
- **CI-friendly**: `--quiet` flag suppresses decorative output; `--verbose` enables debug logging

## 🚀 Quick Start

### Installation

```bash
# Install from PyPI (recommended)
pip install ttperf

# With PyYAML, for config files that use more than flat `key: value` lines
pip install "ttperf[yaml]"
```

**Or install from source:**

```bash
git clone https://github.com/Aswincloud/ttperf.git
cd ttperf
pip install -e .
```

### Configuration

ttperf automatically searches for your TT-Metal installation:

```bash
# Option 1: Set PYTHONPATH to your tt-metal location
export PYTHONPATH=/path/to/your/tt-metal
ttperf add

# Option 2: Set TT_METAL_HOME (the variable tt-metal's own setup uses)
export TT_METAL_HOME=/path/to/your/tt-metal
ttperf add

# Option 3: Run from within tt-metal directory (or any subdirectory)
cd /path/to/your/tt-metal
ttperf relu
```

**tt-metal Path Search Order:**
1. `PYTHONPATH` environment variable (if specified)
2. `TT_METAL_HOME` environment variable (if specified)
3. Current working directory (walks up directory tree to find tt-metal root)

The checkout is recognised by its `tools/tracy/profile_this.py`, so the
directory does not have to be called `tt-metal`. If the profiler cannot be
found, ttperf says where it looked and exits with status `1`.

An operation name always means the operation: `ttperf log` profiles `log` even
if the current directory contains a `log/` folder. Write `./log` to profile the
path instead.

### Basic Usage

```bash
# Run profiling on a specific test
ttperf test_performance.py

# Run with a custom profile name
ttperf my_profile pytest test_performance.py

# Run on a specific test method
ttperf tests/test_ops.py::test_matmul

# Profile specific operations by name
ttperf add
ttperf relu
ttperf multiply

# Profile several operations in one go (each is measured on its own)
ttperf add subtract multiply

# Custom tensor configuration
ttperf add --shape 1,1,32,32 --dtype bfloat16 --layout tile
ttperf relu --shape 1,1,64,64 --dtype float32 --layout row_major

# Memory options
ttperf add --dram # Use DRAM memory (default)
ttperf relu --l1 # Use L1 memory

# CI-friendly (no emoji/decorative output)
ttperf --quiet add

# Copy CSV output to a directory
ttperf add --output-dir ./results/

# Enable verbose debug logging
ttperf --verbose add
```

## 📋 CLI Reference

```
ttperf [OPTIONS] [PROFILE_NAME] [pytest] <test_path | operation...>

Options:
 --version Show version information
 --help, -h Show this help message
 --list-ops, -l List all supported operations
 --debug, -d Show real-time profiler output
 --verbose, -v Enable verbose logging (debug messages)
 --quiet, -q Suppress decorative/emoji output (for CI)
 --shape SHAPE         Tensor shape, e.g. 1,1,32,32 (default: 1,1,32,32)
 --dtype DTYPE         Data type: bfloat16/bf16, float32/fp32/f32, int32/i32 (default: bfloat16)
 --layout LAYOUT       Memory layout: tile, row_major/rm (default: tile)
 --memory-config       Memory configuration: dram, l1 (default: dram)
 --dram                Use DRAM memory (default)
 --l1                  Use L1 memory
 --output-dir DIR      Copy generated CSV to this directory
 --json FILE           Also write the results as JSON to FILE (for CI/scripts)
 --baseline FILE       Compare durations with an earlier --json report
 --max-regression PCT  With --baseline: exit 1 if a case is more than PCT percent slower
 --no-split            Profile all parametrized cases in a single run
                       (default: each case is profiled individually)
```

Exit codes: `0` when the profiled test passed (and for `--help`, `--version`,
`--list-ops`), `1` when a test failed, the operation or test path does not
exist, no results could be read, or a case exceeded `--max-regression`, `2` for
an unknown or invalid option or a combination of targets that cannot be
profiled together (two test paths, a path plus operation names), `130` after
Ctrl-C and `143` after SIGTERM. In both of those cases ttperf first stops the
profiler and everything it started, so nothing is left holding the device.

### JSON report

`--json FILE` writes a machine-readable summary alongside the normal output, so
CI jobs don't have to scrape text. It is written even when the run fails.

```bash
ttperf --quiet add --json results/add.json
```

```json
{
  "ttperf_version": "0.2.1",
  "profile": "test_add",
  "ok": true,
  "cases": [
    {
      "test": "TestEltwiseOperations::test_add",
      "status": "PASSED",
      "device_kernel_duration_ns": 1234567.89,
      "csv_path": "/path/to/ops_perf_results.csv",
      "copied_to": null,
      "config": {"shape": "1, 1, 32, 32", "dtype": "bfloat16", "layout": "tile", "memory_config": "dram"}
    }
  ]
}
```

Parametrized tests produce one entry per case, and so does a run over several
operations (`ttperf add relu --json ops.json`); `ok` is true only if every case passed.

A case that did not pass also has a `failure` list: the lines of the test output
that say why (the same ones printed under the summary), e.g.
`"failure": ["E   assert 2 == 3", "FAILED tests/test_x.py::test_y - assert 2 == 3"]`.
It is empty when the output gave no reason.

### Comparing with a baseline

`--baseline FILE` takes a report written by an earlier `--json` run and prints how
each case moved. Add `--max-regression PCT` to turn that into a gate: ttperf
exits with status `1` when any case is more than `PCT` percent slower.

```bash
# on main: record the reference
ttperf --quiet add --json baseline.json

# on a branch: fail if `add` got more than 5% slower
ttperf --quiet add --json new.json --baseline baseline.json --max-regression 5
```

```
============================================================
BASELINE COMPARISON (baseline.json)
============================================================
TestEltwiseOperations::test_add
    Baseline: 1234567.89 ns
    Now:      1358024.68 ns
    Change:   +10.00%  REGRESSION (limit +5%)
============================================================
```

- Cases are matched by test name. A case is skipped (and says why) when it is not
  in the baseline, either run has no duration, or the two runs used a different
  shape, dtype, layout or memory config. Skipped cases never fail the gate.
- Without `--max-regression` the comparison is informational, and a baseline file
  that does not exist yet only produces a note. With it, a missing baseline is an error.
- When `--json` is also given, each case gains `baseline_duration_ns`, `change_pct`
  and `baseline_note`, the report gains a `baseline` block listing the regressions,
  and `ok` is false if the gate failed.
- Device timings vary from run to run; pick a limit above your hardware's noise.

## ⚙️ Config File

Create `~/.ttperf.yaml` (global) or `./.ttperf.yaml` (project-local) to set defaults:

```yaml
# ~/.ttperf.yaml
shape: 1,1,32,32
dtype: bfloat16
layout: tile
memory_config: dram
output_dir: ./results
```

CLI flags always override config file values. A flat file like the one above
is read without any extra dependency; install `ttperf[yaml]` only if you want
full YAML syntax. The tensor settings apply to
operation runs (`ttperf add`); `shape` may also be written as a YAML list
(`shape: [1, 1, 32, 32]`), and `~` in `output_dir` is expanded.

## 💡 Usage Examples

### Test File Profiling
```bash
ttperf test_conv.py
```

### Named Profile
```bash
ttperf conv_benchmark pytest test_conv.py
```

### Specific Test Method
```bash
ttperf tests/ops/test_matmul.py::test_basic_matmul
```

### Operation-based Profiling
```bash
# Basic operations
ttperf add
ttperf subtract
ttperf multiply

# Activation functions
ttperf relu
ttperf sigmoid
ttperf tanh
ttperf gelu

# Mathematical operations
ttperf sqrt
ttperf exp
ttperf log

# Comparison operations
ttperf gt
ttperf lt
ttperf eq

# Reduction operations
ttperf max
ttperf min
ttperf sum

# Backward operations
ttperf add_bw
ttperf relu_bw
```

Several operation names can be given at once. Each one is profiled in its own
run, exactly as if it had been started separately (profile names `test_add`,
`test_relu`, ... or `<PROFILE_NAME>_add`, ... when a name is given), followed by
one summary. Config flags apply to all of them, and the exit status is `1` if
any of them failed:

```bash
ttperf add subtract multiply
ttperf nightly add relu --l1 --json nightly.json --baseline last.json --max-regression 5
```

A report written this way works as a `--baseline` for single-operation runs and
the other way round, because cases are matched by test name.

A misspelt operation (`ttperf sigmod`) or a test path that does not exist is
reported straight away, with the closest operation names, before the profiler
is started.

A test path may be written relative to the tt-metal root from any directory
(`ttperf tests/ttnn/unit_tests/test_x.py` with `TT_METAL_HOME` set).

If the profiler CSV holds no device kernel durations at all, the total is shown
as `n/a` (and `null` in the JSON report) rather than `0.00 ns`, with a note: it
usually means the device profiler was not active for that run.

When a case does not pass, the summary is followed by the lines of the test
output that say why (pytest's `E ...` lines and its short summary); `--debug`
shows the whole output.

### Dynamic Configuration
```bash
ttperf add --shape 1,1,32,32
ttperf relu --shape 2,3,64,128
ttperf add --dtype float32
ttperf add --layout row_major
ttperf add --shape 1,1,64,64 --dtype float32 --layout row_major
ttperf add --dram --shape 1,1,128,128
ttperf relu --l1 --dtype float32
```

### List All Supported Operations
```bash
ttperf --list-ops
# or
ttperf -l
```

### Output Example
```
Auto-generated profile name: test_add
Running test...

============================================================
TEST SUMMARY
============================================================
Test: add
Status: PASSED
Configuration: shape=(1, 1, 32, 32), dtype=bfloat16, layout=tile, memory_config=dram (custom)
CSV Path: /path/to/profile_results.csv
DEVICE KERNEL DURATION [ns] total: 1234567.89 ns
============================================================
```

## 🔍 How It Works

1. **Command Parsing**: Analyzes input arguments to determine profile name and test path/operation
2. **Config Loading**: Reads `~/.ttperf.yaml` or `./.ttperf.yaml` for defaults (CLI flags take priority)
3. **Operation Detection**: If an operation name is provided, maps it to the corresponding test method
4. **Dynamic Configuration**: If custom configuration is provided, sets environment variables for the test
5. **Profile Execution**: Runs the Tenstorrent's TT-Metal profiler with the specified test
6. **Output Monitoring**: Streams profiling output in real-time (with `--debug`)
7. **CSV Extraction**: Parses the output to find the generated CSV file path, verifies it exists
8. **Performance Analysis**: Reads the CSV and calculates total device kernel duration
9. **Output Copy**: Optionally copies the CSV to `--output-dir` if specified

## 📊 Performance Metrics

The tool extracts the following key metrics:

- **DEVICE KERNEL DURATION [ns]**: Total time spent in device kernels
- **CSV Path**: Location of the detailed profiling results
- **Real-time Progress**: Live output during profiling (with `--debug`)

## 🔧 Configuration Options

### Shape Configuration
- **Format**: Comma-separated integers (e.g., `1,1,32,32`)
- **Default**: `1,1,32,32` (`glu`, `reglu`, `geglu` and `swiglu` split the last
  dimension in two and default to `1,1,32,64`)
- **Example**: `--shape 2,3,64,128`

### Data Type Configuration
- **Valid Options**: `bfloat16` (or `bf16`), `float32` (or `fp32`/`f32`), `int32` (or `i32`)
- **Default**: `bfloat16`
- **Example**: `--dtype float32`
- Some operations exist for one data type only and always run with it: the
  `bitwise_*` operations use `int32`; the complex ones (`complex_tensor`,
  `real`, `imag`, `angle`, `conj`, `polar`, `complex_recip`) and `i0_bw` use
  `float32`. The summary and the `--json` report show the data type and shape
  the test really ran with.

### Layout Configuration
- **Valid Options**: `tile`, `row_major` (or `rm`)
- **Default**: `tile`
- **Example**: `--layout row_major`

## 📦 Requirements

- Python 3.10+
- pandas
- Tenstorrent's TT-Metal development environment
- pytest
- PyYAML (optional; flat `key: value` config files work without it)

## 🗂️ Project Structure

```
ttperf/
├── ttperf/
│ ├── __init__.py
│ ├── ttperf.py # Main CLI implementation
│ └── data/
│ ├── operation_configs.json
│ └── test_eltwise_operations.py
├── tests/
│ └── test_ttperf.py # Unit tests
├── pyproject.toml
├── README.md
└── .gitignore
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Disclaimer

This tool is an independent utility that interfaces with Tenstorrent's TT-Metal profiling tools. It is not affiliated with or endorsed by Tenstorrent Inc. The tool serves as a convenience wrapper around existing TT-Metal profiling infrastructure.

## Issues

If you encounter any issues, please [create an issue](https://github.com/Aswincloud/ttperf/issues) on GitHub.

## Author

**Aswin Z**
- GitHub: [@Aswincloud](https://github.com/Aswincloud)
- Portfolio: [aswincloud.com](https://aswincloud.com)

## 🙏 Acknowledgments

- Tenstorrent's TT-Metal development team for the profiling tools
- Python community for excellent libraries like pandas

---

<div align="center">
Made with care for the Tenstorrent TT-Metal community
</div>

