# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `--json FILE` writes a machine-readable report (status, device kernel duration, CSV path and config per case), also when the run fails
- `--baseline FILE` compares each case's device kernel duration with an earlier `--json` report; `--max-regression PCT` exits with status 1 when a case is more than PCT percent slower, so a CI job can gate on performance
- `TT_METAL_HOME` is honoured when locating tt-metal (after `PYTHONPATH`, before the current directory)
- Several operations can be profiled in one run (`ttperf add relu sqrt`): each is measured in its own profiler run under the same profile name and report label as a single-operation run, so `--json` reports and `--baseline` comparisons line up either way
- A misspelt operation name gets a "did you mean" hint with the closest operation names instead of the full help text

- When a case fails, errors or is skipped, the summary shows the lines of the test output that say why (pytest's `E ...` lines and short summary) and points to `--debug`; before, a bare `Status: FAILED` was all there was. The `--json` report carries the same lines in a `failure` list on every case that did not pass
- A test path can be given relative to the tt-metal root from any directory (`ttperf tests/ttnn/unit_tests/test_x.py` with `TT_METAL_HOME` or `PYTHONPATH` set), also for directories

### Security
- Profile names, test paths and parametrized test ids are now shell-quoted before being handed to the profiler, and test collection no longer goes through a shell
- The bundled operations test file is always loaded from the installed package, never from the current directory

### Fixed
- `--dtype` was ignored by the bundled binary operations that go through the common helper (`add`, `subtract`, `multiply`, the comparisons, `maximum`, `pow`, ...): they always ran as `bfloat16` while the summary and the `--json` report showed the requested dtype
- The summary and the `--json` report show the dtype an operation really ran with when its test exists for one dtype only: `float32` for the complex operations and `i0_bw` (as already done with `int32` for the bitwise ones); `--list-ops` data and the website list the complex operations as `float32`
- `glu`, `reglu`, `geglu` and `swiglu` ignored `--shape`; they now use a requested shape, and keep their `1,1,32,64` default (which the report now shows, instead of `1,1,32,32`) when only other settings are given
- `--l1` is applied to the outputs of the complex operations and `--layout` to the bounds of `clip_binary`, which were fixed to DRAM / tile
- A path relative to the tt-metal root passed the "does it exist" check but was then handed to pytest as typed, so from another directory nothing was collected
- The summary's `Test:` line names the test that was asked for (`ttperf tests/test_demo.py::test_x` showed `demo` whenever pytest was not running verbosely)
- `update_pypi.sh` stops at the first failing step instead of uploading whatever an earlier build left in `dist/`; both release scripts reject a malformed version such as `v0.2.2`
- The bundled operations no longer need scipy to be installed (only `i1` uses it, for its reference result); before, a missing scipy failed every operation at import
- `--list-ops` and the website list `bitwise_left_shift`, `bitwise_right_shift`, `assign`, `round_binary` and `clip_binary` as binary and `logical_not_` as unary
- A profiler CSV with no device kernel durations (no rows, or the column empty in every row) was reported as `0.00 ns`, which reads like a measurement; it is now shown as `n/a` (`null` in the `--json` report) with a note that the device profiler was probably not active
- With `--max-regression`, a run in which no case could be compared with the baseline no longer ends with "No case is slower than the baseline"; it says that the limit was not checked (the exit status is unchanged)
- `--memory-config L1` (upper case) is accepted, like the same value in the config file
- `ttperf add relu` silently profiled only the last operation, and `ttperf a.py b.py` only the last path; several operations are now all profiled, and combinations that cannot be profiled together (two test paths, a path plus operation names, more than one profile name) are refused with exit status 2
- A test path that does not exist is reported immediately (exit status 1, `--json` report with `ok: false`) instead of starting the profiler and failing later with "CSV path not found" and a dump of its output
- Ctrl-C while test cases are being collected, or between profiler runs, ends with "Aborted" and exit status 130 instead of a Python traceback; SIGTERM during collection is handled the same way as during profiling
- When a per-case run is interrupted, the case that was being profiled is included in the `--json` report (status `unknown`) rather than left out
- The auto-generated profile name for a directory written with a trailing slash (`ttperf tests/unit/`) is the directory name (`unit`), not the placeholder `profile`
- README, configuration guide and `--help` no longer advertise `ttperf matmul`, which is not one of the bundled operations
- Profiling a directory (`ttperf tests/ttnn/unit_tests/`) with per-case splitting built invalid test ids (`dir::test_x[1]`), so every case failed with "no CSV", and same-named tests from different files were merged; each case is now addressed by its own file and labelled `file.py::test_x[1]`
- Per-case profile names are always distinct, also when two tests share a parameter id
- Interrupting a run (Ctrl-C) or terminating ttperf (`kill`, a CI timeout) now stops the whole profiler process tree — shell, `profile_this.py`, pytest and the capture tool — instead of only the wrapping shell, so no stray process keeps the device busy; on SIGTERM the `--json` report is still written and the exit status is 143
- The auto-generated profile name for an explicit parametrized case (`file.py::test_x[a/b]`) is now directory-safe (`test_x_a_b`), matching the names used when cases are profiled individually
- A tt-metal checkout is recognised by its `tools/tracy/profile_this.py` rather than by being named `tt-metal`, so forks, worktrees and renamed clones are found from `PYTHONPATH` or from any subdirectory
- When the tracy profiler cannot be found, ttperf stops with a clear message instead of running a non-existent command and reporting "CSV path not found"
- An operation name is no longer mistaken for a test path when a file or directory of the same name exists in the current directory (`ttperf log` next to a `log/` folder); use `./log` for the path
- Operation names are case-insensitive throughout (`ttperf BITWISE_AND --shape ...` now gets the `int32` dtype like `bitwise_and`)
- The summary and the JSON report only show configuration values the profiler CSV actually contains; missing columns are no longer filled in with `1, 1, 32, 32` / `bfloat16` / `tile` / `dram`, and the "(expected)" configuration is only shown for bundled operations
- `ttperf <operation>` no longer fails with `ModuleNotFoundError: pkg_resources` in environments with a current setuptools (or none at all, as in Python 3.12+ virtualenvs)
- `bitwise_left_shift` / `bitwise_right_shift` were each defined twice in the bundled test file; the shadowing copies are removed so these operations use the common helper path and honour `--shape`, `--layout` and `--memory-config`
- `--help`, `--version` and `--list-ops` no longer import pandas, so they return immediately
- Pass/fail status (and the exit code) is taken from pytest's final summary line, so counts printed in device or test logs can no longer flip the result; all-skipped runs report `SKIPPED`
- A `.ttperf.yaml` no longer crashes every command when PyYAML is not installed: flat `key: value` config files are read by a built-in parser, and a malformed config file produces a warning instead of a traceback
- Defaults from `~/.ttperf.yaml` / `./.ttperf.yaml` are now applied to operation runs even when no config flag is passed on the command line
- `shape` in the config file may be a YAML list; `~` in `output_dir` is expanded
- Test paths containing spaces and parametrized ids containing spaces or quotes are profiled correctly
- `ttperf --help` exits with status 0
- Unknown options are rejected (exit status 2) instead of silently becoming the profile name
- Shapes with zero or negative dimensions are rejected up front

## [0.1.6] - 2025-01-14

### Added
- **Memory Configuration Support**: New command-line options for tensor memory configuration
- `--memory-config CONFIG`: General option with choices `[dram, l1]`
- `--dram`: Shortcut flag for DRAM memory (default)
- `--l1`: Shortcut flag for L1 memory
- Memory configuration extraction from CSV profiler output
- Memory config display in test result summaries

### Changed
- **Default tensor shape reduced from `[1, 1, 1024, 1024]` to `[1, 1, 32, 32]` for better performance**
- Enhanced `create_test_tensor()` function to accept memory_config parameter
- Updated all `ttnn.from_torch()` calls to use memory_config parameter
- Improved CSV extraction to read memory configuration from profiler output
- Enhanced debug output to show memory configuration

### Technical
- Added `validate_memory_config()` function with alias support
- Extended environment variable system with `TTPERF_CUSTOM_MEMORY_CONFIG`
- Updated operation_configs.json to include memory_config field
- Enhanced test file configuration parsing to handle memory settings
- Improved result reporting to include memory configuration details

## [0.1.4] - 2025-01-14

### Changed
- **Major Improvement**: Configuration extraction now reads from CSV profiler output instead of parsing text with regex
- Replaced 50+ complex regex patterns with structured CSV data parsing
- Enhanced `extract_test_config_and_status()` function to prioritize CSV data over text parsing
- Added new `extract_config_from_csv()` function for reliable configuration extraction

### Fixed
- More accurate shape, dtype, and layout detection from profiler results
- Improved reliability of configuration reporting in test summaries
- Better handling of tensor dimension parsing (e.g., "32[32]" format)

### Technical
- CSV-based extraction provides structured, consistent data vs. unreliable text parsing
- Maintains backward compatibility with text parsing as fallback
- Cleaner, more maintainable codebase with reduced complexity

## [0.1.0] - 2025-07-14

### Added
- Initial release of ttperf CLI tool
- Support for profiling TT-Metal tests with pytest
- Automatic CSV path extraction from profiler output
- Device kernel duration calculation
- Real-time output streaming
- Flexible command-line argument parsing
- Support for named profiles
- Comprehensive error handling

### Features
- Simple CLI interface: `ttperf [name] [pytest] <test_path>`
- Automatic detection of test files and paths
- Integration with TT-Metal profiler tools
- CSV parsing for performance metrics
- Real-time progress monitoring

### Dependencies
- pandas for CSV processing
- Python 3.7+ support
- TT-Metal development environment

## [Unreleased]

### Planned
- Enhanced error messages

## [0.1.3] - 2025-07-14

### Added
- Auto-generation of profile names from test paths when no name is specified
- Profile name is derived from test method name (for `::test_name`) or file name (for `.py` files)
- Visual feedback showing auto-generated profile names

### Changed
- Updated help examples to show auto-generated profile names

## [0.1.2] - 2025-07-14

### Added
- Added `--version` and `-v` flags to display version information
- Added `--help` and `-h` flags to display usage help
- Improved help message with examples and better formatting

### Changed
- Enhanced error messages to show help when no test path is provided

## [0.1.1] - 2025-07-14

### Changed
- Updated minimum Python version requirement from 3.7 to 3.8 for Ubuntu 24.04 compatibility
- Removed Python 3.7 from GitHub Actions test matrix
- Updated documentation to reflect Python 3.8+ requirement

### Fixed
- Resolved GitHub Actions failures on Ubuntu 24.04 due to Python 3.7 unavailability
- Support for multiple output formats
- Performance comparison tools
- Configuration file support
- Additional performance metrics
- Batch processing capabilities 