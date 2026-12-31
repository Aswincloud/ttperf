#!/usr/bin/env python3

import sys
import os
import subprocess
import shutil
import re
import ast
import shlex
import signal
import time
import json
import math
import argparse
import logging
from typing import Dict, List, Optional, Tuple

try:
    from importlib.metadata import version, PackageNotFoundError
    try:
        __version__ = version("ttperf")
    except PackageNotFoundError:
        __version__ = "dev"
except ImportError:
    # Python < 3.8 fallback
    __version__ = "dev"

logger = logging.getLogger(__name__)


def load_operation_configs() -> Dict:
    """Load operation configurations from JSON file."""
    try:
        from importlib.resources import files
        config_text = files('ttperf').joinpath('data/operation_configs.json').read_text()
        return json.loads(config_text)
    except Exception:
        pass
    local_path = os.path.join(os.path.dirname(__file__), 'data', 'operation_configs.json')
    with open(local_path, 'r') as f:
        return json.load(f)


def get_operation_config(operation_name: str) -> Dict:
    """Get configuration for a specific operation from JSON."""
    configs = load_operation_configs()
    op_config = configs['operations'].get(operation_name, {})
    defaults = configs['defaults'].copy()
    if operation_name.startswith('bitwise_'):
        defaults['dtype'] = 'int32'
    result = defaults.copy()
    result.update(op_config)
    return result


def get_expected_config_for_operation(operation_name: str) -> dict:
    """Get expected configuration for specific operations based on JSON config."""
    config = get_operation_config(operation_name)
    return {
        'shape': str(tuple(config['shape'])),
        'dtype': config['dtype'],
        'layout': config['layout']
    }


def effective_operation_config(operation_name: str, requested: dict,
                               shape_requested: bool = True) -> dict:
    """The configuration an operation's bundled test really runs with.

    ``requested`` is what the flags / config file asked for. Two things can
    differ from it, and the summary and JSON report must say what was measured:

    * the dtype, for tests that only exist for one dtype (the bitwise
      operations are int32, the complex ones and ``i0_bw`` float32) — these
      are the operations whose configured dtype is not the default one;
    * the shape, when none was requested: the test keeps its own default
      (the GLU family uses a last dimension twice as wide).
    """
    config = dict(requested)
    try:
        configs = load_operation_configs()
        op_config = get_operation_config(operation_name)
    except Exception:
        logger.debug("Could not load the operation configs", exc_info=True)
        return config
    if op_config.get('dtype') and op_config['dtype'] != configs['defaults'].get('dtype'):
        config['dtype'] = op_config['dtype']
    if not shape_requested and op_config.get('shape'):
        config['shape'] = tuple(op_config['shape'])
    return config


def get_test_file_path() -> str:
    """Get the path to the test_eltwise_operations.py file."""
    # The copy bundled with the package always wins. It is resolved relative to
    # this module (no pkg_resources, which newer setuptools no longer ships), so
    # a same-named file in the current directory can never shadow it.
    possible_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "test_eltwise_operations.py"),
        os.path.join(os.getcwd(), "test_eltwise_operations.py"),
        os.path.join(os.getcwd(), "ttperf", "data", "test_eltwise_operations.py"),
        os.path.join(os.path.expanduser("~"), "ttperf", "test_eltwise_operations.py")
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return path

    return "test_eltwise_operations.py"


def extract_csv_path(output: str) -> str:
    """Extract the CSV file path from profiler output."""
    match = re.search(r"OPs csv generated at: (.+?\.csv)", output)
    if not match:
        logger.debug("Full output:\n%s", output)
        print("❌ CSV path not found in output.")
        sys.exit(1)
    csv_path = match.group(1).strip()
    if not os.path.exists(csv_path):
        print(f"❌ CSV file not found at path: {csv_path}")
        print(f"   Please verify the profiler completed successfully.")
        sys.exit(1)
    return csv_path


def get_device_kernel_duration(csv_path: str) -> float:
    """Read the CSV and return the total DEVICE KERNEL DURATION."""
    import pandas as pd  # deferred: keeps --help/--version/--list-ops fast
    df = pd.read_csv(csv_path)
    target_col = "DEVICE KERNEL DURATION [ns]"
    if target_col not in df.columns:
        available = ", ".join(df.columns.tolist())
        print(f"❌ '{target_col}' column not found in CSV.")
        print(f"   Available columns: {available}")
        sys.exit(1)
    return df[target_col].sum()


def find_csv_path(output: str) -> Optional[str]:
    """Extract the CSV path from profiler output without exiting on failure."""
    match = re.search(r"OPs csv generated at: (.+?\.csv)", output)
    if not match:
        return None
    csv_path = match.group(1).strip()
    return csv_path if os.path.exists(csv_path) else None


def safe_device_kernel_duration(csv_path: str) -> Optional[float]:
    """Sum DEVICE KERNEL DURATION for all rows in a CSV, or None on failure.

    Summing every row is correct for a single test case: a simple op has one
    row, and a composite op (e.g. swiglu) has one row per sub-op that together
    make up that case's total device time.
    """
    return read_device_kernel_duration(csv_path)[0]


NO_DURATIONS = "no durations"


def read_device_kernel_duration(csv_path: str) -> Tuple[Optional[float], Optional[str]]:
    """Return ``(total duration, None)`` or ``(None, reason)``.

    The reason is ``NO_DURATIONS`` when the CSV is fine but holds no device
    kernel duration at all (no rows, or the column is empty in every row, as
    happens when the device profiler was not active). Adding that up would
    give a "0.00 ns" that looks like a measurement, so it is reported as
    missing instead. Any other problem gives a short description.
    """
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        target_col = "DEVICE KERNEL DURATION [ns]"
        if target_col not in df.columns:
            return None, f"no '{target_col}' column"
        values = pd.to_numeric(df[target_col], errors='coerce').dropna()
        if values.empty:
            return None, NO_DURATIONS
        return float(values.sum()), None
    except Exception as e:
        logger.debug("Could not read duration from %s", csv_path, exc_info=True)
        return None, f"cannot read the CSV ({e})"


NO_DURATIONS_HINT = (
    "The profiler CSV contains no device kernel durations (the column is empty), "
    "so there is nothing to total.\n"
    "   This usually means the device profiler was not active for this run; "
    "check how tt-metal was built and started."
)


def extract_test_methods_from_file(file_path: str) -> dict:
    """Dynamically extract test method names from the test file."""
    try:
        with open(file_path, 'r') as f:
            content = f.read()

        tree = ast.parse(content)
        test_class = None
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == 'TestEltwiseOperations':
                test_class = node
                break

        if not test_class:
            return {}

        operation_mapping = {}
        for node in test_class.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith('test_'):
                operation_name = node.name[5:]
                operation_mapping[operation_name] = node.name

        return operation_mapping
    except Exception as e:
        logger.warning("Could not parse test file: %s", e)
        return {}


def get_operation_test_mapping() -> dict:
    """Get mapping of operation names to test methods in test_eltwise_operations.py."""
    test_file_path = get_test_file_path()

    if os.path.exists(test_file_path):
        return extract_test_methods_from_file(test_file_path)

    return {
        "add": "test_add",
        "relu": "test_relu",
        "sigmoid": "test_sigmoid",
        "tanh": "test_tanh",
        "gelu": "test_gelu",
        "sqrt": "test_sqrt",
        "exp": "test_exp",
        "log": "test_log",
        "sin": "test_sin",
        "cos": "test_cos",
    }


def is_operation_name(arg: str) -> bool:
    """Check if the argument is an operation name."""
    operation_mapping = get_operation_test_mapping()
    return arg.lower() in operation_mapping


def get_test_method_for_operation(operation_name: str) -> Optional[str]:
    """Get the test method name for a given operation."""
    operation_mapping = get_operation_test_mapping()
    return operation_mapping.get(operation_name.lower())


def parse_shape(shape_str) -> tuple:
    """Parse a shape like '1,1,32,32' (or a YAML list [1, 1, 32, 32]) to a tuple."""
    if isinstance(shape_str, (list, tuple)):
        parts = [str(x) for x in shape_str]
    else:
        parts = str(shape_str).strip().strip('()[]').split(',')
    try:
        shape = tuple(int(x.strip()) for x in parts)
        if not shape or any(dim <= 0 for dim in shape):
            raise ValueError("dimensions must be positive integers")
        return shape
    except ValueError:
        print(f"❌ Invalid shape format: {shape_str}. Expected format: 1,1,32,32")
        sys.exit(1)


def validate_dtype(dtype_str: str) -> str:
    """Validate and return dtype string."""
    dtype_aliases = {
        'bfloat16': 'bfloat16',
        'bf16': 'bfloat16',
        'float32': 'float32',
        'fp32': 'float32',
        'f32': 'float32',
        'int32': 'int32',
        'i32': 'int32'
    }
    dtype_lower = str(dtype_str).strip().lower()
    if dtype_lower in dtype_aliases:
        return dtype_aliases[dtype_lower]
    valid_options = sorted(set(dtype_aliases.keys()))
    print(f"❌ Invalid dtype: {dtype_str}. Valid options: {', '.join(valid_options)}")
    sys.exit(1)


def validate_layout(layout_str: str) -> str:
    """Validate and return layout string."""
    layout_aliases = {
        'tile': 'tile',
        'row_major': 'row_major',
        'rm': 'row_major',
        'rowmajor': 'row_major'
    }
    layout_lower = str(layout_str).strip().lower()
    if layout_lower in layout_aliases:
        return layout_aliases[layout_lower]
    valid_options = sorted(set(layout_aliases.keys()))
    print(f"❌ Invalid layout: {layout_str}. Valid options: {', '.join(valid_options)}")
    sys.exit(1)


def validate_memory_config(memory_config_str: str) -> str:
    """Validate and return memory configuration string."""
    memory_config_aliases = {
        'dram': 'dram',
        'l1': 'l1',
        'dram_interleaved': 'dram',
        'l1_memory': 'l1'
    }
    memory_config_lower = str(memory_config_str).strip().lower()
    if memory_config_lower in memory_config_aliases:
        return memory_config_aliases[memory_config_lower]
    valid_options = sorted(set(memory_config_aliases.keys()))
    print(f"❌ Invalid memory config: {memory_config_str}. Valid options: {', '.join(valid_options)}")
    sys.exit(1)


def set_test_configuration(
    shape: Optional[tuple],
    dtype: str,
    layout: str,
    memory_config: Optional[str] = None,
    operation_name: Optional[str] = None,
    quiet: bool = False,
    display_shape: Optional[tuple] = None
) -> None:
    """Set environment variables for test configuration.

    ``shape`` is None when no shape was requested: the variable is then left
    unset so every bundled test keeps its own default shape (``display_shape``
    is what gets printed in that case, when it is known).
    """
    if operation_name and operation_name.startswith('bitwise_'):
        dtype = 'int32'

    if shape is None:
        os.environ.pop('TTPERF_CUSTOM_SHAPE', None)
    else:
        os.environ['TTPERF_CUSTOM_SHAPE'] = str(shape)
    os.environ['TTPERF_CUSTOM_DTYPE'] = dtype
    os.environ['TTPERF_CUSTOM_LAYOUT'] = layout
    if memory_config:
        os.environ['TTPERF_CUSTOM_MEMORY_CONFIG'] = memory_config

    if not quiet:
        print(f"🔧 Using custom configuration:")
        if shape is None:
            shape = display_shape if display_shape is not None else "each operation's default"
        print(f"   Shape: {shape}")
        print(f"   Dtype: {dtype}")
        print(f"   Layout: {layout}")
        if memory_config:
            print(f"   Memory Config: {memory_config}")


def parse_simple_config(text: str) -> dict:
    """Parse the flat ``key: value`` config format without needing PyYAML.

    Covers everything the documented ``.ttperf.yaml`` uses: one ``key: value``
    per line, ``#`` comments, optional quotes, and ``[1, 1, 32, 32]`` lists
    (kept as text; parse_shape understands them). An INI file with a
    ``[defaults]`` section is also accepted, as in earlier versions.
    """
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line and not line.startswith('#')]
    if lines and lines[0].startswith('[') and lines[0].endswith(']'):
        import configparser
        cp = configparser.ConfigParser()
        cp.read_string(text)
        return dict(cp['defaults']) if 'defaults' in cp else {}

    config = {}
    for line in lines:
        if line in ('---', '...'):
            continue
        key, sep, value = line.partition(':')
        key = key.strip()
        if not sep or not key or ' ' in key:
            raise ValueError(f"cannot parse line: {line!r}")
        comment = value.find(' #')
        if comment != -1:
            value = value[:comment]
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if value and value.lower() not in ('null', '~'):
            config[key] = value
    return config


def load_config_file() -> dict:
    """Load defaults from ./.ttperf.yaml or ~/.ttperf.yaml if present.

    Uses PyYAML when it is installed and a small built-in parser otherwise, so
    the documented flat config works with a plain ``pip install ttperf``. A
    broken config file is reported as a warning and never aborts the run.
    """
    config = {}
    candidates = [
        os.path.join(os.getcwd(), '.ttperf.yaml'),
        os.path.expanduser('~/.ttperf.yaml'),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    text = f.read()
                try:
                    import yaml
                except ImportError:
                    loaded = parse_simple_config(text)
                else:
                    loaded = yaml.safe_load(text)
                if isinstance(loaded, dict):
                    config = loaded
                    logger.debug("Loaded config from %s", path)
                elif loaded is not None:
                    logger.warning("Ignoring config file %s: expected 'key: value' entries", path)
            except Exception as e:
                logger.warning("Could not load config file %s: %s", path, e)
            break
    return config


def print_help(quiet: bool = False) -> None:
    print("""ttperf - TT-Metal Performance Profiler

Usage: ttperf [OPTIONS] [PROFILE_NAME] [pytest] <test_path | operation...>

Examples:
  ttperf test_performance.py                    # Auto-generated profile: test_performance
  ttperf my_profile pytest test_performance.py  # Custom profile name: my_profile
  ttperf tests/test_ops.py::test_matmul         # Auto-generated profile: test_matmul
  ttperf add                                    # Profile specific operation: add
  ttperf my_profile add                         # Custom profile name for operation
  ttperf add subtract multiply                  # Several operations, one after the other
  ttperf add --shape 1,1,32,32 --dtype bf16 --layout tile
  ttperf relu --dtype fp32 --layout rm
  ttperf add --dram
  ttperf relu --l1
  ttperf add --json new.json --baseline old.json --max-regression 5

Options:
  --version               Show version information
  --help, -h              Show this help message
  --list-ops, -l          List all supported operations
  --debug, -d             Show real-time debug output
  --verbose, -v           Enable verbose logging (logger.debug messages)
  --quiet, -q             Suppress decorative/emoji output (useful for CI)
  --shape SHAPE           Tensor shape (e.g., 1,1,32,32)
  --dtype DTYPE           Data type (bfloat16/bf16, float32/fp32/f32, int32/i32)
  --layout LAYOUT         Memory layout (tile, row_major/rm)
  --memory-config CONFIG  Memory configuration (dram, l1)
  --dram                  Use DRAM memory (default)
  --l1                    Use L1 memory
  --output-dir DIR        Copy generated CSV to this directory after profiling
  --json FILE             Also write the results as JSON to FILE (for CI/scripts)
  --baseline FILE         Compare durations with an earlier --json report
  --max-regression PCT    With --baseline: exit 1 if a case is more than PCT
                          percent slower than the baseline
  --no-split              Profile all parametrized cases in a single run
                          (default: each case is profiled individually)

Arguments:
  PROFILE_NAME            Optional name for the profiling session
  test_path               Path to test file or specific test method
  operation               Operation name to profile (e.g., add, relu, sqrt);
                          several can be given: ttperf add relu sqrt

Config File:
  ttperf reads defaults from ~/.ttperf.yaml or ./.ttperf.yaml (local takes priority).
  CLI flags always override config file values.

Environment Variables:
  PYTHONPATH             Path to tt-metal installation (optional)
  TT_METAL_HOME          Path to tt-metal installation (optional)

  Without either, ttperf looks for tt-metal in the current directory and its parents.

For more information, visit: https://ttperf.aswincloud.com""")


_TERNARY_OPS = frozenset({"where", "mac", "addcdiv", "addcmul", "lerp"})
_REDUCTION_OPS = frozenset({"max", "min", "mean", "sum", "prod", "var", "std", "cumsum", "cumprod"})
_COMPLEX_OPS = frozenset({"complex_tensor", "real", "imag", "angle", "conj", "polar", "complex_recip"})
_BINARY_OPS = frozenset({
    "add", "subtract", "multiply", "divide", "gt", "lt", "eq", "ne", "ge", "le",
    "logical_and", "logical_or", "logical_xor", "atan2", "hypot", "logaddexp",
    "logaddexp2", "maximum", "minimum", "pow", "fmod", "remainder",
    "squared_difference", "bitwise_and", "bitwise_or", "bitwise_xor",
    "mul", "sub", "rpow", "rdiv", "ldexp", "xlogy", "nextafter", "bias_gelu",
    "addalpha", "subalpha", "isclose",
    "bitwise_left_shift", "bitwise_right_shift", "assign", "round_binary", "clip_binary",
})
# In-place variants end in "_" and are binary, except this one.
_UNARY_INPLACE_OPS = frozenset({"logical_not_"})


def categorize_operation(op: str) -> str:
    """Category shown by ``--list-ops`` (and the website) for an operation."""
    if op.endswith("_bw"):
        return "Backward"
    if op in _TERNARY_OPS:
        return "Ternary"
    if op in _REDUCTION_OPS:
        return "Reduction"
    if op in _COMPLEX_OPS:
        return "Complex"
    if op in _UNARY_INPLACE_OPS:
        return "Unary"
    if op in _BINARY_OPS or op.endswith("_"):
        return "Binary"
    return "Unary"


def print_supported_operations(quiet: bool = False) -> None:
    """Print all supported operations."""
    operation_mapping = get_operation_test_mapping()
    operations = sorted(operation_mapping.keys())

    print("Supported Operations:")
    print("=" * 50)

    categories: Dict[str, List[str]] = {
        "Unary": [],
        "Binary": [],
        "Ternary": [],
        "Reduction": [],
        "Complex": [],
        "Backward": []
    }

    for op in operations:
        categories[categorize_operation(op)].append(op)

    for category, ops in categories.items():
        if ops:
            print(f"\n{category} Operations ({len(ops)}):")
            print("-" * 30)
            for i, op in enumerate(ops):
                print(f"  {op:<20}", end="")
                if (i + 1) % 3 == 0:
                    print()
            if len(ops) % 3 != 0:
                print()

    print(f"\n\nTotal: {len(operations)} operations supported")


def generate_profile_name(test_cmd: str) -> str:
    """Generate a profile name from the test command/path.

    The profiler uses the name as a directory, so an explicit parametrized id
    (``file.py::test_x[a/b]``) is folded into a safe suffix (``test_x_a_b``),
    the same way per-case runs name their profiles.
    """
    if "::" in test_cmd:
        node, bracket, params = test_cmd.partition("[")
        base = node.split("::")[-1]
        if bracket and test_cmd.endswith("]") and base:
            return f"{base}_{sanitize_for_name(params[:-1])}"
        return base or "profile"
    if test_cmd.endswith(".py"):
        filename = os.path.splitext(os.path.basename(test_cmd))[0]
        return filename
    # A directory is often written with a trailing slash (tests/unit/).
    return os.path.basename(test_cmd.rstrip("/" + os.sep)) or "profile"


def suggest_operations(word: str, limit: int = 3) -> List[str]:
    """Operation names that look like ``word`` (for "did you mean" hints)."""
    import difflib
    return difflib.get_close_matches(word.lower(), sorted(get_operation_test_mapping()), n=limit, cutoff=0.6)


def missing_test_path(test_cmd: str) -> Optional[str]:
    """Return the file/directory part of ``test_cmd`` when it does not exist.

    The profiler takes a while to start and, on a real machine, grabs the
    device; a mistyped path should be reported before any of that happens.
    The path is looked up from the current directory and from the tt-metal
    root, so nothing that pytest could resolve is rejected.
    """
    return resolve_test_path(test_cmd)[1]


def resolve_test_path(test_cmd: str) -> Tuple[str, Optional[str]]:
    """Return ``(test_cmd to run, missing path or None)``.

    A path that exists from the current directory is used as written. One that
    only exists below the tt-metal root (``tests/ttnn/...`` typed from some
    other directory, with ``TT_METAL_HOME`` or ``PYTHONPATH`` pointing at the
    checkout) is rewritten to that location: the profiler runs pytest from the
    current directory, where the path as typed would not be found.
    """
    path, sep, node = test_cmd.partition('::')
    if not path or os.path.exists(path):
        return test_cmd, None
    if not os.path.isabs(path):
        candidate = os.path.join(find_tt_metal_path(), path)
        if os.path.exists(candidate):
            return candidate + sep + node, None
    return test_cmd, path


def parse_args(argv: List[str]) -> Tuple:
    """Parse CLI arguments; see parse_cli. Returns the options as a tuple."""
    o = parse_cli(argv)
    return (o['name'], o['test_cmd'], o['debug'], o['custom_config'], o['quiet'],
            o['output_dir'], o['no_split'], o['json_path'])


def parse_cli(argv: List[str]) -> dict:
    """Parse CLI arguments, applying config file defaults first.

    Returns a dict of options. ``operation_cases`` is set when several
    operation names were given (``ttperf add relu``): one case per operation,
    each with its own profile name, to be profiled one after the other.
    """
    # Load config file defaults
    file_config = load_config_file()

    if "--version" in argv:
        print(f"ttperf version {__version__}")
        sys.exit(0)

    if "--help" in argv or "-h" in argv:
        print_help()
        sys.exit(0)

    if "--list-ops" in argv or "-l" in argv:
        print_supported_operations()
        sys.exit(0)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--debug', '-d', action='store_true')
    parser.add_argument('--verbose', '-v', action='store_true')
    parser.add_argument('--quiet', '-q', action='store_true')
    parser.add_argument('--shape', type=str, default=file_config.get('shape'))
    parser.add_argument('--dtype', type=str, default=file_config.get('dtype'))
    parser.add_argument('--layout', type=str, default=file_config.get('layout'))
    parser.add_argument('--memory-config', type=str.lower, choices=['dram', 'l1'],
                        default=file_config.get('memory_config', 'dram'))
    parser.add_argument('--dram', action='store_const', const='dram', dest='memory_config')
    parser.add_argument('--l1', action='store_const', const='l1', dest='memory_config')
    parser.add_argument('--output-dir', type=str, default=file_config.get('output_dir'))
    parser.add_argument('--no-split', action='store_true')
    parser.add_argument('--json', dest='json_path', type=str, default=None)

    args, remaining = parser.parse_known_args(argv)

    # Configure logging based on --verbose
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format='%(levelname)s: %(message)s')
    else:
        logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

    name = None
    test_cmd = None
    custom_config = None
    operation_name = None
    operations: List[str] = []   # operation names, in the order given
    test_paths: List[str] = []   # test files / directories / node ids
    names: List[str] = []        # anything else: the profile name

    unknown_flags = [arg for arg in remaining if arg.startswith('-') and not os.path.exists(arg)]
    if unknown_flags:
        print(f"❌ Unknown option: {unknown_flags[0]}")
        print("   Run 'ttperf --help' to see the available options.")
        sys.exit(2)

    for arg in remaining:
        # A bare word that names an operation is the operation, even when a
        # file or directory of the same name (log, max, var, ...) happens to
        # exist in the current directory. Anything written as a path
        # (./log, tests/log, log.py) is still treated as a test path.
        is_bare_word = "/" not in arg and os.sep not in arg
        if arg.endswith(".py") or "::" in arg:
            test_paths.append(arg)
        elif arg.lower() == "pytest" and not os.path.exists(arg):
            continue
        elif is_bare_word and is_operation_name(arg):
            if os.path.exists(arg) and not args.quiet:
                print(f"Note: '{arg}' is also a path in this directory; profiling the "
                      f"operation. Use ./{arg} to profile the path instead.")
            # Operation names are lower-case; accept any casing on the CLI.
            if arg.lower() not in operations:
                operations.append(arg.lower())
        elif os.path.exists(arg):
            test_paths.append(arg)
        elif not is_bare_word and resolve_test_path(arg)[1] is None:
            # A directory below the tt-metal root, typed from somewhere else
            # (tests/ttnn/unit_tests with TT_METAL_HOME set).
            test_paths.append(arg)
        else:
            names.append(arg)

    if not operations and not test_paths:
        if names:
            # A lone unknown word is almost always a mistyped operation or
            # path; say so instead of printing the whole help text.
            word = names[-1]
            print(f"❌ '{word}' is not a supported operation or an existing test path.")
            similar = suggest_operations(word)
            if similar:
                print(f"   Did you mean: {', '.join(similar)}?")
            print("   Run 'ttperf --list-ops' to see every operation, or 'ttperf --help' for usage.")
        else:
            print("❌ Test file/path or operation name not found in arguments.")
            print_help()
        sys.exit(1)

    # Every target given is profiled or the run is refused; none is dropped
    # silently (earlier, `ttperf add relu` profiled only relu).
    if len(test_paths) > 1 or (test_paths and operations) or len(names) > 1:
        if len(names) > 1:
            print(f"❌ Unexpected arguments: {' '.join(names)}")
            print("   Only one profile name can be given; the other words are not "
                  "supported operations or existing test paths.")
            for word in names:
                similar = suggest_operations(word)
                if similar:
                    print(f"   '{word}': did you mean {', '.join(similar)}?")
        elif test_paths and operations:
            print(f"❌ Cannot mix operation names ({', '.join(operations)}) with a test path "
                  f"({', '.join(test_paths)}) in one run.")
            print(f"   To profile a path named like an operation, write it as ./{operations[0]}. "
                  "A profile name cannot be an operation name.")
        else:
            print(f"❌ Only one test path can be profiled per run (got: {', '.join(test_paths)}).")
            print("   Pass their common directory instead, or run ttperf once per path.")
        sys.exit(2)

    if names:
        name = names[0]
    if operations:
        operation_name = operations[0]
        test_file_path = get_test_file_path()
        test_cmd = (f"{test_file_path}::TestEltwiseOperations::"
                    f"{get_test_method_for_operation(operation_name)}")
    else:
        test_cmd = test_paths[0]

    # Only treat config as "custom" when the user actually passed a config flag
    # on the command line. We can't rely on parsed args because --memory-config
    # defaults to 'dram', which would make every op run look custom.
    config_flag_prefixes = ('--shape', '--dtype', '--layout', '--memory-config', '--dram', '--l1')
    # argparse also accepts unambiguous abbreviations (e.g. --shap), so match
    # on the option name as a prefix of a config flag, not only exact tokens.
    user_passed_config = any(
        len(opt) > 2 and flag.startswith(opt)
        for opt in (tok.split('=', 1)[0] for tok in argv if tok.startswith('--'))
        for flag in config_flag_prefixes
    )
    # Defaults from ~/.ttperf.yaml / ./.ttperf.yaml count too, but only for
    # operation runs: they must not trigger the "only works with operation
    # names" warning every time a plain test file is profiled.
    file_has_config = any(
        file_config.get(key) is not None
        for key in ('shape', 'dtype', 'layout', 'memory_config')
    )
    is_operation_run = bool(test_cmd and "test_eltwise_operations.py" in test_cmd)

    if user_passed_config or (file_has_config and is_operation_run):
        if is_operation_run:
            shape_requested = bool(args.shape)
            requested_config = {
                'shape': parse_shape(args.shape) if shape_requested else (1, 1, 32, 32),
                'dtype': validate_dtype(args.dtype) if args.dtype else "bfloat16",
                'layout': validate_layout(args.layout) if args.layout else "tile",
                'memory_config': (validate_memory_config(args.memory_config)
                                  if args.memory_config else "dram"),
            }

            # What the summary and the report show is what the test really
            # runs with: some bundled tests exist for one dtype only (bitwise
            # is int32, complex is float32) and, without --shape, each keeps
            # its own default shape. With several operations this is worked
            # out per operation further down.
            if operations:
                custom_config = effective_operation_config(
                    operations[0], requested_config, shape_requested)
            else:
                custom_config = dict(requested_config)
            shown = custom_config if len(operations) <= 1 else requested_config

            # Without --shape the variable stays unset, so each test falls
            # back to its own default shape.
            set_test_configuration(
                shown['shape'] if shape_requested else None,
                shown['dtype'], shown['layout'], shown['memory_config'], quiet=args.quiet,
                display_shape=shown['shape'] if len(operations) <= 1 else None)
        else:
            if not args.quiet:
                print("Warning: Custom configuration options only work with operation names, not test files.")

    operation_cases = None
    if len(operations) > 1:
        # One case per operation. Labels and profile names are the ones a
        # single-operation run uses, so reports stay comparable (--baseline).
        operation_cases = []
        for op in operations:
            method = get_test_method_for_operation(op)
            case = {
                'cmd': f"{test_file_path}::TestEltwiseOperations::{method}",
                'label': f"TestEltwiseOperations::{method}",
                'name': f"{name}_{op}" if name else method,
            }
            if custom_config:
                # What the report records for this case: the configuration
                # this operation's test really runs with.
                case['config'] = effective_operation_config(
                    op, requested_config, shape_requested)
            operation_cases.append(case)
        if not name:
            name = "ops"
            if not args.quiet:
                print("Auto-generated profile names: "
                      + ", ".join(case['name'] for case in operation_cases))
    elif not name:
        name = generate_profile_name(test_cmd)
        if not args.quiet:
            print(f"Auto-generated profile name: {name}")

    output_dir = os.path.expanduser(str(args.output_dir)) if args.output_dir else None

    json_path = os.path.expanduser(str(args.json_path)) if args.json_path else None

    return {
        'name': name,
        'test_cmd': test_cmd,
        'debug': args.debug,
        'custom_config': custom_config,
        'quiet': args.quiet,
        'output_dir': output_dir,
        'no_split': args.no_split,
        'json_path': json_path,
        'operation_cases': operation_cases,
    }


TRACY_TOOL_RELPATH = os.path.join("tools", "tracy", "profile_this.py")


def _has_tracy_tool(path: str) -> bool:
    """True when ``path`` looks like a tt-metal checkout (it has the profiler)."""
    return bool(path) and os.path.isfile(os.path.join(path, TRACY_TOOL_RELPATH))


def _ancestors(path: str) -> List[str]:
    """``path`` followed by each of its parent directories, up to the root."""
    chain = []
    current = os.path.abspath(path)
    while True:
        chain.append(current)
        parent = os.path.dirname(current)
        if parent == current:  # reached the filesystem root
            return chain
        current = parent


def find_tt_metal_path() -> str:
    """Find the tt-metal checkout, in order of preference.

    A directory is recognised by what it contains (the tracy profiler script),
    so a checkout does not have to be called ``tt-metal``. Search order:

    1. ``PYTHONPATH`` entries (and their parent directory)
    2. ``TT_METAL_HOME``, the variable tt-metal's own setup uses
    3. the current directory and its parents

    When nothing contains the profiler, the older name-based guess is used so
    the caller can still report where it looked.
    """
    pythonpath_entries = [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]

    for path in pythonpath_entries:
        for candidate in (path, os.path.dirname(path.rstrip(os.sep))):
            if _has_tracy_tool(candidate):
                return candidate.rstrip(os.sep) or candidate

    tt_metal_home = os.environ.get('TT_METAL_HOME', '').strip()
    if tt_metal_home:
        tt_metal_home = os.path.expanduser(tt_metal_home)
        if _has_tracy_tool(tt_metal_home):
            return tt_metal_home.rstrip(os.sep) or tt_metal_home

    cwd = os.getcwd()
    for candidate in _ancestors(cwd):
        if _has_tracy_tool(candidate):
            return candidate

    # Fallback: nothing has the profiler. Guess by directory name.
    for path in pythonpath_entries:
        if 'tt-metal' in path:
            if path.endswith('tt-metal') or os.path.basename(path) == 'tt-metal':
                if os.path.exists(path) and os.path.isdir(path):
                    return path
            parent = os.path.dirname(path)
            if os.path.basename(parent) == 'tt-metal' and os.path.isdir(parent):
                return parent

    if tt_metal_home and os.path.isdir(tt_metal_home):
        return tt_metal_home

    for candidate in _ancestors(cwd):
        if os.path.basename(candidate) == 'tt-metal':
            return candidate

    return cwd


def build_profile_command(name: str, test_cmd: str) -> str:
    """Build the tracy profile command string.

    Every user-controlled piece (tool path, profile name, test target) is
    shell-quoted, so paths with spaces and parametrized ids such as
    ``test_x[a b]`` reach pytest intact and nothing in them is interpreted by
    the shell. Plain names and paths are left exactly as they were.
    """
    name_arg = f"-n {shlex.quote(name)} " if name else ""
    tt_metal_path = find_tt_metal_path()

    tracy_tool = os.path.join(tt_metal_path, TRACY_TOOL_RELPATH)
    if not os.path.exists(tracy_tool):
        # Nothing can be profiled without it: stop here instead of running a
        # command that cannot exist and reporting a confusing "CSV not found".
        print(f"❌ Tracy tool not found at {tracy_tool}")
        print(f"   Detected tt-metal path: {tt_metal_path}")
        print(f"   Point ttperf at your tt-metal checkout with one of:")
        print(f"      - export PYTHONPATH=/path/to/tt-metal")
        print(f"      - export TT_METAL_HOME=/path/to/tt-metal")
        print(f"      - cd /path/to/tt-metal   (any subdirectory works)")
        sys.exit(1)

    inner_cmd = f"pytest {shlex.quote(test_cmd)}"
    return f"{shlex.quote(tracy_tool)} {name_arg}-c {shlex.quote(inner_cmd)}"


def extract_config_from_csv(csv_path: str) -> dict:
    """Extract test configuration from the first row of the CSV file.

    Only values the CSV actually contains are returned: a missing or empty
    column is left out rather than replaced by a default, so the summary and
    the JSON report never show a configuration that was not measured.
    """
    config: dict = {}
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        if len(df) > 0:
            row = df.iloc[0]

            def cell(*columns: str) -> Optional[str]:
                """First non-empty value among ``columns``, as text."""
                for column in columns:
                    if column not in row.index:
                        continue
                    value = row[column]
                    if pd.isna(value):
                        continue
                    text = str(value).strip()
                    if text:
                        return text
                return None

            dims = []
            for axis in ('W', 'Z', 'Y', 'X'):
                dim = cell(f'INPUT_0_{axis}_PAD[LOGICAL]')
                if dim is None:
                    continue
                # Cells look like "32[32]" (padded[logical]); keep the first.
                dim = dim.split('[')[0].strip()
                if dim.endswith('.0'):  # a numeric column read as float
                    dim = dim[:-2]
                if dim:
                    dims.append(dim)
            if dims:
                config['shape'] = ", ".join(dims)

            dtype = cell('OUTPUT_0_DATATYPE', 'INPUT_0_DATATYPE')
            if dtype:
                config['dtype'] = dtype.lower()

            layout = cell('OUTPUT_0_LAYOUT', 'INPUT_0_LAYOUT')
            if layout:
                config['layout'] = layout.lower()

            memory = cell('OUTPUT_0_MEMORY', 'INPUT_0_MEMORY')
            if memory:
                config['memory_config'] = 'l1' if 'L1' in memory.upper() else 'dram'

    except Exception as e:
        logger.warning("Could not extract config from CSV: %s", e)

    return config


_ANSI_ESCAPE = re.compile(r'\x1b\[[0-9;]*m')
_SUMMARY_OUTCOMES = {
    'passed', 'failed', 'error', 'errors', 'skipped', 'xfailed', 'xpassed',
    'warning', 'warnings', 'deselected', 'rerun',
}


def parse_pytest_summary(output: str) -> Optional[Dict[str, int]]:
    """Return the outcome counts from pytest's final summary line, if present.

    Looks for the last line shaped like ``== 1 failed, 2 passed in 3.21s ==``
    (with or without the ``=`` rule) and returns e.g. ``{'failed': 1,
    'passed': 2}``. Only that line is trusted, so numbers in device or test
    logs ("2 failed sends", "0 errors") cannot be mistaken for the result.
    """
    for raw_line in reversed(output.splitlines()):
        line = _ANSI_ESCAPE.sub('', raw_line).strip().strip('=').strip()
        head, sep, _timing = line.rpartition(' in ')
        if not sep or not head:
            continue
        counts: Dict[str, int] = {}
        for part in head.split(','):
            tokens = part.split()
            if len(tokens) != 2 or not tokens[0].isdigit() or tokens[1] not in _SUMMARY_OUTCOMES:
                counts = {}
                break
            counts[tokens[1].rstrip('s') if tokens[1] in ('errors', 'warnings') else tokens[1]] = int(tokens[0])
        if counts:
            return counts
    return None


def detect_test_status(output: str) -> str:
    """Classify a profiler run as PASSED / FAILED / ERROR / SKIPPED / unknown."""
    counts = parse_pytest_summary(output)
    if counts is not None:
        if counts.get('failed', 0) > 0:
            return 'FAILED'
        if counts.get('error', 0) > 0:
            return 'ERROR'
        if counts.get('passed', 0) > 0 or counts.get('xpassed', 0) > 0:
            return 'PASSED'
        if counts.get('skipped', 0) > 0 or counts.get('xfailed', 0) > 0:
            return 'SKIPPED'
        return 'unknown'

    # No summary line (truncated or unusual output): fall back to scanning.
    passed = re.search(r'(\d+) passed', output)
    failed = re.search(r'(\d+) failed', output)
    errored = re.search(r'(\d+) error', output)
    if failed and int(failed.group(1)) > 0:
        return 'FAILED'
    if errored and int(errored.group(1)) > 0:
        return 'ERROR'
    if passed and int(passed.group(1)) > 0:
        return 'PASSED'
    if 'PASSED' in output:
        return 'PASSED'
    if 'FAILED' in output:
        return 'FAILED'
    return 'unknown'


_EXCERPT_PREFIXES = ('E  ', 'FAILED ', 'ERROR ', 'ERROR: ', 'SKIPPED [')


def failure_excerpt(output: str, limit: int = 8) -> List[str]:
    """The lines of pytest's output that say why a test did not pass.

    Picks pytest's own error lines (``E   ...``) and its short summary /
    collection errors (``FAILED ...``, ``ERROR ...``, ``SKIPPED [n] ...``),
    without duplicates, at most ``limit`` of them. Empty when nothing in the
    output looks like one.
    """
    picked: List[str] = []
    for raw_line in output.splitlines():
        line = _ANSI_ESCAPE.sub('', raw_line).rstrip()
        if not line.startswith(_EXCERPT_PREFIXES):
            continue
        if len(line) > 200:
            line = line[:197] + '...'
        if line not in picked:
            picked.append(line)
            if len(picked) >= limit:
                break
    return picked


def print_failure_details(status: str, excerpt: List[str], indent: str = "") -> None:
    """Say why a case did not pass, as far as the test output tells."""
    if excerpt:
        print(f"{indent}From the test output ({status}):")
        for line in excerpt:
            print(f"{indent}    {line}")


def extract_test_config_and_status(output: str, csv_path: Optional[str] = None,
                                   test_cmd: Optional[str] = None) -> dict:
    """Extract test configuration and pass/fail status from output and CSV.

    ``test_cmd`` is the target that was profiled. When it names a test function
    (``file.py::test_x`` or ``file.py::TestClass::test_x[param]``) that name is
    used; the output is only searched for a name when the target is a whole
    file, class or directory.
    """
    result: dict = {
        'config': {},
        'status': 'unknown',
        'test_name': 'unknown'
    }

    # Anchor on '::test_' so we capture the test function name (works for both
    # function- and class-based tests) and never the filename (e.g. test_x.py).
    test_match = re.search(r'::test_([a-zA-Z0-9_]+)', output)
    target_function = ''
    if test_cmd and '::' in test_cmd:
        target_function = test_cmd.partition('[')[0].rsplit('::', 1)[1]
    if target_function.startswith('test_') and len(target_function) > 5:
        # pytest only prints node ids when it is verbose, so without this a
        # quiet run of tests/test_demo.py::test_x was labelled "demo".
        result['test_name'] = target_function[5:]
    elif test_match:
        result['test_name'] = test_match.group(1)
    else:
        test_method_match = re.search(r'\btest_([a-zA-Z0-9_]+)', output)
        if test_method_match:
            result['test_name'] = test_method_match.group(1)

    if csv_path and os.path.exists(csv_path):
        csv_config = extract_config_from_csv(csv_path)
        if csv_config:
            result['config'] = csv_config

    if not result['config']:
        shape_match = re.search(r'Using.*?configuration.*?Shape:\s*\(([^)]+)\)', output, re.IGNORECASE)
        if shape_match:
            result['config']['shape'] = shape_match.group(1)

        dtype_match = re.search(r'Using.*?configuration.*?Dtype:\s*(bfloat16|float32|int32)', output, re.IGNORECASE)
        if dtype_match:
            result['config']['dtype'] = dtype_match.group(1)

        layout_match = re.search(r'Using.*?configuration.*?Layout:\s*(tile|row_major)', output, re.IGNORECASE)
        if layout_match:
            result['config']['layout'] = layout_match.group(1).lower()

    if result['test_name'].startswith('bitwise_') and not result['config'].get('dtype'):
        result['config']['dtype'] = 'int32'

    result['status'] = detect_test_status(output)

    return result


def print_test_summary(
    test_info: dict,
    csv_path: str,
    duration: Optional[float],
    custom_config: Optional[dict] = None,
    quiet: bool = False
) -> None:
    """Print a comprehensive test summary."""
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Test: {test_info['test_name']}")
    print(f"Status: {test_info['status']}")

    if custom_config:
        config_str = []
        for key in ('shape', 'dtype', 'layout', 'memory_config'):
            if key in custom_config:
                config_str.append(f"{key}={custom_config[key]}")
        print(f"Configuration: {', '.join(config_str)} (custom)")
    elif test_info['config']:
        config_str = []
        for key in ('shape', 'dtype', 'layout', 'memory_config'):
            if key in test_info['config']:
                config_str.append(f"{key}={test_info['config'][key]}")
        print(f"Configuration: {', '.join(config_str)}")
    else:
        # Only a bundled operation has a known default configuration; for any
        # other test there is nothing to expect.
        expected_config = (
            get_expected_config_for_operation(test_info['test_name'])
            if is_operation_name(test_info['test_name']) else None
        )
        if expected_config:
            config_str = []
            for key in ('shape', 'dtype', 'layout', 'memory_config'):
                if key in expected_config:
                    config_str.append(f"{key}={expected_config[key]}")
            print(f"Configuration: {', '.join(config_str)} (expected)")
        else:
            print("Configuration: Not detected")

    print(f"CSV Path: {csv_path}")
    if duration is None:
        print("DEVICE KERNEL DURATION [ns] total: n/a")
    else:
        print(f"DEVICE KERNEL DURATION [ns] total: {duration:.2f} ns")
    print("=" * 60)


def sanitize_for_name(label: str) -> str:
    """Turn a test-case label into a filesystem/profile-safe name fragment."""
    cleaned = re.sub(r'[^A-Za-z0-9]+', '_', label).strip('_')
    return (cleaned[:80] or 'case')


def _resolve_collected_file(collected: str, target_dir: str) -> Optional[str]:
    """Map a file from ``pytest --collect-only`` output to a usable path.

    pytest prints node ids relative to its rootdir, which is some parent of the
    target directory and not necessarily the current directory. Returns the
    file's path (relative to the cwd when ``target_dir`` is relative), or None
    when it cannot be found inside ``target_dir``.
    """
    target_abs = os.path.abspath(target_dir)
    if os.path.isabs(collected):
        candidates = [collected]
    else:
        candidates = [os.path.join(base, collected) for base in _ancestors(target_abs)]
    for candidate in candidates:
        candidate = os.path.normpath(candidate)
        if not os.path.isfile(candidate):
            continue
        if os.path.commonpath([candidate, target_abs]) != target_abs:
            continue
        return candidate if os.path.isabs(target_dir) else os.path.relpath(candidate)
    return None


def enumerate_test_cases(test_cmd: str, quiet: bool = False) -> List[Dict[str, str]]:
    """Enumerate individual (parametrized) test cases for a test target.

    Uses ``pytest --collect-only`` to discover every parametrized case, so each
    case can be profiled in its own isolated run. Returns a list of
    ``{'cmd': <node id>, 'label': <in-file id>}``. Falls back to a single entry
    when collection is not possible or only one case exists.
    """
    file_path = test_cmd.split('::', 1)[0]
    target_is_dir = os.path.isdir(file_path)

    def single() -> List[Dict[str, str]]:
        label = test_cmd.split('::', 1)[1] if '::' in test_cmd else os.path.basename(test_cmd)
        return [{'cmd': test_cmd, 'label': label}]

    # An explicit parametrized case (ends with ']') can't be split further.
    if test_cmd.endswith(']'):
        return single()

    # Override addopts (tt-metal sets -vvs, which forces the verbose tree view)
    # so --collect-only -q emits flat, parseable node ids.
    # Passed as an argument list (no shell), so the test path is never
    # interpreted by a shell, whatever characters it contains.
    collect_cmd = [
        'python3', '-m', 'pytest', test_cmd, '--collect-only', '-q',
        '-o', 'addopts=', '-p', 'no:cacheprovider',
    ]
    try:
        result = subprocess.run(
            collect_cmd, capture_output=True, text=True, timeout=600
        )
    except Exception as e:
        logger.debug("Test collection failed: %s", e)
        return single()

    cases: List[Dict[str, str]] = []
    seen = set()
    for line in result.stdout.splitlines():
        line = line.strip()
        if '::' not in line:
            continue
        if line.startswith(('<', 'ERROR', 'E ', 'warning', 'WARNING', 'platform', 'rootdir')):
            continue
        collected_file, in_file_id = line.split('::', 1)
        if target_is_dir:
            # A directory holds several files: each case must be addressed by
            # its own file, and the label says which file it came from.
            node_file = _resolve_collected_file(collected_file, file_path)
            if node_file is None:
                logger.debug("Cannot locate collected file %s; not splitting", collected_file)
                return single()
            label = f"{os.path.relpath(node_file, file_path)}::{in_file_id}"
        else:
            node_file = file_path
            label = in_file_id
        node_cmd = f"{node_file}::{in_file_id}"
        if node_cmd in seen:
            continue
        seen.add(node_cmd)
        cases.append({'cmd': node_cmd, 'label': label})

    return cases or single()


def stop_profiler(process: "subprocess.Popen", grace: float = 10.0) -> None:
    """Stop a running profiler and every process it started.

    Sends Ctrl-C (SIGINT) to the profiler's process group first, so tracy and
    pytest can shut the device down cleanly, then SIGTERM, then SIGKILL, each
    after ``grace`` seconds. A second Ctrl-C while waiting skips to SIGKILL.
    """
    if os.name != 'posix':
        process.terminate()
        return

    pgid = process.pid  # start_new_session made the shell the group leader

    def send(sig: int) -> None:
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def group_alive() -> bool:
        process.poll()  # reap the shell so it does not linger as a zombie
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            send(sig)
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                if not group_alive():
                    return
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    send(signal.SIGKILL)
    # Wait for the whole group, not just the shell: its children disappear a
    # moment later, once they have exited and been reaped.
    deadline = time.monotonic() + 2
    while group_alive() and time.monotonic() < deadline:
        time.sleep(0.05)


def _exit_on_sigterm(signum, frame) -> None:
    """SIGTERM handler: unwind like sys.exit so cleanup and the report run."""
    sys.exit(128 + signum)


def profile_one(name: str, test_cmd: str, debug: bool) -> str:
    """Run the tracy profiler once for a single test target; return its output."""
    profile_cmd = build_profile_command(name, test_cmd)
    logger.debug("Profile command: %s", profile_cmd)

    if debug:
        print(f"Running: {profile_cmd}\n")

    process = subprocess.Popen(
        profile_cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1,
        # Own session (and so own process group): the shell, profile_this.py,
        # pytest and the capture tool can then be stopped together instead of
        # leaving strays that keep the device busy.
        start_new_session=(os.name == 'posix'),
    )

    output_lines: List[str] = []
    try:
        for line in process.stdout:
            if debug:
                print(line, end="")
            output_lines.append(line)
    except KeyboardInterrupt:
        stop_profiler(process)
        print("❌ Aborted.")
        sys.exit(130)
    except SystemExit:
        # ttperf itself was asked to terminate (see _exit_on_sigterm).
        stop_profiler(process)
        raise

    process.wait()
    return "".join(output_lines)


def print_per_case_summary(results: List[dict], quiet: bool = False) -> None:
    """Print an isolated per-case performance summary (durations never summed)."""
    print("\n" + "=" * 60)
    print(f"PER-CASE PERFORMANCE SUMMARY ({len(results)} cases)")
    print("=" * 60)
    for i, r in enumerate(results, 1):
        print(f"[{i}] {r['label']}")
        print(f"    Status: {r['status']}")
        print_failure_details(r['status'], (r.get('details') or [])[:4], indent="    ")
        cfg = r.get('config') or {}
        if cfg:
            parts = [f"{k}={cfg[k]}" for k in ('shape', 'dtype', 'layout', 'memory_config') if k in cfg]
            if parts:
                print(f"    Config: {', '.join(parts)}")
        if r.get('duration') is not None:
            print(f"    DEVICE KERNEL DURATION [ns]: {r['duration']:.2f} ns")
        else:
            print(f"    DEVICE KERNEL DURATION [ns]: n/a")
        if r.get('csv_path'):
            print(f"    CSV: {r['csv_path']}")
        if r.get('copied'):
            print(f"    Copied to: {r['copied']}")
        if i != len(results):
            print("-" * 60)
    print("=" * 60)


def _json_config(config: Optional[dict]) -> dict:
    """A case's configuration as it appears in the JSON report."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in (config or {}).items()}


def _valid_duration(value) -> bool:
    """True for a finite, positive number (and not a bool)."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _comparable(value) -> str:
    """Normalise a config value so equal settings compare equal."""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value).strip().strip('()[]').lower()


def parse_compare_args(argv: List[str]) -> Tuple[Optional[str], Optional[float], List[str]]:
    """Pull ``--baseline`` / ``--max-regression`` out of argv.

    Returns ``(baseline_path, max_regression_pct, remaining_argv)``. Kept apart
    from parse_args so the options that describe *what to run* stay separate
    from the ones that describe *what to compare the result with*.
    """
    parser = argparse.ArgumentParser(prog='ttperf', add_help=False, allow_abbrev=False)
    parser.add_argument('--baseline', type=str, default=None)
    parser.add_argument('--max-regression', type=float, default=None)
    args, remaining = parser.parse_known_args(argv)

    if args.max_regression is not None:
        if not args.max_regression >= 0 or not math.isfinite(args.max_regression):
            print(f"❌ Invalid --max-regression: {args.max_regression}. Expected a percentage >= 0, e.g. 5")
            sys.exit(2)
        if not args.baseline:
            print("❌ --max-regression needs --baseline FILE to compare against.")
            sys.exit(2)

    baseline = os.path.expanduser(args.baseline) if args.baseline else None
    return baseline, args.max_regression, remaining


def load_baseline(path: str) -> Optional[Dict[str, dict]]:
    """Load a previous ``--json`` report as ``{test label: case}``.

    Returns None when the file does not exist (e.g. the very first run) and
    raises ValueError when it exists but is not a ttperf report.
    """
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r') as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read it ({e})")
    cases = data.get('cases') if isinstance(data, dict) else None
    if not isinstance(cases, list):
        raise ValueError("it is not a ttperf --json report (no 'cases' list)")
    baseline: Dict[str, dict] = {}
    for case in cases:
        if isinstance(case, dict) and isinstance(case.get('test'), str):
            baseline[case['test']] = case
    return baseline


def compare_with_baseline(results: List[dict], baseline: Dict[str, dict],
                          max_regression: Optional[float] = None) -> List[str]:
    """Annotate each result with its baseline duration and percentage change.

    Adds ``baseline_ns``, ``change_pct`` and ``baseline_note`` to every entry
    of ``results`` and returns the labels of the cases that got slower by more
    than ``max_regression`` percent. A case is only compared when both runs
    have a duration and were measured with the same configuration; otherwise
    the note says why not, and the case never counts as a regression.
    """
    regressions: List[str] = []
    for r in results:
        r['baseline_ns'] = None
        r['change_pct'] = None
        r['baseline_note'] = None
        base = baseline.get(r.get('label'))
        if base is None:
            r['baseline_note'] = 'not in baseline'
            continue
        base_ns = base.get('device_kernel_duration_ns')
        if not _valid_duration(base_ns):
            r['baseline_note'] = 'baseline has no duration'
            continue
        r['baseline_ns'] = float(base_ns)
        if not _valid_duration(r.get('duration')):
            r['baseline_note'] = 'no duration in this run'
            continue
        base_config = base.get('config') if isinstance(base.get('config'), dict) else {}
        config = r.get('config') or {}
        # Compare the settings both runs recorded. A run with explicit flags
        # stores the shape as a list and a plain run as "1, 1, 32, 32".
        if any(_comparable(base_config[k]) != _comparable(config[k])
               for k in base_config.keys() & config.keys()):
            r['baseline_note'] = 'configuration changed'
            continue
        r['change_pct'] = (r['duration'] - r['baseline_ns']) / r['baseline_ns'] * 100.0
        if max_regression is not None and r['change_pct'] > max_regression:
            regressions.append(r['label'])
    return regressions


def print_baseline_comparison(results: List[dict], baseline_path: str,
                              max_regression: Optional[float], regressions: List[str]) -> None:
    """Print how each case moved against the baseline report."""
    print("\n" + "=" * 60)
    print(f"BASELINE COMPARISON ({baseline_path})")
    print("=" * 60)
    for r in results:
        print(f"{r['label']}")
        if r.get('change_pct') is None:
            print(f"    Not compared: {r.get('baseline_note')}")
            continue
        flag = ""
        if r['label'] in regressions:
            flag = f"  REGRESSION (limit +{max_regression:g}%)"
        print(f"    Baseline: {r['baseline_ns']:.2f} ns")
        print(f"    Now:      {r['duration']:.2f} ns")
        print(f"    Change:   {r['change_pct']:+.2f}%{flag}")
    print("=" * 60)
    if max_regression is not None:
        if regressions:
            print(f"❌ {len(regressions)} case(s) slower than the baseline by more than {max_regression:g}%.")
        elif not any(r.get('change_pct') is not None for r in results):
            # Nothing was comparable (see the notes above): do not let that
            # read as "no regression".
            print(f"Warning: no case could be compared with the baseline, so the "
                  f"{max_regression:g}% limit was not checked.")
        else:
            print(f"No case is slower than the baseline by more than {max_regression:g}%.")


def write_json_report(path: str, name: str, results: List[dict],
                      comparison: Optional[dict] = None) -> None:
    """Write a machine-readable summary of a run (one entry per profiled case).

    ``comparison`` (set when ``--baseline`` was used) adds the baseline figures
    to each case and a top-level ``baseline`` block; a regression beyond the
    allowed limit makes ``ok`` false, matching the exit status.
    """
    regressions = (comparison or {}).get('regressions') or []
    cases = []
    for r in results:
        case = {
            'test': r.get('label'),
            'status': r.get('status', 'unknown'),
            'device_kernel_duration_ns': r.get('duration'),
            'csv_path': r.get('csv_path'),
            'copied_to': r.get('copied'),
            'config': _json_config(r.get('config')),
        }
        if case['status'] != 'PASSED':
            # Why it did not pass, as far as the test output says (may be
            # empty). Passing cases do not carry the key.
            case['failure'] = list(r.get('details') or [])
        if comparison is not None:
            case['baseline_duration_ns'] = r.get('baseline_ns')
            case['change_pct'] = r.get('change_pct')
            case['baseline_note'] = r.get('baseline_note')
        cases.append(case)
    report = {
        'ttperf_version': __version__,
        'profile': name,
        'ok': (bool(results) and all(r.get('status') == 'PASSED' for r in results)
               and not regressions),
        'cases': cases,
    }
    if comparison is not None:
        report['baseline'] = {
            'path': comparison.get('path'),
            'max_regression_pct': comparison.get('max_regression'),
            'regressions': list(regressions),
        }
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(report, f, indent=2)
        f.write("\n")


def run_single(name, test_cmd, debug, custom_config, quiet, output_dir,
               results: Optional[List[dict]] = None) -> bool:
    """Profile a single test target and print the standard summary.

    Returns True if the test passed, False otherwise. When ``results`` is
    given, the outcome is appended to it (even when the run fails early).
    """
    entry: dict = {
        'label': test_cmd.split('::', 1)[1] if '::' in test_cmd else os.path.basename(test_cmd),
        'status': 'unknown',
        'duration': None,
        'csv_path': None,
        'config': {},
    }
    if results is not None:
        results.append(entry)

    if not debug and not quiet:
        print("Running test...")

    full_output = profile_one(name, test_cmd, debug)

    csv_path = find_csv_path(full_output)
    if not csv_path:
        print("\n❌ CSV path not found in output (or file missing).")
        print("Raw output:")
        print(full_output)
        entry['status'] = 'ERROR (no CSV)'
        entry['details'] = failure_excerpt(full_output)
        sys.exit(1)

    entry['csv_path'] = csv_path
    duration, problem = read_device_kernel_duration(csv_path)
    if duration is None and problem != NO_DURATIONS:
        print(f"\n❌ Could not read DEVICE KERNEL DURATION from CSV: {problem}.")
        entry['status'] = 'ERROR (unreadable CSV)'
        entry['details'] = failure_excerpt(full_output)
        sys.exit(1)

    test_info = extract_test_config_and_status(full_output, csv_path, test_cmd)
    entry['duration'] = duration
    entry['status'] = test_info['status']
    entry['config'] = custom_config or test_info['config']
    print_test_summary(test_info, csv_path, duration, custom_config, quiet=quiet)
    if duration is None:
        print(f"Warning: {NO_DURATIONS_HINT}")
    if test_info['status'] != 'PASSED':
        entry['details'] = failure_excerpt(full_output)
        if not debug:
            # Without --debug the test output is not shown, so a bare "FAILED"
            # would leave no clue about what went wrong.
            print_failure_details(test_info['status'], entry['details'])
            print("Re-run with --debug to see the full test output.")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        dest = os.path.join(output_dir, os.path.basename(csv_path))
        shutil.copy2(csv_path, dest)
        entry['copied'] = dest
        print(f"CSV copied to: {dest}")

    return test_info['status'] == 'PASSED'


def case_profile_names(name: str, cases: List[Dict[str, str]]) -> List[str]:
    """Profile name for each case of a per-case run; every name is distinct.

    Normally just the parametrization part is appended, to avoid repeating the
    method name (already in the base name). When that is not unique — two
    tests sharing a parameter id, or the same test in two files of a directory
    — the whole label is used, so one case's profile never lands on another's.
    """
    def short(label: str) -> str:
        start, end = label.find('['), label.rfind(']')
        return sanitize_for_name(label[start + 1:end] if 0 <= start < end else label)

    suffixes = [short(case['label']) for case in cases]
    names: List[str] = []
    used = set()
    for index, (case, suffix) in enumerate(zip(cases, suffixes), 1):
        if suffixes.count(suffix) > 1:
            suffix = sanitize_for_name(case['label'])
        candidate = f"{name}_{suffix}"
        if candidate in used:
            candidate = f"{candidate}_{index}"
        used.add(candidate)
        names.append(candidate)
    return names


def run_per_case(name, cases, debug, quiet, output_dir,
                 results: Optional[List[dict]] = None) -> bool:
    """Profile each test case individually and print a per-case summary.

    Returns True only if every case passed. Outcomes are appended to
    ``results`` as each case finishes. A case may carry its own profile
    ``name`` and, for operation runs with config flags, the ``config`` to
    record (as a single-operation run does) instead of the one in the CSV.
    """
    if not quiet:
        print(f"Found {len(cases)} test cases — profiling each individually.\n")

    if results is None:
        results = []
    no_durations = False
    case_names = [case.get('name') or generated
                  for case, generated in zip(cases, case_profile_names(name, cases))]
    for i, case in enumerate(cases, 1):
        case_name = case_names[i - 1]
        if not quiet:
            print(f"[{i}/{len(cases)}] {case['label']}")

        # Recorded before the run, so a case that is interrupted (Ctrl-C,
        # SIGTERM) still appears in the JSON report, as 'unknown'.
        entry: dict = {
            'label': case['label'],
            'status': 'unknown',
            'duration': None,
            'csv_path': None,
            'config': {},
        }
        results.append(entry)

        full_output = profile_one(case_name, case['cmd'], debug)

        csv_path = find_csv_path(full_output)
        if csv_path:
            entry['csv_path'] = csv_path
            entry['duration'], problem = read_device_kernel_duration(csv_path)
            if problem == NO_DURATIONS:
                no_durations = True
            info = extract_test_config_and_status(full_output, csv_path, case['cmd'])
            entry['status'] = info['status']
            entry['config'] = case.get('config') or info['config']
            if entry['status'] != 'PASSED':
                entry['details'] = failure_excerpt(full_output)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                dest = os.path.join(output_dir, os.path.basename(csv_path))
                shutil.copy2(csv_path, dest)
                entry['copied'] = dest
        else:
            entry['status'] = 'ERROR (no CSV)'
            entry['details'] = failure_excerpt(full_output)
            logger.debug("No CSV produced for case %s", case['label'])

    print_per_case_summary(results, quiet=quiet)
    if no_durations:
        print(f"Warning: {NO_DURATIONS_HINT}")
    if not debug and any(r['status'] != 'PASSED' for r in results):
        print("Re-run with --debug to see the full test output.")

    return all(r['status'] == 'PASSED' for r in results)


def main() -> None:
    if len(sys.argv) < 2:
        print_help()
        sys.exit(0)

    baseline_path, max_regression, argv = parse_compare_args(sys.argv[1:])
    opts = parse_cli(argv)
    name, test_cmd, debug = opts['name'], opts['test_cmd'], opts['debug']
    custom_config, quiet, output_dir = opts['custom_config'], opts['quiet'], opts['output_dir']
    no_split, json_path = opts['no_split'], opts['json_path']
    operation_cases = opts['operation_cases']

    # Read the baseline before profiling: a bad file should fail in a second,
    # not after the run, and `--baseline X --json X` must see the old X.
    baseline = None
    if baseline_path:
        try:
            baseline = load_baseline(baseline_path)
        except ValueError as e:
            print(f"❌ Cannot use baseline {baseline_path}: {e}")
            sys.exit(1)
        if baseline is None:
            if max_regression is not None:
                print(f"❌ Baseline file not found: {baseline_path}")
                print("   --max-regression needs an existing report from an earlier 'ttperf --json' run.")
                sys.exit(1)
            print(f"Note: baseline file not found: {baseline_path} (nothing to compare against yet)")

    # Operation-name runs map to a single (non-parametrized) test method, so
    # there's nothing to split — profile them directly.
    is_operation = "test_eltwise_operations.py" in test_cmd

    # A plain SIGTERM (CI timeout, `kill`) would end ttperf on the spot and
    # leave the profiler running. Turn it into a normal exit instead, so the
    # profiler is stopped and the JSON report is still written.
    previous_sigterm = None
    try:
        previous_sigterm = signal.signal(signal.SIGTERM, _exit_on_sigterm)
    except (ValueError, OSError, AttributeError):
        pass  # not the main thread, or no SIGTERM on this platform

    results: List[dict] = []
    comparison: Optional[dict] = None
    cases = [{'cmd': test_cmd, 'label': test_cmd}]
    try:
        # A mistyped path is reported now, before the profiler is started
        # (inside the try, so --json still gets a report saying ok: false).
        missing = None
        if not is_operation:
            # Also turns a path given relative to the tt-metal root into one
            # that pytest can find from the current directory.
            test_cmd, missing = resolve_test_path(test_cmd)
            cases = [{'cmd': test_cmd, 'label': test_cmd}]
        if missing:
            print(f"❌ Test path not found: {missing}")
            print("   Check the spelling, or run 'ttperf --list-ops' if you meant an operation name.")
            sys.exit(1)

        if operation_cases:
            cases = operation_cases
        elif not no_split and not is_operation:
            if not quiet:
                print("Collecting test cases...")
            cases = enumerate_test_cases(test_cmd, quiet=quiet)

        if len(cases) <= 1:
            ok = run_single(name, cases[0]['cmd'], debug, custom_config, quiet, output_dir, results)
        else:
            ok = run_per_case(name, cases, debug, quiet, output_dir, results)
        if baseline is not None:
            regressions = compare_with_baseline(results, baseline, max_regression)
            comparison = {
                'path': baseline_path,
                'max_regression': max_regression,
                'regressions': regressions,
            }
            print_baseline_comparison(results, baseline_path, max_regression, regressions)
            if regressions:
                ok = False
    except SystemExit:
        raise
    except KeyboardInterrupt:
        # Ctrl-C outside a profiler run: while collecting test cases (the
        # collection process is stopped by subprocess.run) or reading a CSV.
        print("\n❌ Aborted.")
        sys.exit(130)
    except Exception as e:
        logger.debug("Exception during result processing", exc_info=True)
        print(f"\n❌ Error processing results: {e}")
        sys.exit(1)
    finally:
        # Written on failures too, so CI always gets a report to inspect.
        if json_path:
            try:
                write_json_report(json_path, name, results, comparison)
                if not quiet:
                    print(f"JSON report written to: {json_path}")
            except OSError as e:
                print(f"❌ Could not write JSON report to {json_path}: {e}")
        if previous_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, previous_sigterm)
            except (ValueError, OSError):
                pass

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
