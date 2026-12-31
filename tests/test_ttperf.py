"""
Unit tests for ttperf core functions.

Run with:
    pytest tests/test_ttperf.py -v --cov=ttperf
"""

import ast
import io
import os
import sys
import csv
import tempfile
import unittest
from unittest.mock import patch, MagicMock

# ---------------------------------------------------------------------------
# Helpers — make ttperf importable without a full TT-Metal environment
# ---------------------------------------------------------------------------

# Ensure the package root is on the path when running from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import ttperf.ttperf as t


# ---------------------------------------------------------------------------
# extract_csv_path
# ---------------------------------------------------------------------------

class TestExtractCsvPath(unittest.TestCase):

    def _make_csv(self):
        """Create a real temporary CSV file and return its path."""
        f = tempfile.NamedTemporaryFile(suffix='.csv', delete=False,
                                       mode='w', newline='')
        writer = csv.writer(f)
        writer.writerow(["DEVICE KERNEL DURATION [ns]"])
        writer.writerow([100.0])
        f.close()
        return f.name

    def test_extracts_valid_path(self):
        csv_path = self._make_csv()
        try:
            output = f"OPs csv generated at: {csv_path}\nsome other line\n"
            result = t.extract_csv_path(output)
            self.assertEqual(result, csv_path)
        finally:
            os.unlink(csv_path)

    def test_exits_when_not_found(self):
        with self.assertRaises(SystemExit):
            t.extract_csv_path("no csv here")

    def test_exits_when_file_missing(self):
        output = "OPs csv generated at: /nonexistent/path/result.csv\n"
        with self.assertRaises(SystemExit):
            t.extract_csv_path(output)


# ---------------------------------------------------------------------------
# get_device_kernel_duration
# ---------------------------------------------------------------------------

class TestGetDeviceKernelDuration(unittest.TestCase):

    def _make_csv(self, rows):
        f = tempfile.NamedTemporaryFile(suffix='.csv', delete=False,
                                       mode='w', newline='')
        writer = csv.writer(f)
        writer.writerow(["DEVICE KERNEL DURATION [ns]"])
        for val in rows:
            writer.writerow([val])
        f.close()
        return f.name

    def test_sums_durations(self):
        path = self._make_csv([100.0, 200.5, 300.0])
        try:
            result = t.get_device_kernel_duration(path)
            self.assertAlmostEqual(result, 600.5)
        finally:
            os.unlink(path)

    def test_exits_on_missing_column(self):
        f = tempfile.NamedTemporaryFile(suffix='.csv', delete=False,
                                       mode='w', newline='')
        writer = csv.writer(f)
        writer.writerow(["SOME_OTHER_COL"])
        writer.writerow([42])
        f.close()
        try:
            with self.assertRaises(SystemExit):
                t.get_device_kernel_duration(f.name)
        finally:
            os.unlink(f.name)


# ---------------------------------------------------------------------------
# parse_shape
# ---------------------------------------------------------------------------

class TestParseShape(unittest.TestCase):

    def test_valid_4d(self):
        self.assertEqual(t.parse_shape("1,1,32,32"), (1, 1, 32, 32))

    def test_valid_with_spaces(self):
        self.assertEqual(t.parse_shape("2, 3, 64, 128"), (2, 3, 64, 128))

    def test_invalid_exits(self):
        with self.assertRaises(SystemExit):
            t.parse_shape("a,b,c")


# ---------------------------------------------------------------------------
# validate_dtype
# ---------------------------------------------------------------------------

class TestValidateDtype(unittest.TestCase):

    def test_canonical(self):
        self.assertEqual(t.validate_dtype("bfloat16"), "bfloat16")
        self.assertEqual(t.validate_dtype("float32"), "float32")
        self.assertEqual(t.validate_dtype("int32"), "int32")

    def test_aliases(self):
        self.assertEqual(t.validate_dtype("bf16"), "bfloat16")
        self.assertEqual(t.validate_dtype("fp32"), "float32")
        self.assertEqual(t.validate_dtype("f32"), "float32")
        self.assertEqual(t.validate_dtype("i32"), "int32")

    def test_invalid_exits(self):
        with self.assertRaises(SystemExit):
            t.validate_dtype("float16")


# ---------------------------------------------------------------------------
# validate_layout
# ---------------------------------------------------------------------------

class TestValidateLayout(unittest.TestCase):

    def test_canonical(self):
        self.assertEqual(t.validate_layout("tile"), "tile")
        self.assertEqual(t.validate_layout("row_major"), "row_major")

    def test_aliases(self):
        self.assertEqual(t.validate_layout("rm"), "row_major")
        self.assertEqual(t.validate_layout("rowmajor"), "row_major")

    def test_invalid_exits(self):
        with self.assertRaises(SystemExit):
            t.validate_layout("strided")


# ---------------------------------------------------------------------------
# generate_profile_name
# ---------------------------------------------------------------------------

class TestGenerateProfileName(unittest.TestCase):

    def test_from_double_colon(self):
        self.assertEqual(t.generate_profile_name("file.py::test_foo"), "test_foo")

    def test_from_py_file(self):
        self.assertEqual(t.generate_profile_name("tests/test_conv.py"), "test_conv")

    def test_fallback(self):
        result = t.generate_profile_name("some_dir")
        self.assertEqual(result, "some_dir")

    def test_explicit_parametrized_case_gets_a_directory_safe_name(self):
        # the profiler uses the name as a directory: no slashes or brackets
        self.assertEqual(t.generate_profile_name("f.py::test_foo[1/2 x]"), "test_foo_1_2_x")
        self.assertEqual(t.generate_profile_name("f.py::TestA::test_foo[a::b]"), "test_foo_a_b")
        self.assertEqual(t.generate_profile_name("f.py::test_foo[]"), "test_foo_case")

    def test_matches_the_per_case_naming(self):
        # `ttperf f.py::test_foo[x-1]` and the split run of f.py::test_foo agree
        explicit = t.generate_profile_name("f.py::test_foo[x-1]")
        per_case = f"{t.generate_profile_name('f.py::test_foo')}_{t.sanitize_for_name('x-1')}"
        self.assertEqual(explicit, per_case)


# ---------------------------------------------------------------------------
# load_config_file
# ---------------------------------------------------------------------------

class TestLoadConfigFile(unittest.TestCase):

    def test_returns_empty_dict_when_no_file(self):
        with patch('os.path.exists', return_value=False):
            result = t.load_config_file()
        self.assertEqual(result, {})

    def _load_from(self, content, without_yaml=False):
        """Run load_config_file() in a temp cwd holding a .ttperf.yaml."""
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, '.ttperf.yaml'), 'w') as f:
                f.write(content)
            os.chdir(tmp)
            try:
                if without_yaml:
                    # None in sys.modules makes `import yaml` raise ImportError
                    with patch.dict(sys.modules, {'yaml': None}):
                        return t.load_config_file()
                return t.load_config_file()
            finally:
                os.chdir(old_cwd)

    DOCUMENTED = ("# ~/.ttperf.yaml\n"
                  "shape: 1,1,64,64\n"
                  "dtype: float32   # trailing comment\n"
                  "layout: 'tile'\n"
                  "memory_config: l1\n"
                  "output_dir: ./results\n")

    def test_loads_yaml_when_present(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML not installed")
        result = self._load_from(self.DOCUMENTED)
        self.assertEqual(result['shape'], '1,1,64,64')
        self.assertEqual(result['dtype'], 'float32')
        self.assertEqual(result['output_dir'], './results')

    def test_documented_config_loads_without_pyyaml(self):
        # A plain `pip install ttperf` has no PyYAML; this used to crash.
        result = self._load_from(self.DOCUMENTED, without_yaml=True)
        self.assertEqual(result, {
            'shape': '1,1,64,64', 'dtype': 'float32', 'layout': 'tile',
            'memory_config': 'l1', 'output_dir': './results',
        })

    def test_list_shape_without_pyyaml_is_usable(self):
        result = self._load_from("shape: [1, 1, 8, 8]\n", without_yaml=True)
        self.assertEqual(t.parse_shape(result['shape']), (1, 1, 8, 8))

    def test_ini_defaults_section_still_supported_without_pyyaml(self):
        result = self._load_from("[defaults]\ndtype = int32\n", without_yaml=True)
        self.assertEqual(result, {'dtype': 'int32'})

    def test_broken_config_warns_instead_of_crashing(self):
        for without_yaml in (True, False):
            with self.assertLogs(t.logger, level='WARNING'):
                result = self._load_from("shape: [1, 1\n  nested:\n- what\n", without_yaml=without_yaml)
            self.assertEqual(result, {})

    def test_non_mapping_config_is_ignored(self):
        with self.assertLogs(t.logger, level='WARNING'):
            self.assertEqual(self._load_from("- just\n- a list\n"), {})


# ---------------------------------------------------------------------------
# extract_test_config_and_status
# ---------------------------------------------------------------------------

class TestExtractTestConfigAndStatus(unittest.TestCase):

    def test_passed_status(self):
        output = "tests/test_eltwise_operations.py::TestEltwiseOperations::test_add PASSED\n1 passed in 1.23s"
        result = t.extract_test_config_and_status(output)
        self.assertEqual(result['status'], 'PASSED')
        self.assertEqual(result['test_name'], 'add')

    def test_failed_status(self):
        output = "FAILED test_something.py - AssertionError\n1 failed"
        result = t.extract_test_config_and_status(output)
        self.assertEqual(result['status'], 'FAILED')

    def test_unknown_status(self):
        result = t.extract_test_config_and_status("no status here")
        self.assertEqual(result['status'], 'unknown')

    def test_name_not_truncated_at_digits(self):
        output = ("tests/.../test_expm1.py::test_expm1_allclose[low=0.5] PASSED\n"
                  "1 passed in 1.0s")
        result = t.extract_test_config_and_status(output)
        self.assertEqual(result['test_name'], 'expm1_allclose')

    def test_status_ignores_stray_error_word(self):
        # "0 errors" style text must not be classified as ERROR
        output = "collected with 0 errors\n3 passed in 2.0s"
        result = t.extract_test_config_and_status(output)
        self.assertEqual(result['status'], 'PASSED')

    def test_name_comes_from_the_target_when_it_names_a_test(self):
        # Non-verbose pytest output has no node id, only the file name.
        output = "tests/test_demo.py .   [100%]\n1 passed in 0.01s\n"
        name = lambda cmd: t.extract_test_config_and_status(output, None, cmd)['test_name']
        self.assertEqual(name('tests/test_demo.py::test_matmul'), 'matmul')
        self.assertEqual(name('tests/test_demo.py::TestOps::test_add[1-bf16]'), 'add')
        self.assertEqual(name('tests/test_demo.py::test_x[a::b]'), 'x')
        # A file or class target still falls back to what the output shows.
        self.assertEqual(name('tests/test_demo.py'), 'demo')
        verbose = "tests/test_demo.py::TestOps::test_relu PASSED\n1 passed in 0.01s\n"
        self.assertEqual(
            t.extract_test_config_and_status(verbose, None, 'tests/test_demo.py::TestOps')['test_name'],
            'relu')

    def test_failed_count_beats_passed(self):
        output = "1 failed, 2 passed in 3.0s"
        result = t.extract_test_config_and_status(output)
        self.assertEqual(result['status'], 'FAILED')

    def test_summary_line_beats_numbers_in_logs(self):
        # Counts that appear in device/test logs must not decide the result.
        output = ("INFO retried 2 failed sends\n"
                  "WARN 3 errors corrected by ECC\n"
                  "======== 1 passed, 2 warnings in 4.51s ========\n"
                  "OPs csv generated at: /tmp/x.csv\n")
        self.assertEqual(t.extract_test_config_and_status(output)['status'], 'PASSED')

    def test_summary_error_after_zero_errors_log(self):
        output = "link check: 0 errors\n=========== 1 error in 0.12s ===========\n"
        self.assertEqual(t.extract_test_config_and_status(output)['status'], 'ERROR')

    def test_summary_with_ansi_colours_and_multiple_outcomes(self):
        output = "\x1b[31m==== \x1b[1m1 failed\x1b[0m, 3 passed, 1 skipped in 12.30s (0:00:12) ====\x1b[0m\n"
        self.assertEqual(t.parse_pytest_summary(output), {'failed': 1, 'passed': 3, 'skipped': 1})
        self.assertEqual(t.detect_test_status(output), 'FAILED')

    def test_last_summary_line_wins(self):
        output = "1 passed in 0.01s\nsome log\n=== 1 failed in 2.00s ===\n"
        self.assertEqual(t.detect_test_status(output), 'FAILED')

    def test_skipped_only_is_not_passed(self):
        self.assertEqual(t.detect_test_status("==== 1 skipped in 0.02s ===="), 'SKIPPED')
        self.assertEqual(t.detect_test_status("==== no tests ran in 0.02s ===="), 'unknown')

    def test_non_summary_lines_are_ignored(self):
        self.assertIsNone(t.parse_pytest_summary("loaded 4 kernels in 2 ms\nnothing else"))
        self.assertIsNone(t.parse_pytest_summary(""))


# ---------------------------------------------------------------------------
# find_csv_path / safe_device_kernel_duration
# ---------------------------------------------------------------------------

class TestFindCsvPath(unittest.TestCase):

    def _make_csv(self, rows=(100.0,)):
        f = tempfile.NamedTemporaryFile(suffix='.csv', delete=False, mode='w', newline='')
        writer = csv.writer(f)
        writer.writerow(["DEVICE KERNEL DURATION [ns]"])
        for val in rows:
            writer.writerow([val])
        f.close()
        return f.name

    def test_returns_path_when_present(self):
        path = self._make_csv()
        try:
            output = f"OPs csv generated at: {path}\n"
            self.assertEqual(t.find_csv_path(output), path)
        finally:
            os.unlink(path)

    def test_returns_none_when_not_found(self):
        self.assertIsNone(t.find_csv_path("nothing here"))

    def test_returns_none_when_file_missing(self):
        output = "OPs csv generated at: /nonexistent/x.csv\n"
        self.assertIsNone(t.find_csv_path(output))

    def test_safe_duration_sums_rows(self):
        path = self._make_csv([100.0, 200.0, 50.5])
        try:
            self.assertAlmostEqual(t.safe_device_kernel_duration(path), 350.5)
        finally:
            os.unlink(path)

    def test_safe_duration_none_on_missing_column(self):
        f = tempfile.NamedTemporaryFile(suffix='.csv', delete=False, mode='w', newline='')
        writer = csv.writer(f)
        writer.writerow(["OTHER"])
        writer.writerow([1])
        f.close()
        try:
            self.assertIsNone(t.safe_device_kernel_duration(f.name))
        finally:
            os.unlink(f.name)

    def test_safe_duration_none_on_missing_file(self):
        self.assertIsNone(t.safe_device_kernel_duration("/nonexistent/x.csv"))


# ---------------------------------------------------------------------------
# sanitize_for_name
# ---------------------------------------------------------------------------

class TestSanitizeForName(unittest.TestCase):

    def test_replaces_non_alnum(self):
        self.assertEqual(t.sanitize_for_name("low=-1.6e+38"), "low_1_6e_38")

    def test_strips_edges(self):
        self.assertEqual(t.sanitize_for_name("[abc]"), "abc")

    def test_empty_falls_back(self):
        self.assertEqual(t.sanitize_for_name("!!!"), "case")

    def test_length_capped(self):
        self.assertLessEqual(len(t.sanitize_for_name("a" * 200)), 80)


# ---------------------------------------------------------------------------
# enumerate_test_cases
# ---------------------------------------------------------------------------

class TestEnumerateTestCases(unittest.TestCase):

    def test_explicit_parametrized_case_not_split(self):
        cmd = "tests/foo.py::test_bar[x=1]"
        cases = t.enumerate_test_cases(cmd)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]['cmd'], cmd)

    def test_parses_flat_node_ids(self):
        stdout = (
            "tests/foo.py::test_bar[x=1]\n"
            "tests/foo.py::test_bar[x=2]\n"
            "\n2 tests collected in 0.05s\n"
        )
        fake = MagicMock(stdout=stdout)
        with patch('subprocess.run', return_value=fake):
            cases = t.enumerate_test_cases("/abs/tests/foo.py")
        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0]['cmd'], "/abs/tests/foo.py::test_bar[x=1]")
        self.assertEqual(cases[0]['label'], "test_bar[x=1]")
        self.assertEqual(cases[1]['label'], "test_bar[x=2]")

    def test_falls_back_when_no_node_ids(self):
        fake = MagicMock(stdout="no tests ran\n")
        with patch('subprocess.run', return_value=fake):
            cases = t.enumerate_test_cases("/abs/tests/foo.py")
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]['cmd'], "/abs/tests/foo.py")

    def test_falls_back_on_exception(self):
        with patch('subprocess.run', side_effect=RuntimeError("boom")):
            cases = t.enumerate_test_cases("/abs/tests/foo.py")
        self.assertEqual(len(cases), 1)

    def _project(self, tmp):
        """<tmp>/proj is the pytest rootdir; tests live in proj/sub/tests."""
        tests_dir = os.path.join(tmp, 'proj', 'sub', 'tests')
        os.makedirs(os.path.join(tests_dir, 'nested'))
        for rel in ('test_a.py', 'test_b.py', os.path.join('nested', 'test_c.py')):
            with open(os.path.join(tests_dir, rel), 'w') as f:
                f.write("def test_x(): pass\n")
        # what `pytest --collect-only -q` prints: ids relative to the rootdir
        stdout = (
            "sub/tests/nested/test_c.py::test_x\n"
            "sub/tests/test_a.py::test_x[1]\n"
            "sub/tests/test_a.py::test_x[2]\n"
            "sub/tests/test_b.py::test_x[1]\n"
            "\n4 tests collected in 0.05s\n"
        )
        return tests_dir, MagicMock(stdout=stdout)

    def test_directory_target_addresses_each_case_by_its_file(self):
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            tests_dir, fake = self._project(tmp)
            try:
                # run from a subdirectory of the rootdir, as in a tt-metal checkout
                os.chdir(os.path.join(tmp, 'proj', 'sub'))
                with patch('subprocess.run', return_value=fake):
                    cases = t.enumerate_test_cases("tests")
                self.assertEqual([c['cmd'] for c in cases], [
                    os.path.join("tests", "nested", "test_c.py") + "::test_x",
                    os.path.join("tests", "test_a.py") + "::test_x[1]",
                    os.path.join("tests", "test_a.py") + "::test_x[2]",
                    os.path.join("tests", "test_b.py") + "::test_x[1]",
                ])
                for case in cases:
                    self.assertTrue(os.path.isfile(case['cmd'].split('::')[0]), case)
                # same-named tests in different files stay distinguishable
                self.assertEqual([c['label'] for c in cases], [
                    os.path.join("nested", "test_c.py") + "::test_x",
                    "test_a.py::test_x[1]", "test_a.py::test_x[2]", "test_b.py::test_x[1]",
                ])
            finally:
                os.chdir(old_cwd)

    def test_absolute_directory_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            tests_dir, fake = self._project(tmp)
            with patch('subprocess.run', return_value=fake):
                cases = t.enumerate_test_cases(tests_dir)
            self.assertEqual(len(cases), 4)
            self.assertEqual(cases[1]['cmd'], os.path.join(tests_dir, "test_a.py") + "::test_x[1]")

    def test_directory_target_is_not_split_when_files_cannot_be_located(self):
        with tempfile.TemporaryDirectory() as tmp:
            tests_dir, _ = self._project(tmp)
            fake = MagicMock(stdout="somewhere/else/test_z.py::test_x\n")
            with patch('subprocess.run', return_value=fake):
                cases = t.enumerate_test_cases(tests_dir)
            self.assertEqual(cases, [{'cmd': tests_dir, 'label': os.path.basename(tests_dir)}])


class TestCaseProfileNames(unittest.TestCase):

    def _names(self, labels):
        return t.case_profile_names("p", [{'cmd': l, 'label': l} for l in labels])

    def test_parametrization_is_the_suffix(self):
        self.assertEqual(self._names(["test_x[a-1]", "test_x[b 2]"]), ["p_a_1", "p_b_2"])

    def test_unparametrized_cases_use_the_label(self):
        self.assertEqual(self._names(["test_x", "test_y"]), ["p_test_x", "p_test_y"])

    def test_shared_parameter_ids_do_not_collide(self):
        names = self._names(["test_a.py::test_x[1]", "test_b.py::test_x[1]", "test_a.py::test_x[2]"])
        self.assertEqual(names, ["p_test_a_py_test_x_1", "p_test_b_py_test_x_1", "p_2"])

    def test_names_are_always_distinct(self):
        names = self._names(["test_x[a b]", "test_x[a-b]", "test_x[a_b]"])
        self.assertEqual(len(set(names)), 3)


# ---------------------------------------------------------------------------
# print_per_case_summary
# ---------------------------------------------------------------------------

class TestPrintPerCaseSummary(unittest.TestCase):

    def _capture(self, results):
        buf = io.StringIO()
        with patch('sys.stdout', buf):
            t.print_per_case_summary(results)
        return buf.getvalue()

    def test_renders_cases_without_total(self):
        results = [
            {'label': 'test_x[a]', 'status': 'PASSED', 'duration': 100.0,
             'csv_path': '/x/a.csv', 'config': {'dtype': 'bfloat16'}},
            {'label': 'test_x[b]', 'status': 'PASSED', 'duration': 200.0,
             'csv_path': '/x/b.csv', 'config': {}},
        ]
        out = self._capture(results)
        self.assertIn("PER-CASE PERFORMANCE SUMMARY (2 cases)", out)
        self.assertIn("test_x[a]", out)
        self.assertIn("100.00 ns", out)
        self.assertIn("200.00 ns", out)
        # durations must not be summed
        self.assertNotIn("300.00", out)
        self.assertNotIn("total", out.lower())

    def test_handles_missing_duration(self):
        results = [
            {'label': 'test_x[a]', 'status': 'ERROR (no CSV)', 'duration': None,
             'csv_path': None, 'config': {}},
        ]
        out = self._capture(results)
        self.assertIn("n/a", out)
        self.assertIn("ERROR (no CSV)", out)


# ---------------------------------------------------------------------------
# __version__
# ---------------------------------------------------------------------------

class TestVersion(unittest.TestCase):

    def test_version_is_string(self):
        self.assertIsInstance(t.__version__, str)
        self.assertTrue(len(t.__version__) > 0)


if __name__ == '__main__':
    unittest.main()


# ---------------------------------------------------------------------------
# Command construction — everything user-controlled must be shell-quoted
# ---------------------------------------------------------------------------

class TestBuildProfileCommand(unittest.TestCase):

    def _build(self, name, test_cmd):
        import shlex
        with patch.object(t, 'find_tt_metal_path', return_value='/opt/tt-metal'), \
             patch('os.path.exists', return_value=True):
            cmd = t.build_profile_command(name, test_cmd)
        return cmd, shlex.split(cmd)

    def test_plain_command_is_unchanged(self):
        cmd, _ = self._build("my_profile", "tests/foo.py::test_bar")
        self.assertEqual(
            cmd,
            "/opt/tt-metal/tools/tracy/profile_this.py -n my_profile "
            "-c 'pytest tests/foo.py::test_bar'",
        )

    def test_spaces_and_brackets_survive_as_single_arguments(self):
        import shlex
        target = "my tests/foo.py::test_bar[a b-1]"
        _, argv = self._build("my profile", target)
        self.assertEqual(argv[:3], ["/opt/tt-metal/tools/tracy/profile_this.py", "-n", "my profile"])
        self.assertEqual(argv[3], "-c")
        self.assertEqual(len(argv), 5)
        # The inner command is itself parsed by a shell inside the profiler.
        self.assertEqual(shlex.split(argv[4]), ["pytest", target])

    def test_shell_metacharacters_are_not_interpreted(self):
        import shlex
        target = 'tests/foo.py::test_bar["x"; $(touch nope) `id`]'
        _, argv = self._build("n; echo hi", target)
        self.assertEqual(argv[2], "n; echo hi")
        self.assertEqual(len(argv), 5)
        self.assertEqual(shlex.split(argv[4]), ["pytest", target])

    def test_tool_path_with_spaces_is_quoted(self):
        import shlex
        with patch.object(t, 'find_tt_metal_path', return_value='/opt/my dir/tt-metal'), \
             patch('os.path.exists', return_value=True):
            cmd = t.build_profile_command("p", "tests/foo.py")
        self.assertEqual(shlex.split(cmd)[0], "/opt/my dir/tt-metal/tools/tracy/profile_this.py")


class TestEnumerateDoesNotUseShell(unittest.TestCase):

    def test_collection_passes_an_argument_list(self):
        fake = MagicMock(stdout="")
        target = 'tests/foo.py::TestX::test_bar"; touch nope; "'
        with patch('subprocess.run', return_value=fake) as run:
            t.enumerate_test_cases(target)
        args, kwargs = run.call_args
        self.assertIsInstance(args[0], list)
        self.assertIn(target, args[0])
        self.assertFalse(kwargs.get('shell', False))


# ---------------------------------------------------------------------------
# Bundled test file lookup
# ---------------------------------------------------------------------------

class TestGetTestFilePath(unittest.TestCase):

    def test_packaged_file_wins_over_current_directory(self):
        packaged = os.path.join(os.path.dirname(os.path.abspath(t.__file__)),
                                'data', 'test_eltwise_operations.py')
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, 'test_eltwise_operations.py'), 'w') as f:
                f.write("class TestEltwiseOperations:\n    def test_bogus(self): pass\n")
            os.chdir(tmp)
            try:
                self.assertEqual(t.get_test_file_path(), packaged)
                self.assertFalse(t.is_operation_name('bogus'))
                self.assertTrue(t.is_operation_name('add'))
            finally:
                os.chdir(old_cwd)


# ---------------------------------------------------------------------------
# parse_shape
# ---------------------------------------------------------------------------

class TestParseShapeEdgeCases(unittest.TestCase):

    def test_accepts_yaml_list(self):
        self.assertEqual(t.parse_shape([1, 1, 64, 64]), (1, 1, 64, 64))

    def test_accepts_parenthesised_string(self):
        self.assertEqual(t.parse_shape("(1, 1, 8, 8)"), (1, 1, 8, 8))

    def test_rejects_non_positive_dimensions(self):
        for bad in ("1,1,0,32", "1,1,-4,32", ""):
            with self.assertRaises(SystemExit), patch('builtins.print'):
                t.parse_shape(bad)


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------

class TestParseArgs(unittest.TestCase):

    def _parse(self, argv, file_config=None):
        with patch.object(t, 'load_config_file', return_value=file_config or {}), \
             patch.dict(os.environ, {}, clear=False), \
             patch('builtins.print') as mock_print:
            for key in list(os.environ):
                if key.startswith('TTPERF_CUSTOM_'):
                    del os.environ[key]
            result = t.parse_args(argv)
            env = {k: v for k, v in os.environ.items() if k.startswith('TTPERF_CUSTOM_')}
        printed = "\n".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
        return result, env, printed

    def test_help_exits_zero(self):
        for flag in ("--help", "-h"):
            with self.assertRaises(SystemExit) as cm, patch('builtins.print'), \
                 patch.object(t, 'load_config_file', return_value={}):
                t.parse_args([flag])
            self.assertEqual(cm.exception.code, 0)

    def test_unknown_option_is_rejected(self):
        with self.assertRaises(SystemExit) as cm, patch('builtins.print'), \
             patch.object(t, 'load_config_file', return_value={}):
            t.parse_args(["add", "--bogus"])
        self.assertEqual(cm.exception.code, 2)

    def test_abbreviated_config_flag_still_counts_as_custom(self):
        (_, _, _, custom, _, _, _, _), _, _ = self._parse(["add", "--shap", "1,1,8,8"])
        self.assertEqual(custom['shape'], (1, 1, 8, 8))

    def test_operation_without_config_is_not_custom(self):
        (name, test_cmd, _, custom, _, output_dir, _, _), env, _ = self._parse(["add"])
        self.assertEqual(name, "test_add")
        self.assertTrue(test_cmd.endswith("test_eltwise_operations.py::TestEltwiseOperations::test_add"))
        self.assertIsNone(custom)
        self.assertIsNone(output_dir)
        self.assertEqual(env, {})

    def test_cli_flags_set_custom_config(self):
        (_, _, _, custom, _, _, _, _), env, _ = self._parse(
            ["add", "--shape", "1,1,64,64", "--dtype", "fp32", "--layout", "rm", "--l1"])
        self.assertEqual(custom, {'shape': (1, 1, 64, 64), 'dtype': 'float32',
                                  'layout': 'row_major', 'memory_config': 'l1'})
        self.assertEqual(env['TTPERF_CUSTOM_SHAPE'], "(1, 1, 64, 64)")
        self.assertEqual(env['TTPERF_CUSTOM_MEMORY_CONFIG'], "l1")

    def test_config_file_defaults_apply_without_cli_flags(self):
        (_, _, _, custom, _, output_dir, _, _), env, _ = self._parse(
            ["relu"],
            file_config={'shape': [1, 1, 64, 64], 'dtype': 'float32', 'output_dir': '~/results'})
        self.assertEqual(custom['shape'], (1, 1, 64, 64))
        self.assertEqual(custom['dtype'], 'float32')
        self.assertEqual(custom['layout'], 'tile')
        self.assertEqual(env['TTPERF_CUSTOM_DTYPE'], 'float32')
        self.assertEqual(output_dir, os.path.expanduser('~/results'))

    def test_cli_flags_override_config_file(self):
        (_, _, _, custom, _, _, _, _), _, _ = self._parse(
            ["relu", "--dtype", "bf16"], file_config={'dtype': 'float32', 'layout': 'rm'})
        self.assertEqual(custom['dtype'], 'bfloat16')
        self.assertEqual(custom['layout'], 'row_major')

    def test_config_file_does_not_warn_for_test_files(self):
        (_, test_cmd, _, custom, _, _, _, _), env, printed = self._parse(
            ["tests/foo.py"], file_config={'dtype': 'float32'})
        self.assertEqual(test_cmd, "tests/foo.py")
        self.assertIsNone(custom)
        self.assertEqual(env, {})
        self.assertNotIn("Warning", printed)


# ---------------------------------------------------------------------------
# find_tt_metal_path
# ---------------------------------------------------------------------------

class TestFindTtMetalPath(unittest.TestCase):

    def test_uses_pythonpath_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, 'tt-metal')
            os.makedirs(root)
            with patch.dict(os.environ, {'PYTHONPATH': os.pathsep.join(['/somewhere/else', root])}):
                self.assertEqual(t.find_tt_metal_path(), root)

    def test_walks_up_from_cwd_and_terminates(self):
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, 'tt-metal', 'a', 'b')
            os.makedirs(nested)
            try:
                with patch.dict(os.environ, {'PYTHONPATH': ''}):
                    os.chdir(nested)
                    self.assertEqual(os.path.realpath(t.find_tt_metal_path()),
                                     os.path.realpath(os.path.join(tmp, 'tt-metal')))
                    os.chdir(tmp)
                    self.assertEqual(os.path.realpath(t.find_tt_metal_path()),
                                     os.path.realpath(tmp))
            finally:
                os.chdir(old_cwd)


    def _checkout(self, parent, name):
        """Create a directory that contains the tracy profiler script."""
        root = os.path.join(parent, name)
        os.makedirs(os.path.join(root, 'tools', 'tracy'))
        with open(os.path.join(root, 'tools', 'tracy', 'profile_this.py'), 'w') as f:
            f.write("#!/usr/bin/env python3\n")
        return root

    def _find(self, env, cwd):
        old_cwd = os.getcwd()
        clean = {'PYTHONPATH': '', 'TT_METAL_HOME': ''}
        clean.update(env)
        try:
            os.chdir(cwd)
            with patch.dict(os.environ, clean):
                return os.path.realpath(t.find_tt_metal_path())
        finally:
            os.chdir(old_cwd)

    def test_checkout_with_another_name_is_found_from_a_subdirectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkout(tmp, 'metal-fork')
            nested = os.path.join(root, 'tests', 'ttnn')
            os.makedirs(nested)
            self.assertEqual(self._find({}, nested), os.path.realpath(root))

    def test_tt_metal_home_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkout(tmp, 'checkout')
            self.assertEqual(self._find({'TT_METAL_HOME': root + os.sep}, tmp),
                             os.path.realpath(root))

    def test_pythonpath_entry_with_another_name_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkout(tmp, 'checkout')
            env = {'PYTHONPATH': os.pathsep.join(['/somewhere/else', root])}
            self.assertEqual(self._find(env, tmp), os.path.realpath(root))

    def test_pythonpath_wins_over_tt_metal_home_and_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self._checkout(tmp, 'first')
            second = self._checkout(tmp, 'second')
            third = self._checkout(tmp, 'third')
            env = {'PYTHONPATH': first, 'TT_METAL_HOME': second}
            self.assertEqual(self._find(env, third), os.path.realpath(first))
            self.assertEqual(self._find({'TT_METAL_HOME': second}, third),
                             os.path.realpath(second))

    def test_tt_metal_home_without_profiler_does_not_hide_the_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._checkout(tmp, 'tt-metal')
            self.assertEqual(self._find({'TT_METAL_HOME': tmp}, root), os.path.realpath(root))


class TestMissingTracyTool(unittest.TestCase):

    def test_exits_with_guidance_instead_of_running_a_missing_tool(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(t, 'find_tt_metal_path', return_value=tmp), \
             patch('builtins.print') as mock_print:
            with self.assertRaises(SystemExit) as ctx:
                t.build_profile_command("p", "tests/foo.py")
        self.assertEqual(ctx.exception.code, 1)
        printed = "\n".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
        self.assertIn("Tracy tool not found", printed)
        self.assertIn("TT_METAL_HOME", printed)

    def test_profiler_is_never_started_when_the_tool_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(t, 'find_tt_metal_path', return_value=tmp), \
             patch('builtins.print'), \
             patch.object(t.subprocess, 'Popen') as popen:
            with self.assertRaises(SystemExit):
                t.profile_one("p", "tests/foo.py", debug=False)
        popen.assert_not_called()


# ---------------------------------------------------------------------------
# Operation names vs. paths that happen to share the name
# ---------------------------------------------------------------------------

class TestOperationNameResolution(unittest.TestCase):

    def _parse_in(self, cwd, argv):
        old_cwd = os.getcwd()
        try:
            os.chdir(cwd)
            with patch.object(t, 'load_config_file', return_value={}), \
                 patch('builtins.print') as mock_print:
                result = t.parse_args(argv)
        finally:
            os.chdir(old_cwd)
            for key in list(os.environ):
                if key.startswith('TTPERF_CUSTOM_'):
                    del os.environ[key]
        printed = "\n".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
        return result, printed

    def test_operation_wins_over_same_named_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'log'))
            (name, test_cmd, *_), printed = self._parse_in(tmp, ['log'])
        self.assertTrue(test_cmd.endswith('::TestEltwiseOperations::test_log'))
        self.assertEqual(name, 'test_log')
        self.assertIn("./log", printed)

    def test_explicit_path_is_still_a_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'log'))
            (_, test_cmd, *_), _ = self._parse_in(tmp, ['./log'])
        self.assertEqual(test_cmd, './log')

    def test_existing_non_operation_directory_is_a_test_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'my_tests'))
            (_, test_cmd, *_), _ = self._parse_in(tmp, ['my_tests'])
        self.assertEqual(test_cmd, 'my_tests')

    def test_operation_name_is_case_insensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            (_, test_cmd, _, custom, *_), _ = self._parse_in(
                tmp, ['BITWISE_AND', '--shape', '1,1,4,4'])
        self.assertTrue(test_cmd.endswith('::test_bitwise_and'))
        # bitwise operations only run on integers, whatever the casing
        self.assertEqual(custom['dtype'], 'int32')


# ---------------------------------------------------------------------------
# Reported configuration — only what the CSV really contains
# ---------------------------------------------------------------------------

class TestExtractConfigFromCsv(unittest.TestCase):

    def _config(self, header, row):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'ops.csv')
            with open(path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerow(row)
            return t.extract_config_from_csv(path)

    def test_full_row(self):
        config = self._config(
            ["DEVICE KERNEL DURATION [ns]", "INPUT_0_W_PAD[LOGICAL]", "INPUT_0_Z_PAD[LOGICAL]",
             "INPUT_0_Y_PAD[LOGICAL]", "INPUT_0_X_PAD[LOGICAL]", "OUTPUT_0_DATATYPE",
             "OUTPUT_0_LAYOUT", "OUTPUT_0_MEMORY"],
            [100, "1[1]", "1[1]", "64[64]", "32[32]", "FLOAT32", "ROW_MAJOR", "DEV_1_L1_INTERLEAVED"],
        )
        self.assertEqual(config, {
            'shape': '1, 1, 64, 32', 'dtype': 'float32',
            'layout': 'row_major', 'memory_config': 'l1',
        })

    def test_missing_columns_are_not_invented(self):
        config = self._config(["DEVICE KERNEL DURATION [ns]"], [100])
        self.assertEqual(config, {})

    def test_empty_cells_are_not_reported(self):
        config = self._config(
            ["DEVICE KERNEL DURATION [ns]", "INPUT_0_W_PAD[LOGICAL]", "OUTPUT_0_DATATYPE",
             "INPUT_0_DATATYPE", "OUTPUT_0_MEMORY"],
            [100, "", "", "INT32", ""],
        )
        self.assertEqual(config, {'dtype': 'int32'})

    def test_plain_numeric_dimensions(self):
        config = self._config(
            ["INPUT_0_W_PAD[LOGICAL]", "INPUT_0_Z_PAD[LOGICAL]",
             "INPUT_0_Y_PAD[LOGICAL]", "INPUT_0_X_PAD[LOGICAL]"],
            [1, 1, 32, 32],
        )
        self.assertEqual(config, {'shape': '1, 1, 32, 32'})

    def test_no_expected_config_for_tests_that_are_not_operations(self):
        info = {'test_name': 'my_model_forward', 'status': 'PASSED', 'config': {}}
        with patch('builtins.print') as mock_print:
            t.print_test_summary(info, '/tmp/x.csv', 1.0)
            other = "\n".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
        info['test_name'] = 'add'
        with patch('builtins.print') as mock_print:
            t.print_test_summary(info, '/tmp/x.csv', 1.0)
            op = "\n".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
        self.assertIn("Configuration: Not detected", other)
        self.assertIn("(expected)", op)


# ---------------------------------------------------------------------------
# Website data — public/ops.json must match what the CLI exposes
# ---------------------------------------------------------------------------

class TestSiteOpsInSync(unittest.TestCase):

    REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

    def _load(self):
        import json
        path = os.path.join(self.REPO_ROOT, 'public', 'ops.json')
        if not os.path.exists(path):
            self.skipTest("public/ops.json not present (installed package, not a checkout)")
        with open(path) as f:
            return json.load(f)

    def test_ops_json_matches_cli_operation_list(self):
        data = self._load()
        site_ops = sorted(op['name'] for op in data['operations'])
        cli_ops = sorted(t.get_operation_test_mapping().keys())
        self.assertEqual(site_ops, cli_ops,
                         "public/ops.json is stale — run: python3 web/generate_ops.py")
        self.assertEqual(data['count'], len(cli_ops))

    def test_ops_json_categories_match_cli(self):
        for op in self._load()['operations']:
            self.assertEqual(op['category'], t.categorize_operation(op['name']), op['name'])

    def test_categories(self):
        self.assertEqual(t.categorize_operation('relu'), 'Unary')
        self.assertEqual(t.categorize_operation('add'), 'Binary')
        self.assertEqual(t.categorize_operation('add_'), 'Binary')
        self.assertEqual(t.categorize_operation('add_bw'), 'Backward')
        self.assertEqual(t.categorize_operation('where'), 'Ternary')
        self.assertEqual(t.categorize_operation('sum'), 'Reduction')
        self.assertEqual(t.categorize_operation('polar'), 'Complex')

    def test_ops_json_configs_match_cli(self):
        data = self._load()
        for op in data['operations']:
            cfg = t.get_operation_config(op['name'])
            self.assertEqual(op['dtype'], cfg['dtype'], op['name'])
            self.assertEqual(op['layout'], cfg['layout'], op['name'])
            self.assertEqual(op['shape'], "x".join(str(d) for d in cfg['shape']), op['name'])


# ---------------------------------------------------------------------------
# Bundled operations test file — static checks (it needs ttnn hardware to run)
# ---------------------------------------------------------------------------

class TestBundledOperationsFile(unittest.TestCase):

    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(t.__file__)), 'data')
    TEST_FILE = os.path.join(DATA_DIR, 'test_eltwise_operations.py')
    CONFIG_FILE = os.path.join(DATA_DIR, 'operation_configs.json')

    def _tree(self):
        import ast
        with open(self.TEST_FILE) as f:
            return ast, ast.parse(f.read())

    def test_does_not_import_pkg_resources(self):
        # pkg_resources is gone from current setuptools, and Python 3.12+ venvs
        # ship without setuptools: importing it breaks every `ttperf <op>` run.
        ast, tree = self._tree()
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split('.')[0])
        self.assertNotIn('pkg_resources', imported)

    def test_only_needs_what_every_tt_metal_environment_has(self):
        """Top-level imports are limited to the stdlib, pytest, torch and ttnn.

        Anything else (scipy for the i1 reference) is imported inside the one
        test that needs it, so its absence cannot fail all 263 operations.
        """
        allowed = {'pytest', 'torch', 'ttnn', 'typing', 'tests', 'os', 'json'}
        imported = set()
        for node in self._tree()[1].body:
            if isinstance(node, ast.Import):
                imported.update(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or '').split('.')[0])
        self.assertEqual(imported - allowed, set())

    def test_cli_categories_agree_with_the_files_own_inventory(self):
        """--list-ops and the website group operations the way the file does."""
        ast, tree = self._tree()
        inventory = {}
        for node in tree.body:
            if not (isinstance(node, ast.FunctionDef) and node.name.startswith('get_all_')):
                continue
            kind = node.name[len('get_all_'):-len('_operations')]
            for ret in ast.walk(node):
                if isinstance(ret, ast.Return) and isinstance(ret.value, ast.List):
                    inventory[kind] = [e.value for e in ret.value.elts]
        self.assertGreater(len(inventory.get('binary', [])), 50)
        wrong = {
            op: t.categorize_operation(op)
            for kind in ('unary', 'binary', 'ternary', 'reduction')
            for op in inventory[kind]
            if t.categorize_operation(op) != kind.capitalize()
        }
        self.assertEqual(wrong, {})
        for op in ('bitwise_left_shift', 'bitwise_right_shift'):
            self.assertEqual(t.categorize_operation(op), 'Binary')

    def test_no_duplicate_test_methods(self):
        # A second definition silently replaces the first one in the class body.
        ast, tree = self._tree()
        cls = next(n for n in ast.walk(tree)
                   if isinstance(n, ast.ClassDef) and n.name == 'TestEltwiseOperations')
        names = [n.name for n in cls.body if isinstance(n, ast.FunctionDef)]
        dupes = sorted({n for n in names if names.count(n) > 1})
        self.assertEqual(dupes, [])

    def test_operation_configs_have_no_duplicate_keys(self):
        import json

        def reject_duplicates(pairs):
            keys = [k for k, _ in pairs]
            dupes = sorted({k for k in keys if keys.count(k) > 1})
            if dupes:
                raise AssertionError(f"duplicate keys in operation_configs.json: {dupes}")
            return dict(pairs)

        with open(self.CONFIG_FILE) as f:
            configs = json.load(f, object_pairs_hook=reject_duplicates)
        self.assertIn('defaults', configs)

    def test_every_configured_operation_has_a_test(self):
        import json
        with open(self.CONFIG_FILE) as f:
            configured = set(json.load(f)['operations'])
        missing = sorted(configured - set(t.get_operation_test_mapping()))
        self.assertEqual(missing, [])

    def test_config_helpers_work_without_pkg_resources(self):
        """Import the bundled file with ttnn/torch stubbed and pkg_resources blocked."""
        import importlib.util
        import types

        class _Stub(types.ModuleType):
            __path__ = []  # look like a package so submodule imports resolve

            def __getattr__(self, name):
                if name.startswith('__'):
                    raise AttributeError(name)
                return MagicMock()

        stubs = {name: _Stub(name) for name in (
            'pytest', 'torch', 'ttnn', 'tests', 'tests.ttnn',
            'tests.ttnn.utils_for_testing', 'scipy', 'scipy.special', 'numpy')}
        stubs['pkg_resources'] = None  # makes `import pkg_resources` raise ImportError
        env = {k: v for k, v in os.environ.items() if not k.startswith('TTPERF_CUSTOM_')}
        with patch.dict(sys.modules, stubs), patch.dict(os.environ, env, clear=True):
            spec = importlib.util.spec_from_file_location('_ttperf_bundled_ops', self.TEST_FILE)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cfg = module.get_operation_config('bitwise_left_shift')
            self.assertEqual(cfg['dtype'], 'int32')
            self.assertEqual((cfg['min_val'], cfg['max_val']), (0, 31))
            self.assertEqual(module.get_operation_config('add')['shape'], [1, 1, 32, 32])
            self.assertTrue(callable(module.TestEltwiseOperations.test_bitwise_left_shift))


# ---------------------------------------------------------------------------
# main() end to end with a fake profiler — exit codes and the --json report
# ---------------------------------------------------------------------------

class TestMainWithFakeProfiler(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.json_path = os.path.join(self.tmp.name, 'out', 'report.json')

    def _csv(self, name, durations):
        path = os.path.join(self.tmp.name, name)
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["DEVICE KERNEL DURATION [ns]", "OUTPUT_0_DATATYPE"])
            for d in durations:
                writer.writerow([d, "BFLOAT16"])
        return path

    def _run(self, argv, outputs, cases=None):
        """Run main() with profile_one returning each of ``outputs`` in turn."""
        import json
        outputs = iter(outputs)
        patches = [
            patch.object(sys, 'argv', ['ttperf'] + argv),
            patch.object(t, 'load_config_file', return_value={}),
            patch.object(t, 'profile_one', side_effect=lambda *a, **k: next(outputs)),
            # The tests name placeholder paths (tests/x.py) that do not exist.
            patch.object(t, 'resolve_test_path', side_effect=lambda cmd: (cmd, None)),
            patch('builtins.print'),
        ]
        if cases is not None:
            patches.append(patch.object(t, 'enumerate_test_cases', return_value=cases))
        code = 0
        for p in patches:
            p.start()
        try:
            t.main()
        except SystemExit as e:
            code = e.code
        finally:
            for p in reversed(patches):
                p.stop()
        report = None
        if os.path.exists(self.json_path):
            with open(self.json_path) as f:
                report = json.load(f)
        return code, report

    def test_passing_run_writes_report_and_exits_zero(self):
        csv_path = self._csv('a.csv', [100.0, 50.5])
        output = (f"x.py::test_thing PASSED\n==== 1 passed in 1.00s ====\n"
                  f"OPs csv generated at: {csv_path}\n")
        code, report = self._run(
            ['tests/x.py::test_thing', '--no-split', '--json', self.json_path], [output])
        self.assertEqual(code, 0)
        self.assertTrue(report['ok'])
        self.assertEqual(report['profile'], 'test_thing')
        self.assertEqual(len(report['cases']), 1)
        case = report['cases'][0]
        self.assertEqual(case['test'], 'test_thing')
        self.assertEqual(case['status'], 'PASSED')
        self.assertAlmostEqual(case['device_kernel_duration_ns'], 150.5)
        self.assertEqual(case['csv_path'], csv_path)
        self.assertEqual(case['config']['dtype'], 'bfloat16')

    def test_failed_test_exits_one_and_report_says_so(self):
        csv_path = self._csv('b.csv', [10.0])
        output = f"==== 1 failed in 1.00s ====\nOPs csv generated at: {csv_path}\n"
        code, report = self._run(
            ['tests/x.py::test_thing', '--no-split', '--json', self.json_path], [output])
        self.assertEqual(code, 1)
        self.assertFalse(report['ok'])
        self.assertEqual(report['cases'][0]['status'], 'FAILED')

    def test_missing_csv_still_writes_report(self):
        code, report = self._run(
            ['tests/x.py::test_thing', '--no-split', '--json', self.json_path],
            ["profiler crashed\n"])
        self.assertEqual(code, 1)
        self.assertFalse(report['ok'])
        self.assertEqual(report['cases'][0]['status'], 'ERROR (no CSV)')
        self.assertIsNone(report['cases'][0]['device_kernel_duration_ns'])

    def test_per_case_report_keeps_cases_separate(self):
        csv_a = self._csv('c1.csv', [100.0])
        csv_b = self._csv('c2.csv', [300.0])
        outputs = [
            f"==== 1 passed in 1.00s ====\nOPs csv generated at: {csv_a}\n",
            f"==== 1 failed in 1.00s ====\nOPs csv generated at: {csv_b}\n",
        ]
        cases = [{'cmd': 'tests/x.py::test_p[a]', 'label': 'test_p[a]'},
                 {'cmd': 'tests/x.py::test_p[b]', 'label': 'test_p[b]'}]
        code, report = self._run(
            ['tests/x.py::test_p', '--json', self.json_path], outputs, cases=cases)
        self.assertEqual(code, 1)
        self.assertFalse(report['ok'])
        self.assertEqual([c['test'] for c in report['cases']], ['test_p[a]', 'test_p[b]'])
        self.assertEqual([c['status'] for c in report['cases']], ['PASSED', 'FAILED'])
        self.assertEqual([c['device_kernel_duration_ns'] for c in report['cases']], [100.0, 300.0])

    def test_operation_run_reports_custom_config(self):
        csv_path = self._csv('d.csv', [42.0])
        output = (f"test_eltwise_operations.py::TestEltwiseOperations::test_add PASSED\n"
                  f"==== 1 passed in 1.00s ====\nOPs csv generated at: {csv_path}\n")
        with patch.dict(os.environ, {}, clear=False):
            code, report = self._run(
                ['add', '--shape', '1,1,64,64', '--l1', '--json', self.json_path], [output])
            for key in [k for k in os.environ if k.startswith('TTPERF_CUSTOM_')]:
                del os.environ[key]
        self.assertEqual(code, 0)
        cfg = report['cases'][0]['config']
        self.assertEqual(cfg['shape'], [1, 1, 64, 64])
        self.assertEqual(cfg['memory_config'], 'l1')

    def test_no_report_without_flag(self):
        csv_path = self._csv('e.csv', [1.0])
        output = f"==== 1 passed in 1.00s ====\nOPs csv generated at: {csv_path}\n"
        code, report = self._run(['tests/x.py::test_thing', '--no-split'], [output])
        self.assertEqual(code, 0)
        self.assertIsNone(report)

    # -- --baseline / --max-regression ------------------------------------

    def _baseline(self, cases):
        import json
        path = os.path.join(self.tmp.name, 'baseline.json')
        with open(path, 'w') as f:
            json.dump({'ttperf_version': 'x', 'profile': 'p', 'ok': True, 'cases': cases}, f)
        return path

    def _run_thing(self, duration, extra):
        csv_path = self._csv('b.csv', [duration])
        output = f"==== 1 passed in 1.00s ====\nOPs csv generated at: {csv_path}\n"
        return self._run(
            ['tests/x.py::test_thing', '--no-split', '--json', self.json_path] + extra, [output])

    def test_baseline_change_is_reported_without_failing(self):
        base = self._baseline([{'test': 'test_thing', 'device_kernel_duration_ns': 100.0}])
        code, report = self._run_thing(150.0, ['--baseline', base])
        self.assertEqual(code, 0)
        self.assertTrue(report['ok'])
        case = report['cases'][0]
        self.assertAlmostEqual(case['baseline_duration_ns'], 100.0)
        self.assertAlmostEqual(case['change_pct'], 50.0)
        self.assertEqual(report['baseline']['regressions'], [])

    def test_regression_beyond_limit_exits_one(self):
        base = self._baseline([{'test': 'test_thing', 'device_kernel_duration_ns': 100.0}])
        code, report = self._run_thing(106.0, ['--baseline', base, '--max-regression', '5'])
        self.assertEqual(code, 1)
        self.assertFalse(report['ok'])
        self.assertEqual(report['cases'][0]['status'], 'PASSED')
        self.assertEqual(report['baseline']['regressions'], ['test_thing'])
        self.assertEqual(report['baseline']['max_regression_pct'], 5.0)

    def test_change_within_limit_and_speedups_pass(self):
        base = self._baseline([{'test': 'test_thing', 'device_kernel_duration_ns': 100.0}])
        for duration in (104.0, 20.0):
            code, report = self._run_thing(duration, ['--baseline', base, '--max-regression', '5'])
            self.assertEqual(code, 0, duration)
            self.assertTrue(report['ok'])

    def test_same_file_can_be_baseline_and_report(self):
        import json
        os.makedirs(os.path.dirname(self.json_path))
        with open(self.json_path, 'w') as f:
            json.dump({'cases': [{'test': 'test_thing', 'device_kernel_duration_ns': 200.0}]}, f)
        code, report = self._run_thing(100.0, ['--baseline', self.json_path])
        self.assertEqual(code, 0)
        self.assertAlmostEqual(report['cases'][0]['change_pct'], -50.0)
        self.assertAlmostEqual(report['cases'][0]['device_kernel_duration_ns'], 100.0)

    def test_missing_baseline_is_a_note_unless_gating(self):
        missing = os.path.join(self.tmp.name, 'nope.json')
        code, report = self._run_thing(100.0, ['--baseline', missing])
        self.assertEqual(code, 0)
        self.assertNotIn('baseline', report)
        self.assertNotIn('change_pct', report['cases'][0])
        os.remove(self.json_path)
        code, report = self._run_thing(100.0, ['--baseline', missing, '--max-regression', '5'])
        self.assertEqual(code, 1)
        self.assertIsNone(report)  # stopped before profiling anything

    def test_unusable_baseline_stops_before_profiling(self):
        bad = os.path.join(self.tmp.name, 'bad.json')
        for content in ('not json', '[1, 2]', '{"cases": 3}'):
            with open(bad, 'w') as f:
                f.write(content)
            code, report = self._run_thing(100.0, ['--baseline', bad])
            self.assertEqual(code, 1, content)
            self.assertIsNone(report)

    def test_max_regression_argument_validation(self):
        base = self._baseline([])
        for extra in (['--max-regression', '5'],
                      ['--baseline', base, '--max-regression', '-1'],
                      ['--baseline', base, '--max-regression', 'nan']):
            code, report = self._run_thing(100.0, extra)
            self.assertEqual(code, 2, extra)
            self.assertIsNone(report)


class TestCompareWithBaseline(unittest.TestCase):

    def _result(self, label='t', duration=110.0, config=None):
        return {'label': label, 'status': 'PASSED', 'duration': duration, 'config': config or {}}

    def test_uncomparable_cases_never_count_as_regressions(self):
        results = [
            self._result('new'),
            self._result('no_base_duration'),
            self._result('zero_base'),
            self._result('bool_base'),
            self._result('no_duration_now', duration=None),
            self._result('reshaped', duration=999.0, config={'shape': '1, 1, 64, 64'}),
        ]
        baseline = {
            'no_base_duration': {'device_kernel_duration_ns': None},
            'zero_base': {'device_kernel_duration_ns': 0},
            'bool_base': {'device_kernel_duration_ns': True},
            'no_duration_now': {'device_kernel_duration_ns': 100.0},
            'reshaped': {'device_kernel_duration_ns': 100.0, 'config': {'shape': '1, 1, 32, 32'}},
        }
        self.assertEqual(t.compare_with_baseline(results, baseline, max_regression=0), [])
        notes = {r['label']: r['baseline_note'] for r in results}
        self.assertEqual(notes['new'], 'not in baseline')
        self.assertEqual(notes['no_base_duration'], 'baseline has no duration')
        self.assertEqual(notes['zero_base'], 'baseline has no duration')
        self.assertEqual(notes['bool_base'], 'baseline has no duration')
        self.assertEqual(notes['no_duration_now'], 'no duration in this run')
        self.assertEqual(notes['reshaped'], 'configuration changed')
        self.assertTrue(all(r['change_pct'] is None for r in results))

    def test_equal_configs_in_different_notations_are_compared(self):
        # a run with --shape records a tuple; a plain run records the CSV text
        results = [self._result(config={'shape': (1, 1, 32, 32), 'dtype': 'bfloat16',
                                        'memory_config': 'dram'})]
        baseline = {'t': {'device_kernel_duration_ns': 100.0,
                          'config': {'shape': '1, 1, 32, 32', 'dtype': 'bfloat16'}}}
        self.assertEqual(t.compare_with_baseline(results, baseline, max_regression=5), ['t'])
        self.assertAlmostEqual(results[0]['change_pct'], 10.0)

    def test_a_gate_that_compared_nothing_says_so(self):
        def printed(results):
            regressions = t.compare_with_baseline(results, {'t': {'device_kernel_duration_ns': 100.0}}, 5.0)
            with patch('builtins.print') as out:
                t.print_baseline_comparison(results, 'base.json', 5.0, regressions)
            return "\n".join(" ".join(str(a) for a in call.args) for call in out.call_args_list)

        nothing = printed([self._result(duration=None)])
        self.assertIn("was not checked", nothing)
        self.assertNotIn("No case is slower", nothing)
        compared = printed([self._result(duration=101.0)])
        self.assertIn("No case is slower", compared)
        self.assertNotIn("was not checked", compared)

    def test_only_cases_over_the_limit_are_listed(self):
        results = [self._result('a', 104.0), self._result('b', 131.0), self._result('c', 50.0)]
        baseline = {k: {'device_kernel_duration_ns': 100.0} for k in 'abc'}
        self.assertEqual(t.compare_with_baseline(results, baseline, max_regression=5), ['b'])
        self.assertEqual(t.compare_with_baseline(results, baseline), [])

    def test_parse_compare_args_leaves_other_arguments_alone(self):
        baseline, limit, rest = t.parse_compare_args(
            ['add', '--shape', '1,1,8,8', '--baseline', 'b.json', '--max-regression=7.5', '-q'])
        self.assertEqual((baseline, limit), ('b.json', 7.5))
        self.assertEqual(rest, ['add', '--shape', '1,1,8,8', '-q'])
        # abbreviations of other options (--m for --memory-config) are not swallowed
        self.assertEqual(t.parse_compare_args(['add', '--m', 'l1']), (None, None, ['add', '--m', 'l1']))


# ---------------------------------------------------------------------------
# Interrupting a run — the profiler's whole process tree must go away
# ---------------------------------------------------------------------------

@unittest.skipUnless(os.name == 'posix', "process groups are POSIX-only")
class TestStopProfiler(unittest.TestCase):

    def _group_alive(self, pgid):
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        return True

    def _spawn(self, script):
        import subprocess
        import time
        process = subprocess.Popen(script, shell=True, start_new_session=True)
        self.addCleanup(lambda: self._group_alive(process.pid) and os.killpg(process.pid, 9))
        time.sleep(0.3)
        self.assertTrue(self._group_alive(process.pid))
        return process

    def test_stops_the_shell_and_its_children(self):
        process = self._spawn("sleep 60 & sleep 60")
        t.stop_profiler(process, grace=2.0)
        self.assertFalse(self._group_alive(process.pid))
        self.assertIsNotNone(process.poll())

    def test_kills_processes_that_ignore_polite_signals(self):
        process = self._spawn("trap '' INT TERM; sleep 60 & sleep 60")
        t.stop_profiler(process, grace=0.3)
        self.assertFalse(self._group_alive(process.pid))

    def test_already_finished_process_is_fine(self):
        import subprocess
        process = subprocess.Popen("true", shell=True, start_new_session=True)
        process.wait()
        t.stop_profiler(process, grace=0.3)  # must not raise

    def test_sigterm_stops_the_profiler_and_still_writes_the_report(self):
        """End to end: `kill <ttperf>` leaves no stray profiler behind."""
        import json
        import signal
        import subprocess
        import time
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as tmp:
            tool_dir = os.path.join(tmp, 'checkout', 'tools', 'tracy')
            os.makedirs(tool_dir)
            pid_file = os.path.join(tmp, 'pids')
            tool = os.path.join(tool_dir, 'profile_this.py')
            with open(tool, 'w') as f:
                f.write(f"#!{sys.executable}\n"
                        "import os, subprocess\n"
                        "child = subprocess.Popen(['sleep', '60'])\n"
                        f"with open({pid_file + '.tmp'!r}, 'w') as f:\n"
                        "    f.write(f'{os.getpid()} {child.pid}')\n"
                        f"os.rename({pid_file + '.tmp'!r}, {pid_file!r})\n"
                        "child.wait()\n")
            os.chmod(tool, 0o755)
            os.makedirs(os.path.join(tmp, 'tests'))
            with open(os.path.join(tmp, 'tests', 'x.py'), 'w') as f:
                f.write("def test_thing():\n    pass\n")
            report = os.path.join(tmp, 'report.json')
            env = dict(os.environ, PYTHONPATH=repo, TT_METAL_HOME=os.path.join(tmp, 'checkout'),
                       HOME=tmp)
            proc = subprocess.Popen(
                [sys.executable, '-m', 'ttperf.ttperf', '--quiet', '--no-split',
                 'tests/x.py::test_thing', '--json', report],
                cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                deadline = time.monotonic() + 20
                while not os.path.exists(pid_file) and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(os.path.exists(pid_file), "fake profiler never started")
                with open(pid_file) as f:
                    pids = [int(p) for p in f.read().split()]
                proc.send_signal(signal.SIGTERM)
                out, _ = proc.communicate(timeout=40)
            finally:
                if proc.poll() is None:
                    proc.kill()
            self.assertEqual(proc.returncode, 128 + signal.SIGTERM, out)

            def running(pid):
                try:
                    with open(f'/proc/{pid}/stat') as f:
                        return f.read().rsplit(')', 1)[1].split()[0] != 'Z'
                except OSError:
                    pass
                try:
                    os.kill(pid, 0)
                except OSError:
                    return False
                return not os.path.isdir('/proc')

            deadline = time.monotonic() + 5
            while any(running(p) for p in pids) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse([p for p in pids if running(p)], "profiler processes left behind")
            with open(report) as f:
                data = json.load(f)
            self.assertFalse(data['ok'])
            self.assertEqual(len(data['cases']), 1)


# ---------------------------------------------------------------------------
# Several operations in one run, mistyped targets, interrupts while collecting
# ---------------------------------------------------------------------------

class TestTargetParsing(unittest.TestCase):

    def _cli(self, argv):
        """Run parse_cli; return (options or None, exit code or None, printed text)."""
        opts, code = None, None
        with patch.object(t, 'load_config_file', return_value={}), \
             patch.dict(os.environ, {}, clear=False), \
             patch('builtins.print') as mock_print:
            try:
                opts = t.parse_cli(argv)
            except SystemExit as e:
                code = e.code
            self.env = {k: v for k, v in os.environ.items() if k.startswith('TTPERF_CUSTOM_')}
        printed = "\n".join(str(c.args[0]) for c in mock_print.call_args_list if c.args)
        return opts, code, printed

    def test_single_operation_is_unchanged(self):
        opts, code, _ = self._cli(['add'])
        self.assertIsNone(code)
        self.assertIsNone(opts['operation_cases'])
        self.assertEqual(opts['name'], 'test_add')
        self.assertTrue(opts['test_cmd'].endswith('::TestEltwiseOperations::test_add'))

    def test_several_operations_become_one_case_each(self):
        opts, code, printed = self._cli(['add', 'RELU', 'add'])
        self.assertIsNone(code)
        cases = opts['operation_cases']
        self.assertEqual([c['label'] for c in cases],
                         ['TestEltwiseOperations::test_add', 'TestEltwiseOperations::test_relu'])
        # Same profile names and labels as two separate single-operation runs.
        self.assertEqual([c['name'] for c in cases], ['test_add', 'test_relu'])
        self.assertTrue(cases[1]['cmd'].endswith('::TestEltwiseOperations::test_relu'))
        self.assertIn('test_add, test_relu', printed)

    def test_profile_name_prefixes_each_operation(self):
        opts, _, _ = self._cli(['nightly', 'add', 'relu'])
        self.assertEqual(opts['name'], 'nightly')
        self.assertEqual([c['name'] for c in opts['operation_cases']],
                         ['nightly_add', 'nightly_relu'])

    def test_custom_config_is_recorded_per_operation(self):
        opts, _, _ = self._cli(['add', 'bitwise_and', '--dtype', 'fp32', '--l1', '-q'])
        add, bitwise = opts['operation_cases']
        self.assertEqual(add['config']['dtype'], 'float32')
        self.assertEqual(add['config']['memory_config'], 'l1')
        # bitwise tests always run as int32; the requested dtype stays for add
        self.assertEqual(bitwise['config']['dtype'], 'int32')
        self.assertEqual(self.env.get('TTPERF_CUSTOM_DTYPE'), 'float32')

    def test_operation_mixed_with_path_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'test_mine.py')
            open(path, 'w').close()
            opts, code, printed = self._cli(['add', path])
        self.assertEqual(code, 2)
        self.assertIn('Cannot mix', printed)

    def test_two_paths_are_refused(self):
        _, code, printed = self._cli(['a.py', 'b.py'])
        self.assertEqual(code, 2)
        self.assertIn('Only one test path', printed)

    def test_two_stray_words_are_refused(self):
        _, code, printed = self._cli(['nightly', 'ad', 'relu'])
        self.assertEqual(code, 2)
        self.assertIn('Unexpected arguments: nightly ad', printed)
        self.assertIn('add', printed)

    def test_mistyped_operation_gets_a_suggestion_not_the_help_text(self):
        _, code, printed = self._cli(['sigmod'])
        self.assertEqual(code, 1)
        self.assertIn("'sigmod' is not a supported operation", printed)
        self.assertIn('Did you mean: sigmoid', printed)
        self.assertNotIn('Usage:', printed)

    def test_unrecognisable_word_has_no_suggestion(self):
        _, code, printed = self._cli(['zzzzqq'])
        self.assertEqual(code, 1)
        self.assertNotIn('Did you mean', printed)
        self.assertIn('--list-ops', printed)

    def test_directory_with_trailing_slash_names_the_profile(self):
        self.assertEqual(t.generate_profile_name('tests/unit/'), 'unit')


class TestMissingTestPath(unittest.TestCase):

    def test_existing_file_and_node_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'test_a.py')
            open(path, 'w').close()
            self.assertIsNone(t.missing_test_path(path))
            self.assertIsNone(t.missing_test_path(path + '::test_x[1]'))
            self.assertIsNone(t.missing_test_path(tmp))

    def test_missing_file_is_reported_without_the_node_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'nope.py')
            self.assertEqual(t.missing_test_path(path + '::test_x'), path)

    def test_path_relative_to_tt_metal_root_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'tests'))
            open(os.path.join(tmp, 'tests', 'test_a.py'), 'w').close()
            with patch.object(t, 'find_tt_metal_path', return_value=tmp):
                self.assertIsNone(t.missing_test_path('tests/test_a.py::test_x'))
                self.assertEqual(t.missing_test_path('tests/test_b.py'), 'tests/test_b.py')


class TestMainTargets(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.json_path = os.path.join(self.tmp.name, 'report.json')

    def _main(self, argv, **patches):
        import json
        active = [
            patch.object(sys, 'argv', ['ttperf'] + argv),
            patch.object(t, 'load_config_file', return_value={}),
            patch('builtins.print'),
        ] + [patch.object(t, key, **value) for key, value in patches.items()]
        code = 0
        mocks = [p.start() for p in active]
        try:
            t.main()
        except SystemExit as e:
            code = e.code
        finally:
            for p in reversed(active):
                p.stop()
        report = None
        if os.path.exists(self.json_path):
            with open(self.json_path) as f:
                report = json.load(f)
        return code, report, mocks[3:]

    def _output(self, name, duration, outcome='passed'):
        path = os.path.join(self.tmp.name, f'{name}.csv')
        with open(path, 'w') as f:
            f.write(f"DEVICE KERNEL DURATION [ns],OUTPUT_0_DATATYPE\n{duration},BFLOAT16\n")
        return f"==== 1 {outcome} in 1.00s ====\nOPs csv generated at: {path}\n"

    def test_missing_path_fails_before_the_profiler_starts(self):
        missing = os.path.join(self.tmp.name, 'nope.py')
        code, report, (profile_one, enumerate_cases) = self._main(
            [missing, '--json', self.json_path],
            profile_one={'return_value': ''}, enumerate_test_cases={'return_value': []})
        self.assertEqual(code, 1)
        profile_one.assert_not_called()
        enumerate_cases.assert_not_called()
        self.assertFalse(report['ok'])
        self.assertEqual(report['cases'], [])

    def test_several_operations_are_all_profiled_and_reported(self):
        outputs = iter([self._output('add', 100.0), self._output('relu', 200.0, 'failed')])
        code, report, (profile_one,) = self._main(
            ['add', 'relu', '--json', self.json_path],
            profile_one={'side_effect': lambda *a, **k: next(outputs)})
        self.assertEqual(code, 1)  # relu failed
        self.assertEqual([c.args[0] for c in profile_one.call_args_list], ['test_add', 'test_relu'])
        self.assertEqual(
            [(c['test'], c['status'], c['device_kernel_duration_ns']) for c in report['cases']],
            [('TestEltwiseOperations::test_add', 'PASSED', 100.0),
             ('TestEltwiseOperations::test_relu', 'FAILED', 200.0)])

    def test_multi_operation_report_works_as_baseline_for_a_single_run(self):
        outputs = iter([self._output('add', 100.0), self._output('relu', 200.0)])
        code, _, _ = self._main(['add', 'relu', '--json', self.json_path],
                                profile_one={'side_effect': lambda *a, **k: next(outputs)})
        self.assertEqual(code, 0)
        baseline = self.json_path
        self.json_path = os.path.join(self.tmp.name, 'new.json')
        code, report, _ = self._main(
            ['relu', '--json', self.json_path, '--baseline', baseline, '--max-regression', '5'],
            profile_one={'return_value': self._output('relu2', 300.0)})
        self.assertEqual(code, 1)
        self.assertEqual(report['baseline']['regressions'], ['TestEltwiseOperations::test_relu'])
        self.assertAlmostEqual(report['cases'][0]['change_pct'], 50.0)

    def test_ctrl_c_while_collecting_exits_130_without_a_traceback(self):
        path = os.path.join(self.tmp.name, 'test_a.py')
        open(path, 'w').close()
        code, _, (profile_one, _) = self._main(
            [path], profile_one={'return_value': ''},
            enumerate_test_cases={'side_effect': KeyboardInterrupt})
        self.assertEqual(code, 130)
        profile_one.assert_not_called()

    def test_interrupted_operation_is_still_in_the_report(self):
        code, report, _ = self._main(
            ['add', 'relu', '--json', self.json_path],
            profile_one={'side_effect': SystemExit(143)})
        self.assertEqual(code, 143)
        self.assertFalse(report['ok'])
        self.assertEqual([(c['test'], c['status']) for c in report['cases']],
                         [('TestEltwiseOperations::test_add', 'unknown')])


# ---------------------------------------------------------------------------
# The configuration that is reported is the one the bundled test runs with
# ---------------------------------------------------------------------------

def _load_bundled_ops(custom_env):
    """Import the bundled operations file with ttnn/torch stubbed out.

    Attribute lookups on the stubs are cached, so ``ttnn.float32`` is the same
    object every time and can be compared.
    """
    import importlib.util
    import types

    class _Stub(types.ModuleType):
        __path__ = []

        def __getattr__(self, name):
            if name.startswith('__'):
                raise AttributeError(name)
            value = MagicMock(name=f'{self.__name__}.{name}')
            setattr(self, name, value)
            return value

    stubs = {name: _Stub(name) for name in (
        'pytest', 'torch', 'ttnn', 'tests', 'tests.ttnn',
        'tests.ttnn.utils_for_testing', 'scipy', 'scipy.special', 'numpy')}
    env = {k: v for k, v in os.environ.items() if not k.startswith('TTPERF_CUSTOM_')}
    env.update(custom_env)
    test_file = os.path.join(os.path.dirname(os.path.abspath(t.__file__)),
                             'data', 'test_eltwise_operations.py')
    with patch.dict(sys.modules, stubs), patch.dict(os.environ, env, clear=True), \
            patch('builtins.print'):
        spec = importlib.util.spec_from_file_location('_ttperf_bundled_ops_cfg', test_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    created = []

    def fake_create(shape, dtype, device, *args, **kwargs):
        created.append((shape, dtype))
        return MagicMock(), MagicMock()

    module.create_test_tensor = fake_create
    module.assert_tensors_close = lambda *a, **k: None
    return module, stubs['ttnn'], created


class TestBundledTestsHonourRequestedConfig(unittest.TestCase):

    def test_binary_operations_use_the_requested_dtype(self):
        module, ttnn, created = _load_bundled_ops({'TTPERF_CUSTOM_DTYPE': 'float32'})
        module.run_binary_op_test(lambda a, b: a, lambda a, b: a, device=None)
        self.assertEqual([dtype for _, dtype in created], [ttnn.float32, ttnn.float32])

    def test_binary_operations_default_to_bfloat16(self):
        module, ttnn, created = _load_bundled_ops({})
        module.run_binary_op_test(lambda a, b: a, lambda a, b: a, device=None)
        self.assertEqual(created, [((1, 1, 32, 32), ttnn.bfloat16)] * 2)

    def test_glu_uses_a_requested_shape(self):
        module, _, created = _load_bundled_ops({'TTPERF_CUSTOM_SHAPE': '(1, 1, 8, 16)'})
        module.TestEltwiseOperations().test_glu(device=None)
        self.assertEqual(created[0][0], (1, 1, 8, 16))

    def test_glu_keeps_its_wide_default_when_only_other_settings_are_given(self):
        module, _, created = _load_bundled_ops({'TTPERF_CUSTOM_MEMORY_CONFIG': 'l1'})
        module.TestEltwiseOperations().test_glu(device=None)
        self.assertEqual(created[0][0], (1, 1, 32, 64))
        self.assertEqual(module.DEFAULT_SHAPE, (1, 1, 32, 32))

    def test_complex_outputs_use_the_requested_memory(self):
        module, ttnn, _ = _load_bundled_ops({'TTPERF_CUSTOM_MEMORY_CONFIG': 'l1'})
        module.TestEltwiseOperations().test_real(device=None)
        ttnn.real.assert_called_once()
        self.assertIs(ttnn.real.call_args.kwargs['memory_config'], ttnn.L1_MEMORY_CONFIG)


class TestEffectiveOperationConfig(unittest.TestCase):

    REQUESTED = {'shape': (1, 1, 32, 32), 'dtype': 'bfloat16', 'layout': 'tile', 'memory_config': 'l1'}

    def _cli(self, argv):
        env = {k: v for k, v in os.environ.items() if not k.startswith('TTPERF_CUSTOM_')}
        with patch.object(t, 'load_config_file', return_value={}), patch('builtins.print'), \
                patch.dict(os.environ, env, clear=True):
            opts = t.parse_cli(argv)
            return opts, dict(os.environ)

    def test_single_dtype_operations_report_their_dtype(self):
        for op, dtype in (('bitwise_not', 'int32'), ('i0_bw', 'float32'),
                          ('real', 'float32'), ('complex_recip', 'float32'), ('add', 'bfloat16')):
            self.assertEqual(t.effective_operation_config(op, self.REQUESTED)['dtype'], dtype, op)

    def test_requested_dtype_is_kept_for_ordinary_operations(self):
        requested = dict(self.REQUESTED, dtype='float32')
        self.assertEqual(t.effective_operation_config('add', requested), requested)

    def test_shape_falls_back_to_the_operation_default_only_when_not_requested(self):
        self.assertEqual(
            t.effective_operation_config('glu', self.REQUESTED, shape_requested=False)['shape'],
            (1, 1, 32, 64))
        self.assertEqual(
            t.effective_operation_config('glu', self.REQUESTED, shape_requested=True)['shape'],
            (1, 1, 32, 32))

    def test_cli_without_shape_leaves_the_shape_to_the_test(self):
        opts, env = self._cli(['glu', '--l1', '-q'])
        self.assertEqual(opts['custom_config']['shape'], (1, 1, 32, 64))
        self.assertNotIn('TTPERF_CUSTOM_SHAPE', env)
        self.assertEqual(env['TTPERF_CUSTOM_MEMORY_CONFIG'], 'l1')

    def test_cli_with_shape_passes_it_on(self):
        opts, env = self._cli(['glu', '--shape', '1,1,8,16', '-q'])
        self.assertEqual(opts['custom_config']['shape'], (1, 1, 8, 16))
        self.assertEqual(env['TTPERF_CUSTOM_SHAPE'], '(1, 1, 8, 16)')

    def test_cli_reports_float32_for_complex_operations(self):
        opts, _ = self._cli(['real', '--dtype', 'bf16', '-q'])
        self.assertEqual(opts['custom_config']['dtype'], 'float32')

    def test_several_operations_each_get_their_own_config(self):
        opts, env = self._cli(['add', 'glu', 'i0_bw', '--l1', '-q'])
        configs = [case['config'] for case in opts['operation_cases']]
        self.assertEqual([c['shape'] for c in configs], [(1, 1, 32, 32), (1, 1, 32, 64), (1, 1, 32, 32)])
        self.assertEqual([c['dtype'] for c in configs], ['bfloat16', 'bfloat16', 'float32'])
        self.assertNotIn('TTPERF_CUSTOM_SHAPE', env)

    def test_memory_config_value_is_case_insensitive(self):
        opts, _ = self._cli(['add', '--memory-config', 'L1', '-q'])
        self.assertEqual(opts['custom_config']['memory_config'], 'l1')


# ---------------------------------------------------------------------------
# Paths relative to the tt-metal root, typed from another directory
# ---------------------------------------------------------------------------

class TestResolveTestPath(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.join(os.path.realpath(self.tmp.name), 'checkout')
        self.elsewhere = os.path.join(os.path.realpath(self.tmp.name), 'elsewhere')
        os.makedirs(os.path.join(self.root, 'tests', 'unit'))
        os.makedirs(self.elsewhere)
        self.test_file = os.path.join(self.root, 'tests', 'unit', 'test_a.py')
        with open(self.test_file, 'w') as f:
            f.write("def test_x(): pass\n")
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.elsewhere)
        finder = patch.object(t, 'find_tt_metal_path', return_value=self.root)
        finder.start()
        self.addCleanup(finder.stop)

    def test_path_below_the_root_is_rewritten(self):
        self.assertEqual(t.resolve_test_path('tests/unit/test_a.py::test_x[1]'),
                         (self.test_file + '::test_x[1]', None))

    def test_existing_path_is_used_as_written(self):
        open('test_here.py', 'w').close()
        self.assertEqual(t.resolve_test_path('test_here.py::test_y'), ('test_here.py::test_y', None))

    def test_missing_path_is_reported(self):
        self.assertEqual(t.resolve_test_path('tests/unit/nope.py::test_x'),
                         ('tests/unit/nope.py::test_x', 'tests/unit/nope.py'))

    def test_directory_below_the_root_is_a_test_path_not_a_profile_name(self):
        with patch.object(t, 'load_config_file', return_value={}), patch('builtins.print'):
            opts = t.parse_cli(['tests/unit', '-q'])
        self.assertEqual(opts['test_cmd'], 'tests/unit')
        self.assertEqual(opts['name'], 'unit')

    def test_profiler_is_given_the_resolved_path(self):
        seen = []

        def fake_profile(name, test_cmd, debug):
            seen.append(test_cmd)
            return "no csv here"

        with patch.object(sys, 'argv', ['ttperf', 'tests/unit/test_a.py', '--no-split', '-q']), \
                patch.object(t, 'load_config_file', return_value={}), \
                patch.object(t, 'profile_one', side_effect=fake_profile), \
                patch('builtins.print'), self.assertRaises(SystemExit):
            t.main()
        self.assertEqual(seen, [self.test_file])


# ---------------------------------------------------------------------------
# A failed case says why
# ---------------------------------------------------------------------------

class TestFailureExcerpt(unittest.TestCase):

    OUTPUT = (
        "running pytest\n"
        "    def test_fail():\n"
        ">       assert compute() == 3\n"
        "E       assert 2 == 3\n"
        "E        +  where 2 = compute()\n"
        "Error: device log line that is not from pytest\n"
        "=========================== short test summary info ===========================\n"
        "\x1b[31mFAILED\x1b[0m tests/test_a.py::test_fail - assert 2 == 3\n"
        "========================= 1 failed in 0.10s =========================\n"
    )

    def test_picks_pytest_error_and_summary_lines(self):
        self.assertEqual(t.failure_excerpt(self.OUTPUT), [
            "E       assert 2 == 3",
            "E        +  where 2 = compute()",
            "FAILED tests/test_a.py::test_fail - assert 2 == 3",
        ])

    def test_limit_duplicates_and_long_lines(self):
        output = "E   same\n" * 3 + "".join(f"E   line {i}\n" for i in range(20)) + "E   " + "x" * 500
        excerpt = t.failure_excerpt(output, limit=5)
        self.assertEqual(len(excerpt), 5)
        self.assertEqual(excerpt[:2], ["E   same", "E   line 0"])
        self.assertLessEqual(len(t.failure_excerpt("E   " + "x" * 500)[0]), 200)

    def test_missing_file_and_skip_reasons_are_shown(self):
        output = "ERROR: file or directory not found: tests/x.py\nSKIPPED [1] a.py:3: needs N300\n"
        self.assertEqual(len(t.failure_excerpt(output)), 2)

    def test_nothing_for_a_clean_run(self):
        self.assertEqual(t.failure_excerpt("collected 1 item\n\n1 passed in 0.1s\n"), [])

    def _run_single(self, output, debug=False):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'ops.csv')
            with open(csv_path, 'w') as f:
                f.write("DEVICE KERNEL DURATION [ns]\n100\n")
            full = output + f"OPs csv generated at: {csv_path}\n"
            with patch.object(t, 'profile_one', return_value=full), patch('builtins.print') as out:
                ok = t.run_single('n', 'tests/test_a.py::test_fail', debug, None, True, None)
            return ok, "\n".join(" ".join(str(a) for a in call.args) for call in out.call_args_list)

    def test_failed_run_prints_the_reason_and_a_hint(self):
        ok, printed = self._run_single(self.OUTPUT)
        self.assertFalse(ok)
        self.assertIn("E       assert 2 == 3", printed)
        self.assertIn("--debug", printed)

    def test_debug_run_does_not_repeat_the_output(self):
        _, printed = self._run_single(self.OUTPUT, debug=True)
        self.assertNotIn("From the test output", printed)

    def test_passing_run_prints_no_reason(self):
        ok, printed = self._run_single("tests/test_a.py::test_fail PASSED\n1 passed in 0.1s\n")
        self.assertTrue(ok)
        self.assertNotIn("--debug", printed)

    def test_per_case_summary_shows_the_reason_under_the_case(self):
        with patch.object(t, 'profile_one', return_value=self.OUTPUT), patch('builtins.print') as out:
            ok = t.run_per_case('n', [{'cmd': 'a.py::test_fail', 'label': 'test_fail'},
                                      {'cmd': 'a.py::test_other', 'label': 'test_other'}],
                                False, True, None)
        printed = "\n".join(" ".join(str(a) for a in call.args) for call in out.call_args_list)
        self.assertFalse(ok)
        self.assertIn("        E       assert 2 == 3", printed)
        self.assertIn("--debug", printed)

    def test_json_report_carries_the_reason_for_failed_cases_only(self):
        import json
        results = [
            {'label': 'test_ok', 'status': 'PASSED', 'duration': 1.0},
            {'label': 'test_bad', 'status': 'FAILED', 'duration': 1.0,
             'details': ['E   assert 2 == 3']},
            {'label': 'test_gone', 'status': 'ERROR (no CSV)', 'duration': None},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'r.json')
            t.write_json_report(path, 'n', results)
            with open(path) as f:
                ok, bad, gone = json.load(f)['cases']
        self.assertNotIn('failure', ok)
        self.assertEqual(bad['failure'], ['E   assert 2 == 3'])
        self.assertEqual(gone['failure'], [])

    def test_main_writes_the_reason_into_the_report(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'ops.csv')
            with open(csv_path, 'w') as f:
                f.write("DEVICE KERNEL DURATION [ns]\n100\n")
            report_path = os.path.join(tmp, 'r.json')
            full = self.OUTPUT + f"OPs csv generated at: {csv_path}\n"
            with patch.object(sys, 'argv', ['ttperf', csv_path[:-4] + '.py::test_fail', '-q',
                                            '--json', report_path]), \
                    patch.object(t, 'load_config_file', return_value={}), \
                    patch.object(t, 'resolve_test_path', side_effect=lambda cmd: (cmd, None)), \
                    patch.object(t, 'profile_one', return_value=full), \
                    patch('builtins.print'), self.assertRaises(SystemExit):
                t.main()
            with open(report_path) as f:
                case = json.load(f)['cases'][0]
        self.assertEqual(case['status'], 'FAILED')
        self.assertIn('E       assert 2 == 3', case['failure'])


# ---------------------------------------------------------------------------
# A CSV without device kernel durations is not reported as "0.00 ns"
# ---------------------------------------------------------------------------

class TestMissingDurations(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _csv(self, body, name='ops.csv'):
        path = os.path.join(self.tmp.name, name)
        with open(path, 'w') as f:
            f.write(body)
        return path

    def test_empty_column_is_missing_not_zero(self):
        path = self._csv("OP CODE,DEVICE KERNEL DURATION [ns]\nAdd,\nRelu,\n")
        self.assertEqual(t.read_device_kernel_duration(path), (None, t.NO_DURATIONS))
        self.assertIsNone(t.safe_device_kernel_duration(path))

    def test_csv_without_rows_is_missing(self):
        path = self._csv("OP CODE,DEVICE KERNEL DURATION [ns]\n")
        self.assertEqual(t.read_device_kernel_duration(path), (None, t.NO_DURATIONS))

    def test_partly_filled_column_is_summed(self):
        path = self._csv("OP CODE,DEVICE KERNEL DURATION [ns]\nAdd,100\nHostOp,\nRelu,50.5\n")
        self.assertEqual(t.read_device_kernel_duration(path), (150.5, None))

    def test_a_real_zero_is_kept(self):
        path = self._csv("OP CODE,DEVICE KERNEL DURATION [ns]\nAdd,0\n")
        self.assertEqual(t.read_device_kernel_duration(path), (0.0, None))

    def test_missing_column_has_its_own_reason(self):
        path = self._csv("OP CODE,OTHER\nAdd,1\n")
        duration, reason = t.read_device_kernel_duration(path)
        self.assertIsNone(duration)
        self.assertNotEqual(reason, t.NO_DURATIONS)

    def _printed(self, mock):
        return "\n".join(" ".join(str(a) for a in call.args) for call in mock.call_args_list)

    def test_single_run_shows_na_and_explains(self):
        path = self._csv("OP CODE,DEVICE KERNEL DURATION [ns]\nAdd,\n")
        output = f"tests/test_a.py::test_x PASSED\n1 passed in 0.1s\nOPs csv generated at: {path}\n"
        results = []
        with patch.object(t, 'profile_one', return_value=output), patch('builtins.print') as out:
            ok = t.run_single('n', 'tests/test_a.py::test_x', False, None, True, None, results)
        printed = self._printed(out)
        self.assertTrue(ok)  # the test itself passed
        self.assertIn("total: n/a", printed)
        self.assertNotIn("0.00 ns", printed)
        self.assertIn("no device kernel durations", printed)
        self.assertIsNone(results[0]['duration'])
        self.assertEqual(results[0]['status'], 'PASSED')

    def test_single_run_with_unreadable_csv_still_fails(self):
        path = self._csv("OP CODE,OTHER\nAdd,1\n")
        output = f"1 passed in 0.1s\nOPs csv generated at: {path}\n"
        with patch.object(t, 'profile_one', return_value=output), patch('builtins.print'), \
                self.assertRaises(SystemExit) as ctx:
            t.run_single('n', 'tests/test_a.py::test_x', False, None, True, None)
        self.assertEqual(ctx.exception.code, 1)

    def test_per_case_run_explains_once(self):
        path = self._csv("OP CODE,DEVICE KERNEL DURATION [ns]\nAdd,\n")
        output = f"1 passed in 0.1s\nOPs csv generated at: {path}\n"
        cases = [{'cmd': 'a.py::test_x[1]', 'label': 'test_x[1]'},
                 {'cmd': 'a.py::test_x[2]', 'label': 'test_x[2]'}]
        with patch.object(t, 'profile_one', return_value=output), patch('builtins.print') as out:
            t.run_per_case('n', cases, False, True, None)
        printed = self._printed(out)
        self.assertEqual(printed.count("no device kernel durations"), 1)
        self.assertEqual(printed.count("DEVICE KERNEL DURATION [ns]: n/a"), 2)
