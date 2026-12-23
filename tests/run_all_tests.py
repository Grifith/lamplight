"""
Master Test Runner
Runs all test suites separately and prints a clear per-suite summary.
Run: python tests/run_all_tests.py
"""

import io
import os
import sys
import unittest
from pathlib import Path

# Placeholder config so unit suites run without a .env (all external calls are mocked).
os.environ.setdefault("LLM_MODEL_NAME", "test-model")
os.environ.setdefault("GENIE_SPACE_ID", "test-space")

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

SUITES = [
    ("genie_client   ", "tests.test_genie_client"),
    ("memory_system  ", "tests.test_memory_system"),
    ("genie_graph    ", "tests.test_genie_graph"),
    ("utils          ", "tests.test_utils"),
    ("main           ", "tests.test_main"),
    ("key_insights   ", "tests.test_key_insights_task"),
    ("ui_helpers     ", "tests.test_streamlit_helpers"),
]


def run_suite(label: str, module_path: str) -> unittest.TestResult:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName(module_path)
    # Run silently then report ourselves
    buf = io.StringIO()
    result = unittest.TextTestRunner(verbosity=2, stream=buf).run(suite)
    return result, buf.getvalue()


def main():
    print("\n" + "=" * 65)
    print("  TEST RESULTS — ALL SUITES")
    print("=" * 65)

    total_run = total_fail = total_err = total_skip = 0
    all_passed = True
    suite_outputs = []

    for label, module in SUITES:
        result, output = run_suite(label, module)
        n = result.testsRun
        f = len(result.failures)
        e = len(result.errors)
        s = len(result.skipped)
        ok = n - f - e
        status = "✅ PASS" if (f + e) == 0 else "❌ FAIL"
        if (f + e) > 0:
            all_passed = False
        print(f"  {status}  {label}  {ok}/{n} passed", end="")
        if s:
            print(f"  ({s} skipped)", end="")
        print()
        total_run += n
        total_fail += f
        total_err += e
        total_skip += s
        if f or e:
            suite_outputs.append((label.strip(), output))

    print("=" * 65)
    total_ok = total_run - total_fail - total_err
    print(f"  Total: {total_ok}/{total_run} passed  |  "
          f"Failures: {total_fail}  |  Errors: {total_err}  |  Skipped: {total_skip}")
    print("=" * 65)

    if suite_outputs:
        print("\n── FAILURE DETAILS ──────────────────────────────────────────")
        for label, output in suite_outputs:
            print(f"\n[ {label} ]")
            # Print only failure/error lines
            for line in output.splitlines():
                if line.startswith("FAIL") or line.startswith("ERROR") or line.startswith("  "):
                    print(line)

    if all_passed:
        print("\n🎉  All suites passed.\n")
    else:
        print("\n⚠️   Some tests failed — see details above.\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

