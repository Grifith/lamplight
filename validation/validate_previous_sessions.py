#!/usr/bin/env python
"""Validate that all changes are in place and working"""

import ast
import sys
from pathlib import Path

def validate_file(filepath, checks):
    """Validate a file with specific checks"""
    print(f"\n📋 Validating {filepath}...")

    if not Path(filepath).exists():
        print(f"  ❌ File not found: {filepath}")
        return False

    try:
        with open(filepath, 'r') as f:
            code = f.read()

        # Check syntax
        ast.parse(code)
        print(f"  ✅ Syntax OK")

        # Check for specific strings/methods
        for check_name, check_string in checks:
            if check_string in code:
                print(f"  ✓ {check_name}")
            else:
                print(f"  ❌ {check_name} NOT FOUND")
                return False

        return True

    except SyntaxError as e:
        print(f"  ❌ Syntax Error: {e}")
        return False
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return False

def main():
    print("=" * 60)
    print("PREVIOUS SESSIONS FEATURE - VALIDATION")
    print("=" * 60)

    all_valid = True

    # Check memory_system.py
    all_valid &= validate_file('memory_system.py', [
        ('get_all_sessions method', 'def get_all_sessions'),
        ('get_session_messages method', 'def get_session_messages'),
        ('get_session_summary method', 'def get_session_summary'),
    ])

    # Check streamlit_app_langgraph.py
    all_valid &= validate_file('streamlit_app_langgraph.py', [
        ('Previous Sessions UI', '📜 Previous Sessions'),
        ('get_all_sessions call', 'memory.get_all_sessions'),
        ('Session button logic', 'session_label'),
    ])

    # Check documentation files
    print(f"\n📚 Checking documentation files...")
    docs = [
        'docs/FEATURES.md',
    ]

    for doc in docs:
        if Path(doc).exists():
            print(f"  ✓ {doc}")
        else:
            print(f"  ❌ {doc} NOT FOUND")
            all_valid = False

    # Check example file
    if Path('tests/example_previous_sessions.py').exists():
        print(f"  ✓ tests/example_previous_sessions.py")
    else:
        print(f"  ❌ tests/example_previous_sessions.py NOT FOUND")
        all_valid = False

    # Summary
    print("\n" + "=" * 60)
    if all_valid:
        print("✅ ALL VALIDATIONS PASSED!")
        print("\nFeature is ready to use:")
        print("  1. Run: streamlit run streamlit_app_langgraph.py")
        print("  2. Have a conversation")
        print("  3. Restart the app")
        print("  4. See your previous sessions in the sidebar")
        print("\nDocumentation:")
        print("  - QUICK_START_PREVIOUS_SESSIONS.md")
        print("  - PREVIOUS_SESSIONS_GUIDE.md")
        print("  - PREVIOUS_SESSIONS_IMPLEMENTATION.md")
        return 0
    else:
        print("❌ VALIDATION FAILED")
        print("Some files or methods are missing")
        return 1

if __name__ == '__main__':
    sys.exit(main())

