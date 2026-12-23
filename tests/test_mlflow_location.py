#!/usr/bin/env python
"""
Test script to show where MLflow logs are stored locally.
Runs with Python 3.14 in the venv.
"""

import os
import sys
from pathlib import Path

print("=" * 70)
print("MLflow Local Storage Location Test")
print("=" * 70)
print(f"Python version: {sys.version}")
print(f"Working directory: {os.getcwd()}")
print()

# Check if MLflow is installed
try:
    import mlflow
    print(f"✅ MLflow installed: version {mlflow.__version__}")
    mlflow_available = True
except ImportError as e:
    print(f"❌ MLflow not installed: {e}")
    print("\n   To install: pip install mlflow>=3.1.3")
    mlflow_available = False

print()

# Show where logs would be stored
print("=" * 70)
print("MLflow Storage Configuration")
print("=" * 70)

tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "genie-graph-dev")

print(f"MLFLOW_TRACKING_URI: {tracking_uri}")
print(f"MLFLOW_EXPERIMENT_NAME: {experiment_name}")
print()

# Resolve the full path
mlruns_path = Path(tracking_uri).resolve()
print(f"📁 Full path where MLflow logs will be stored:")
print(f"   {mlruns_path}")
print()

# Check if directory exists
if mlruns_path.exists():
    print(f"✅ Directory exists")

    # List contents
    items = list(mlruns_path.iterdir())
    if items:
        print(f"\n   Contents ({len(items)} items):")
        for item in sorted(items)[:10]:
            print(f"   - {item.name}")
    else:
        print("   (empty)")
else:
    print(f"❌ Directory does not exist yet")
    print(f"   It will be created automatically when MLflow is first used.")

print()

# If MLflow is available, initialize it
if mlflow_available:
    print("=" * 70)
    print("Initializing MLflow")
    print("=" * 70)

    try:
        # Set tracking URI
        mlflow.set_tracking_uri(tracking_uri)
        print(f"✅ Set tracking URI: {tracking_uri}")

        # Set experiment
        experiment = mlflow.set_experiment(experiment_name)
        print(f"✅ Set experiment: {experiment_name}")
        print(f"   Experiment ID: {experiment.experiment_id}")

        # Create a test run
        with mlflow.start_run(run_name="test-storage-location") as run:
            print(f"\n✅ Created test run: {run.info.run_id}")

            # Log test data
            mlflow.log_param("test_param", "test_value")
            mlflow.log_metric("test_metric", 42.0)

            print("   Logged test parameter and metric")

        print("\n" + "=" * 70)
        print("✅ MLflow initialized successfully!")
        print("=" * 70)

        # Show directory now
        if mlruns_path.exists():
            print(f"\n📂 Directory structure created at: {mlruns_path}/")

            # Walk the directory tree
            for root, dirs, files in os.walk(mlruns_path):
                level = root.replace(str(mlruns_path), '').count(os.sep)
                indent = '   ' * level
                print(f"{indent}{Path(root).name}/")

                sub_indent = '   ' * (level + 1)
                for file in sorted(files)[:5]:  # Limit files shown
                    print(f"{sub_indent}- {file}")

                # Limit depth
                if level >= 3:
                    break

        print("\n" + "=" * 70)
        print("🎯 Next Steps:")
        print("=" * 70)
        print(f"1. View logs in MLflow UI:")
        print(f"   mlflow ui --port 5000")
        print(f"   Then open: http://localhost:5000")
        print()
        print(f"2. Browse directory:")
        print(f"   ls -la {mlruns_path}/")
        print()
        print(f"3. Check experiment runs:")
        print(f"   Look for experiment: {experiment_name}")
        print("=" * 70)

    except Exception as e:
        print(f"❌ Error initializing MLflow: {e}")
        import traceback
        traceback.print_exc()
else:
    print("=" * 70)
    print("ℹ️  Install MLflow to create the storage directory")
    print("=" * 70)
    print("   pip install mlflow>=3.1.3")
    print()
    print(f"   Then the mlruns/ directory will be created at:")
    print(f"   {mlruns_path}")
    print("=" * 70)