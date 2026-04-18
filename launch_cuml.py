#!/usr/bin/env python3
"""
OmniGuard Launcher with cuML GPU Acceleration
This launcher enables cuML acceleration before importing scikit-learn,
providing up to 50x speedup for ML models.

Usage:
    python launch_cuml.py [script_args]

Or for specific components:
    python -m cuml.accel -m src.main fraud --dataset transactions --train

Requirements:
    - NVIDIA GPU with CUDA support
    - cuML installed: pip install cuml-cu12
    - CUDA 12.x
"""

import sys
import os


def main():
    """Launch OmniGuard with cuML acceleration."""
    print("🚀 OmniGuard with cuML GPU Acceleration")
    print("=" * 60)

    # Enable cuML acceleration before any sklearn imports
    try:
        from src.utils.cuml_accelerator import enable_cuml_acceleration, print_acceleration_status

        success = enable_cuml_acceleration()
        if success:
            print("✅ cuML acceleration enabled successfully!")
            print_acceleration_status()
        else:
            print("⚠️ cuML acceleration not available - using CPU")
            print("   Install cuML: pip install cuml-cu12")
    except Exception as e:
        print(f"⚠️ Could not enable cuML: {e}")
        print("   Continuing with CPU scikit-learn")

    print("\n" + "=" * 60)

    # Now import and run the main application
    # This ensures sklearn imports are intercepted by cuML
    try:
        from src.main import main as omniguard_main
        omniguard_main()
    except Exception as e:
        print(f"Error starting OmniGuard: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # Check if cuml module flag was passed
    if len(sys.argv) > 1 and sys.argv[1] == '--module':
        # Run with cuml.accel module
        import subprocess
        args = ['python', '-m', 'cuml.accel'] + sys.argv[2:]
        subprocess.run(args)
    else:
        main()
