"""
run.py
======
Entry point for SkillMatch AI.

Usage
-----
    python run.py

The server starts on http://localhost:8091/
Open that URL in your browser to use the UI.
"""

import os
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def check_data_files() -> bool:
    """Verify the required CSV data files are present."""
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    required = [
        "occupations_en.csv",
        "skills_en.csv",
        "occupationSkillRelations_en.csv",
    ]
    missing = []
    for f in required:
        path = os.path.join(data_dir, f)
        if not os.path.exists(path) or os.path.getsize(path) < 1000:
            missing.append(f)
    if missing:
        print("ERROR: Missing data files:")
        for f in missing:
            print(f"  data/{f}")
        print("\nDownload them from:")
        print("  https://github.com/karam-hatem22/esco-dataset")
        return False
    return True


def check_dependencies() -> bool:
    """Check that required Python packages are installed."""
    missing = []
    try:
        import numpy
    except ImportError:
        missing.append("numpy")
    try:
        import sklearn
    except ImportError:
        missing.append("scikit-learn")
    try:
        import scipy
    except ImportError:
        missing.append("scipy")
    if missing:
        print("ERROR: Missing Python packages:", ", ".join(missing))
        print("Install them with:")
        print("  pip install -r requirements.txt")
        return False
    return True


def main():
    print("=" * 60)
    print("  SkillMatch AI — Career Recommendation System")
    print("=" * 60)

    if not check_dependencies():
        sys.exit(1)

    if not check_data_files():
        sys.exit(1)

    from server import run_server, PORT
    print(f"\n  Open http://localhost:{PORT}/ in your browser.\n")
    run_server(port=PORT, pre_load=True)


if __name__ == "__main__":
    main()
