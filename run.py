"""
Run the full pipeline: generate dataset → train models → start Flask app.
"""

import subprocess
import sys

def main():
    print("=" * 60)
    print("  Airline Flight Delay Prediction — Full Pipeline")
    print("=" * 60)

    # Step 1: Generate dataset
    print("\n[1/3] Generating synthetic dataset ...")
    subprocess.run([sys.executable, 'generate_dataset.py'], check=True)

    # Step 2: Train models
    print("\n[2/3] Training ML models ...")
    subprocess.run([sys.executable, 'train_model.py'], check=True)

    # Step 3: Start Flask app
    print("\n[3/3] Starting Flask web application ...")
    print("       Open http://localhost:5000 in your browser\n")
    subprocess.run([sys.executable, 'app.py'])


if __name__ == '__main__':
    main()
