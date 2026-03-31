#!/usr/bin/env python3
"""
ids-monitor — simulate live traffic monitoring row by row.

Usage:
    ids-monitor --models models/ --data traffic.csv --interval 0.5
"""
import argparse, sys, os, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ids.core import PrivacyPreservingIDS
from ids.preprocessing import Preprocessor
from ids.models import ModelTrainer


def main():
    parser = argparse.ArgumentParser(
        description="Live IDS traffic monitoring")
    parser.add_argument("--models",   required=True)
    parser.add_argument("--data",     required=True,
                        help="CSV file to stream row by row")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="Seconds between samples (default: 1.0)")
    parser.add_argument("--rows",     type=int, default=20,
                        help="Number of rows to monitor (default: 20)")
    parser.add_argument("--encrypt",  action="store_true")
    args = parser.parse_args()

    print("\n Privacy-Preserving IDS — Live Monitor")
    print("=" * 50)
    print(f"  Data     : {args.data}")
    print(f"  Interval : {args.interval}s")
    print(f"  Encrypted: {args.encrypt}")
    print(f"  Rows     : {args.rows}")
    print("\n  Press Ctrl+C to stop\n")

    # Load
    from ids.encryption import PaillierHE
    he = PaillierHE() if args.encrypt else None
    prep    = Preprocessor.load(args.models)
    trainer = ModelTrainer.load(args.models,
                                 num_classes=prep.num_classes,
                                 num_features=prep.num_features or 100)
    ids = PrivacyPreservingIDS(prep, trainer, he)

    # Load data
    df = pd.read_csv(args.data)
    if df.columns[-1].lower() in ['label','class','attack']:
        labels = df.iloc[:, -1].values
        X = df.iloc[:, :-1].values
    else:
        labels = None
        X = df.values

    print(f"  {'#':<5} {'Prediction':<14} {'Severity':<12} "
          f"{'Confidence':>10}  {'Time':>8}  {'True label'}")
    print(f"  {'-'*65}")

    attack_count = 0
    try:
        for i in range(min(args.rows, len(X))):
            result = ids.predict(X[i], use_encryption=args.encrypt,
                                 verbose=False)
            true_l = str(labels[i]) if labels is not None else "?"
            icon   = ids.SEVERITY.get(result["label"], ("?","?"))[1]
            status = "ALERT" if result["label"] != "Normal" else "     "
            if result["label"] != "Normal":
                attack_count += 1

            print(f"  {i+1:<5} {icon} {result['label']:<12} "
                  f"{result['severity']:<12} "
                  f"{result['confidence']:>9}%  "
                  f"{result['time_ms']:>6}ms  "
                  f"{true_l}  {status}")
            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\n\n  Monitoring stopped.")

    print(f"\n  Summary: {attack_count}/{min(args.rows,len(X))} "
          f"attacks detected.")


if __name__ == "__main__":
    main()
