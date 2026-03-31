#!/usr/bin/env python3
"""
ids-predict — run IDS on a single sample or batch CSV.

Usage:
    ids-predict --models models/ --sample sample.csv
    ids-predict --models models/ --batch traffic.csv --encrypt
"""
import argparse, sys, os
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ids.core import PrivacyPreservingIDS
from ids.encryption import PaillierHE


def main():
    parser = argparse.ArgumentParser(
        description="Run Privacy-Preserving IDS predictions")
    parser.add_argument("--models",  required=True,
                        help="Path to saved models directory")
    parser.add_argument("--sample",  default=None,
                        help="Single-row CSV file to classify")
    parser.add_argument("--batch",   default=None,
                        help="Multi-row CSV file for batch classification")
    parser.add_argument("--encrypt", action="store_true",
                        help="Run under Paillier HE encryption")
    parser.add_argument("--top",     type=int, default=None,
                        help="Only predict first N rows of batch")
    args = parser.parse_args()

    print("\n Privacy-Preserving IDS — Prediction")
    print("=" * 50)

    # Load HE keys if encrypting
    he = PaillierHE() if args.encrypt else None

    # Load IDS
    from ids.preprocessing import Preprocessor
    from ids.models import ModelTrainer
    prep    = Preprocessor.load(args.models)
    trainer = ModelTrainer.load(args.models,
                                 num_classes=prep.num_classes,
                                 num_features=prep.num_features or 100)
    ids = PrivacyPreservingIDS(prep, trainer, he)

    # Single sample
    if args.sample:
        print(f"\n Classifying: {args.sample}")
        df  = pd.read_csv(args.sample)
        row = df.iloc[0].values
        ids.predict(row, use_encryption=args.encrypt)

    # Batch
    elif args.batch:
        print(f"\n Batch classifying: {args.batch}")
        df = pd.read_csv(args.batch)
        # Drop label column if present
        if df.columns[-1].lower() in ['label','class','attack']:
            df = df.iloc[:, :-1]
        X = df.values
        if args.top:
            X = X[:args.top]
        ids.predict_batch(X, use_encryption=args.encrypt)

    else:
        print("  Provide --sample or --batch. See --help.")
        sys.exit(1)


if __name__ == "__main__":
    main()
