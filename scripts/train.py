#!/usr/bin/env python3
"""
ids-train  — train all models on InSDN dataset and save to disk.

Usage:
    ids-train --data data/InSDN.csv --output models/
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ids.preprocessing import Preprocessor
from ids.models import ModelTrainer
from ids.core import PrivacyPreservingIDS


def main():
    parser = argparse.ArgumentParser(
        description="Train Privacy-Preserving IDS models")
    parser.add_argument("--data",    required=True,
                        help="Path to InSDN CSV file")
    parser.add_argument("--output",  default="models/",
                        help="Directory to save trained models (default: models/)")
    parser.add_argument("--n-pca",   type=int, default=30,
                        help="PCA components for DNN input (default: 30)")
    parser.add_argument("--dt-depth",type=int, default=6,
                        help="Max DT depth for HE-friendly tree (default: 6)")
    parser.add_argument("--epochs",  type=int, default=150,
                        help="DNN training epochs (default: 150)")
    args = parser.parse_args()

    print("\n Privacy-Preserving IDS — Training Pipeline")
    print("=" * 50)

    # Step 1: Preprocess
    print("\n[1/3] Preprocessing...")
    prep = Preprocessor()
    df   = prep.load_and_clean(args.data)
    (X_train_sc, X_test_sc,
     X_train_pca, X_test_pca,
     y_train, y_test) = prep.fit_transform(df, n_pca=args.n_pca)

    # Step 2: Train models
    print("\n[2/3] Training models...")
    trainer = ModelTrainer(prep.num_classes, prep.num_features, args.n_pca)
    trainer.train_all(X_train_sc, X_test_sc,
                      X_train_pca, X_test_pca,
                      y_train, y_test)

    # Step 3: Save
    print(f"\n[3/3] Saving to {args.output}...")
    ids = PrivacyPreservingIDS(prep, trainer, he=None)
    ids.save(args.output)

    print("\n Training complete! Run predictions with:")
    print(f"   ids-predict --models {args.output} --sample <csv_file>")


if __name__ == "__main__":
    main()
