from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import Config
from data_utils import duplicate_report, extract_xy_id, load_train_test_dataframe


def main():
    cfg = Config()
    out_dir = cfg.output_path() / "dataset_report"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_train_test_dataframe(cfg)
    X_train, y_train, train_ids = extract_xy_id(train_df, cfg, has_label=True)
    X_test, test_ids = extract_xy_id(test_df, cfg, has_label=False)

    report = {
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "label_distribution": pd.Series(y_train).value_counts().sort_index().to_dict(),
        "duplicate_report": duplicate_report(X_train, y_train),
    }

    with open(out_dir / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("Dataset report:")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()