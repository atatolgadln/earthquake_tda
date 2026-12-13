"""Check that src/recurrence_fast.py reproduces src/stage7_recurrence.py exactly (all columns)."""
import subprocess, sys
import pandas as pd
sys.path.insert(0, "src")
from recurrence_fast import features


def same(a, b):
    a = a.sort_values(["window", "catalogue", "filtration", "feature"]).reset_index(drop=True)
    b = b.sort_values(["window", "catalogue", "filtration", "feature"]).reset_index(drop=True)
    a["window"] = a.window.astype(str); b["window"] = b.window.astype(str)
    return a.shape == b.shape and (a.astype(str).values == b.astype(str).values).all()


# 1) independent real (original output already written by the stopped run)
print("indep real:", same(features(pd.read_csv("data_processed/indep_h1_classes_real.csv")), pd.read_csv("tables/stage7_features_indep_real.csv")))
# 2) pilot 90% design, real
print("pilot frac90 real:", same(features(pd.read_csv("data_processed/stage7b_h1_classes_frac90.csv")), pd.read_csv("tables/stage7_features_frac90.csv")))
# 3) independent null, realisations m0-m4 (original script run on the subset)
n = pd.read_csv("data_processed/indep_h1_classes_null.csv")
sub = n[n.window.astype(str).str.split("|").str[1].isin([f"m{i}" for i in range(5)])]
sub.to_csv("data_processed/_check_null_subset.csv")      # keep the original row labels as the index column
sub2 = pd.read_csv("data_processed/_check_null_subset.csv", index_col=0)
sub2.reset_index(drop=True).to_csv("data_processed/_check_null_subset_plain.csv", index=False)
subprocess.run(["python3", "src/stage7_recurrence.py", "data_processed/_check_null_subset_plain.csv", "_check"], check=True, stdout=subprocess.DEVNULL)
print("indep null m0-m4:", same(features(pd.read_csv("data_processed/_check_null_subset_plain.csv")), pd.read_csv("tables/stage7_features_check.csv")))
