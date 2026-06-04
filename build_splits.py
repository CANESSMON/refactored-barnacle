"""
Phase 3 — Data Split
=====================
Create fixed, reproducible train / validation / test splits by PMID.
Splits are stored once and reused across every training run.
"""
import random
import config
import utils


def run(seed: int = None):
    """
    Create and persist train/val/test splits.

    Args:
        seed: Random seed for reproducibility.  Defaults to config.RANDOM_SEED.
    """
    if seed is None:
        seed = config.RANDOM_SEED

    coll = utils.get_training_collection()

    # ── Gather all unique PMIDs ──────────────────────────────────────────
    print("Fetching all PMIDs from mesh_training_data...")
    all_pmids = coll.distinct("pmid")
    print(f"Total unique PMIDs: {len(all_pmids):,}")

    # ── Shuffle deterministically ────────────────────────────────────────
    random.seed(seed)
    random.shuffle(all_pmids)

    n = len(all_pmids)
    train_end = int(n * config.TRAIN_RATIO)
    val_end = train_end + int(n * config.VAL_RATIO)

    train_pmids = all_pmids[:train_end]
    val_pmids = all_pmids[train_end:val_end]
    test_pmids = all_pmids[val_end:]

    splits = {
        "seed": seed,
        "total": n,
        "train": train_pmids,
        "validation": val_pmids,
        "test": test_pmids,
    }

    utils.save_json(splits, config.SPLITS_PATH)

    print(f"\n[OK] Splits saved to {config.SPLITS_PATH}")
    print(f"  Train:      {len(train_pmids):>8,}  ({100*len(train_pmids)/n:.1f}%)")
    print(f"  Validation: {len(val_pmids):>8,}  ({100*len(val_pmids)/n:.1f}%)")
    print(f"  Test:       {len(test_pmids):>8,}  ({100*len(test_pmids)/n:.1f}%)")

    return splits


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create train/val/test splits")
    parser.add_argument("--seed", type=int, default=None,
                        help=f"Random seed (default: {config.RANDOM_SEED})")
    args = parser.parse_args()
    run(seed=args.seed)
