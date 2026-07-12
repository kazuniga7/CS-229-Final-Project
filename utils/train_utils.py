def print_summary(results, modes=("pad", "downsample", "manual"), suffixes=("img", "kin")):
    print("\n=== Summary ===")
    print(f"{'Variant':<25} {'Val Acc':>8} {'Val F1':>8} {'Test Acc':>9} {'Test F1':>8}")
    for mode in modes:
        for suffix in suffixes:
            k = f"{mode}_{suffix}"
            va, vf = results[f"{k}_val"]
            ta, tf = results[f"{k}_test"]
            print(f"{k:<25} {va:>8.3f} {vf:>8.3f} {ta:>9.3f} {tf:>8.3f}")
