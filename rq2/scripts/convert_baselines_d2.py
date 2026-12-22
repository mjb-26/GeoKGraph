"""Backward-compatible wrapper. Prefer: python3 scripts/convert_baselines.py --domain D2"""
from scripts.convert_baselines import main

if __name__ == "__main__":
    import sys
    if "--domain" not in sys.argv:
        sys.argv.extend(["--domain", "D2"])
    main()
