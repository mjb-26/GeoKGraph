"""Backward-compatible wrapper. Prefer: python3 scripts/run_autoschemakg.py --domain D2"""
from scripts.run_autoschemakg import main

if __name__ == "__main__":
    import sys
    if "--domain" not in sys.argv:
        sys.argv.extend(["--domain", "D2"])
    main()
