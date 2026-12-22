"""Backward-compatible wrapper. Prefer: python3 scripts/run_ontogen.py --domain D2"""
from scripts.run_ontogen import main

if __name__ == "__main__":
    import sys
    if "--domain" not in sys.argv:
        sys.argv.extend(["--domain", "D2"])
    main()
