"""build_bank.py with the four classes of the public data sets (same arguments as build_bank.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pub_common  # noqa: E402

pub_common.patch()
import build_bank  # noqa: E402

if __name__ == '__main__':
    build_bank.main()
