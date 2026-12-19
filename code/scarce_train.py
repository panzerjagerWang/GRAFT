"""train.py for the second public setting (DUO with a scarce class, J-EDI archive; same arguments as train.py).  The detector
keeps the classes of the paper; only the taxa that DUO annotates and the archive holds are pasted."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aug_methods  # noqa: E402

aug_methods.NAMED = [aug_methods.TAXA.index(t) for t in ('seastar', 'urchin', 'cucumber')]
import train  # noqa: E402

if __name__ == '__main__':
    train.main()
