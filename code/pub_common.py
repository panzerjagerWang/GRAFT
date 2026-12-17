"""Class list of the experiment on public data sets, and the patch that makes the unchanged training, augmentation and bank code
use it.  Importing this module changes nothing; call patch()."""
CLASSES = ['holothurian', 'echinus', 'scallop', 'starfish']


def patch():
    import aug_methods
    import build_bank
    import evaluate
    import train
    for m in (train, evaluate, build_bank, aug_methods):
        m.TAXA = list(CLASSES)
    aug_methods.NAMED = [0, 1, 2, 3]
    aug_methods.PELAGIC = set()
