"""Entry point for PatchTST with temporal positional encoding.

Runs the original run_longExp.py unchanged (same arguments, seeding and
train/test protocol), after registering the "PatchTemporal" model with the
original experiment class. Nothing on disk outside temporal_pe/ is modified;
the registration only exists inside this Python process.

Run from the PatchTST_supervised folder:
    python temporal_pe/run_temporal.py --model PatchTemporal ...same args as run_longExp.py...
"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # PatchTST_supervised/
sys.path.insert(0, ROOT)

from exp.exp_main import Exp_Main                                     # noqa: E402
from temporal_pe import model as patch_temporal                       # noqa: E402

_original_build_model = Exp_Main._build_model


def _build_model(self):
    if self.args.model == 'PatchTemporal':
        return patch_temporal.Model(self.args).float()
    return _original_build_model(self)


Exp_Main._build_model = _build_model

if __name__ == '__main__':
    runpy.run_path(os.path.join(ROOT, 'run_longExp.py'), run_name='__main__')
