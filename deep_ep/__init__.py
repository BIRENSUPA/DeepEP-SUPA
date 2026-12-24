import re

import torch
import torch_supa

# Written by setup.py at build time (one per torch_supa of the build matrix)
from .version import __version__


def _check_torch_supa_compat():
    # deep_ep and torch_supa are both built against one torch ABI; both versions
    # embed it as the 4th numeric component (torch major*10000 + minor*100 + patch,
    # e.g. 2.0.0.20600+br2xx <-> 1.0.0.20600+br2xx). A mismatched pair either fails
    # to import (undefined symbols) or silently misbehaves at runtime.
    def _torch_abi(version):
        m = re.search(r"(\d+)\.(\d+)\.(\d+)\.(\d+)", version)
        return m.group(4) if m else None

    deep_ep_abi = _torch_abi(__version__)
    supa_abi = _torch_abi(torch_supa.__version__)
    if deep_ep_abi is not None and supa_abi is not None and deep_ep_abi != supa_abi:
        raise ImportError(
            f"deep_ep {__version__} was built against torch ABI {deep_ep_abi}, but the "
            f"installed torch_supa {torch_supa.__version__} is ABI {supa_abi}. "
            f"Install a matching torch_supa (e.g. pip install "
            f"'torch_supa==1.0.0.{deep_ep_abi}+br2xx') and reinstall deep_ep."
        )


_check_torch_supa_compat()

from .utils import EventOverlap
from .buffer import Buffer

# noinspection PyUnresolvedReferences
from deep_ep_cpp import Config, topk_idx_t
