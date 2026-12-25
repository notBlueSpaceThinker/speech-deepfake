import importlib
import sys
import types

import torch

torch.jit.script = getattr(torch.jit, "script", lambda fn: fn)
sys.modules.setdefault("openvoice.text", types.SimpleNamespace(text_to_sequence=None))
sys.modules.setdefault(
    "wavmark", types.SimpleNamespace(load_model=lambda: types.SimpleNamespace(to=lambda _: None))
)

ToneColorConverter = importlib.import_module("openvoice.api").ToneColorConverter

__all__ = ["ToneColorConverter"]
