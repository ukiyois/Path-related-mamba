"""Checkpoint, optimizer and result handling for the current experiment protocol."""
from __future__ import annotations

import copy
import json
import os
import pickle
import random
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

from ssm_utils import decay_groups

PROTOCOL = 2


class _LegacyBitGenerator:
    """Read NumPy 2 generator pickles on NumPy 1 without discarding their state."""
    def __init__(self, name):
        cls = getattr(np.random, name) if isinstance(name, str) else name
        self.generator = cls()

    def __setstate__(self, state):
        self.generator.state = state[0] if isinstance(state, tuple) else state


def _bit_generator(name="MT19937"):
    return _LegacyBitGenerator(name)


def _generator(value="MT19937", bit_generator_ctor=_bit_generator):
    bit = value if isinstance(value, _LegacyBitGenerator) else bit_generator_ctor(value)
    return np.random.Generator(bit.generator)


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "numpy.random._pickle" and name == "__bit_generator_ctor":
            return _bit_generator
        if module == "numpy.random._pickle" and name == "__generator_ctor":
            return _generator
        return super().find_class(module, name)


def load_checkpoint(path, device="cpu"):
    """Load project checkpoints, including archived NumPy generator objects."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except ValueError as error:
        if "BitGenerator" not in str(error):
            raise
        compat = types.ModuleType("checkpoint_pickle")
        compat.Unpickler = _CheckpointUnpickler
        compat.load, compat.loads = pickle.load, pickle.loads
        return torch.load(path, map_location=device, weights_only=False, pickle_module=compat)


def model_state(checkpoint):
    return checkpoint.get("net", checkpoint)


def legacy_checkpoint(checkpoint):
    return checkpoint.get("protocol", 1) < PROTOCOL


def load_model_state(model, state):
    """Preserve historical ConvMix and checkpoint-wrapper parameter paths."""
    expected = model.state_dict()
    output = {}
    wrapped = any(key.startswith("body.seq.") for key in expected)
    for key, value in state.items():
        key = key.replace("body.seq.", "body.", 1)
        if wrapped and key.startswith("body."):
            key = "body.seq." + key[5:]
        conv_key = key.replace(".mix.0.", ".mix.dw.").replace(".mix.2.", ".mix.pw.")
        output[conv_key if conv_key in expected else key] = value
    return model.load_state_dict(output, strict=True)


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def capture_rng(generator=None):
    state = dict(python=random.getstate(), torch=torch.get_rng_state())
    alg, keys, pos, gaussian, cached = np.random.get_state()
    state["numpy"] = (alg, keys.tolist(), pos, gaussian, cached)
    if generator is not None:
        state["generator"] = copy.deepcopy(generator.bit_generator.state)
    if torch.cuda.is_initialized():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state, generator=None):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    alg, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((alg, np.asarray(keys, np.uint32), pos, gaussian, cached))
    if "generator" in state:
        saved = state["generator"]
        if generator is None:
            generator = np.random.Generator(getattr(np.random, saved["bit_generator"])())
        generator.bit_generator.state = saved
    if "cuda" in state and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    return generator


def configuration(args):
    values = vars(args) if hasattr(args, "__dict__") else args
    ignored = {"out", "workers", "n_test", "ckpt", "device"}
    return json.loads(json.dumps({k: v for k, v in values.items() if k not in ignored}, default=str))


def prepare_run(out, name, args):
    """Check identity before writing or spending compute in an existing run."""
    out = Path(out)
    config = configuration(args)
    for suffix in (".pt", ".ckpt", ".jsonl"):
        path = out / (name + suffix)
        if not path.exists():
            continue
        if suffix != ".jsonl":
            stored = load_checkpoint(path)
        else:
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            if not lines:
                continue
            stored = json.loads(lines[-1])
        if legacy_checkpoint(stored) or stored.get("config") != config:
            raise ValueError(f"{path} belongs to another experiment protocol/configuration. "
                             "Use a separate output directory for the current plain-convolution models.")
    out.mkdir(parents=True, exist_ok=True)


def save_checkpoint(path, model, optimizer=None, scheduler=None, *, it=0, rng=None, args=None, **extra):
    value = dict(protocol=PROTOCOL, config=configuration(args or {}), net=model.state_dict(),
                 it=it, random_state=capture_rng(rng), **extra)
    if optimizer is not None:
        value["opt"] = optimizer.state_dict()
    if scheduler is not None:
        value["sched"] = scheduler.state_dict()
    atomic_save(value, path)


def resume_checkpoint(path, model, optimizer, scheduler, args, rng=None):
    if not Path(path).exists():
        return 0, rng, {}
    value = load_checkpoint(path)
    if legacy_checkpoint(value) or value.get("config") != configuration(args):
        raise ValueError(f"Incompatible training checkpoint {path}")
    load_model_state(model, value["net"])
    optimizer.load_state_dict(value["opt"])
    scheduler.load_state_dict(value["sched"])
    rng = restore_rng(value["random_state"], rng)
    return value["it"], rng, value


def adamw(model, lr, weight_decay):
    return torch.optim.AdamW(decay_groups(model, weight_decay), lr=lr)


def write_result(path, result, args):
    result = dict(result, protocol=PROTOCOL, config=configuration(args))
    path = Path(path)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result) + "\n")
