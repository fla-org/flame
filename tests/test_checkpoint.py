# -*- coding: utf-8 -*-
"""
Tests for flame.components.checkpoint — specifically, that
`TrainState.best_val_loss` survives a state_dict round-trip and that
loading an older checkpoint without that key doesn't crash and falls
back to the dataclass default (float('inf')).
"""
from __future__ import annotations

import pytest

from flame.components.checkpoint import TrainState


def test_best_val_loss_round_trip():
    """Save then load best_val_loss; the value must be preserved exactly."""
    ts = TrainState(best_val_loss=0.42)
    state = ts.state_dict()
    ts2 = TrainState()
    ts2.load_state_dict(state)
    assert ts2.best_val_loss == pytest.approx(0.42)


def test_best_val_loss_defaults_when_absent():
    """Checkpoints saved before this field existed won't have the key.
    load_state_dict must not crash and must fall back to the default."""
    ts = TrainState(best_val_loss=0.9)
    state = ts.state_dict()
    del state["best_val_loss"]  # simulate an old checkpoint
    ts2 = TrainState()
    ts2.load_state_dict(state)
    assert ts2.best_val_loss == float("inf")