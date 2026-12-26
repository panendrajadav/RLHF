import json
from unittest.mock import patch

import pytest

from evaluation.rollback_orchestrator import RollbackOrchestrator


def test_invalid_state_survives_restart(tmp_path):
    path = tmp_path / RollbackOrchestrator.STATE_FILENAME
    path.write_bytes(b'{"active_model_id":"v2",')
    before = path.read_bytes()
    with pytest.raises(json.JSONDecodeError):
        RollbackOrchestrator(tmp_path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("operation", ["register", "promote", "rollback"])
def test_failed_replace_does_not_publish_state(tmp_path, operation):
    manager = RollbackOrchestrator(tmp_path)
    manager.register_golden_anchor("stable", "stable.ckpt")
    manager.promote_candidate("current", "current.ckpt")
    before = manager.state.to_dict()
    with patch("evaluation.rollback_orchestrator.os.replace", side_effect=OSError("disk error")):
        with pytest.raises(OSError, match="disk error"):
            if operation == "register":
                manager.register_golden_anchor("next", "next.ckpt")
            elif operation == "promote":
                manager.promote_candidate("next", "next.ckpt")
            else:
                manager.rollback_to_anchor()
    assert manager.state.to_dict() == before
    assert RollbackOrchestrator(tmp_path).state.to_dict() == before
