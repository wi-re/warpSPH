"""A complete original-case checkpoint cannot silently change numerical paths."""
import pytest
from scripts.acsph_reference.run_matched_execution import validate_restart_execution


def test_legacy_checkpoint_keeps_its_warp_absolute_arithmetic():
    saved=dict(experiments={})
    validate_restart_execution(saved,'warp','absolute','source')
    with pytest.raises(ValueError,match='backend differs'):
        validate_restart_execution(saved,'native','absolute','source')


def test_native_checkpoint_preserves_its_position_and_pair_arithmetic():
    saved=dict(executionBackend='native',experiments=dict(
        positionForm='incremental',pairDistance='stable-periodic'))
    validate_restart_execution(saved,'native','incremental','stable-periodic')
    for backend,form,distance,reason in [
        ('warp','incremental','stable-periodic','backend differs'),
        ('native','absolute','stable-periodic','positionForm'),
        ('native','incremental','source','pairDistance'),
    ]:
        with pytest.raises(ValueError,match=reason):
            validate_restart_execution(saved,backend,form,distance)


def test_fresh_original_initial_fields_can_select_either_backend():
    for backend in ['warp','native']:
        validate_restart_execution(None,backend,'incremental','stable-periodic')
