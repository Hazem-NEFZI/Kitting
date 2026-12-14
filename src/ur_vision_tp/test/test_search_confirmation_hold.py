"""A valid two-target sighting stops further sweep moves while poses confirm."""
import pytest
from ur_vision_tp.search_policy import ConfirmationHold


def test_both_metric_detections_latch_hold_until_ready():
    hold=ConfirmationHold()
    assert hold.update(False,False,{},0)=='SEARCH'
    assert hold.update(True,True,{},1)=='CONFIRMING'
    assert hold.update(False,False,{},3)=='CONFIRMING'
    assert hold.update(False,False,{'marker':{},'bottle':{}},4)=='READY'


def test_remembered_marker_and_new_bottle_stop_sweep():
    assert ConfirmationHold().update(False,True,{'marker':{}},1)=='CONFIRMING'


def test_single_target_never_authorizes_handoff():
    hold=ConfirmationHold()
    assert hold.update(True,False,{},1)=='SEARCH'
    assert hold.update(False,True,{},2)=='SEARCH'


def test_failed_confirmation_stops_instead_of_resuming_sweep():
    hold=ConfirmationHold();hold.update(True,True,{},1)
    with pytest.raises(RuntimeError,match='No pick/place authorized'):
        hold.update(False,False,{},9)
