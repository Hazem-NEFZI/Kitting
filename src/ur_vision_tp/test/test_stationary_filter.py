import numpy as np
from ur_vision_tp.stationary_filter import StationaryCorners


CORNERS=np.array([[100.,100.],[200.,100.],[200.,200.],[100.,200.]])


def test_waits_for_nine_distinct_fresh_frames():
    f=StationaryCorners()
    for i in range(8):
        assert f.update(1_000_000_000+i*50_000_000,CORNERS) is None
    assert f.update(1_350_000_000,CORNERS) is None
    r=f.update(1_400_000_000,CORNERS)
    assert r['inlier_count']==9
    assert np.allclose(r['corners_px'],CORNERS)


def test_transient_corner_outliers_removed_without_changing_true_corners():
    f=StationaryCorners()
    for i in range(9):
        c=CORNERS.copy()
        if i in (0,3,5):c[0]+=[2.,-2.]
        r=f.update(1_000_000_000+i*50_000_000,c)
    assert r['rejected_corner_frames']==3
    assert np.allclose(r['corners_px'],CORNERS)


def test_persistent_real_displacement_is_preserved_not_snapped_to_old_view():
    f=StationaryCorners()
    for i in range(9):f.update(1_000_000_000+i*50_000_000,CORNERS)
    for i in range(9,18):r=f.update(1_000_000_000+i*50_000_000,CORNERS+[10,0])
    assert np.allclose(r['corners_px'],CORNERS+[10,0])


def test_gap_discards_stale_window():
    f=StationaryCorners()
    for i in range(9):f.update(1_000_000_000+i*50_000_000,CORNERS)
    assert f.update(2_000_000_000,CORNERS) is None
    assert len(f.samples)==1
