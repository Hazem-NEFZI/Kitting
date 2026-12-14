from ur_vision_tp.reacquisition import Visibility


def test_loss_requires_five_distinct_fresh_frames_for_recovery():
    m=Visibility()
    for i in range(5):m.update(i*.03,i,True)
    assert m.state=='TRACKING'
    assert m.update(.15,5,False)=='LOST'
    for i in range(6,10):assert m.update(i*.03,i,True)=='LOST'
    assert m.update(.3,10,True)=='TRACKING'
    assert m.losses==1 and m.recoveries==1
    assert m.update(.45,None,False)=='LOST'


def test_duplicate_frames_do_not_count_as_reacquisition():
    m=Visibility()
    for i in range(20):m.update(i*.01,1,True)
    assert m.state!='TRACKING'
