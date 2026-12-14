#!/usr/bin/env python3
"""Read-only checkout/environment checks. No rclpy.init or hardware requests."""
import argparse
import importlib
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
PINS={
    'Universal_Robots_ROS2_Driver':'9091458e6990b4e6954ebc94c1bbd18a00c24cd9',
    'Universal_Robots_ROS2_Description':'4925c3edbfc1397cf76a4dbf2dab44a797ddd6a7',
}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--static',action='store_true',help='Check checkout/data only; ROS imports are skipped')
    args=parser.parse_args(argv);failures=[]
    def report(ok,label,detail=''):
        print(('PASS' if ok else 'FAIL')+'  '+label+(': '+detail if detail else ''))
        if not ok:failures.append(label)
    report(sys.version_info>=(3,10),'Python 3.10+',sys.version.split()[0])
    for folder,pin in PINS.items():
        path=ROOT/'src'/folder
        if not (path/'.git').exists():
            report(False,folder,'run git submodule update --init --recursive');continue
        result=subprocess.run(['git','-C',str(path),'rev-parse','HEAD'],capture_output=True,text=True)
        report(result.returncode==0 and result.stdout.strip()==pin,folder,pin[:12])
    driver=ROOT/'src/Universal_Robots_ROS2_Driver';patch=ROOT/'vendor_patches/ur_driver_humble.patch'
    command=['git','-C',str(driver),'apply']
    applied=subprocess.run(command+['--reverse','--check',str(patch)],capture_output=True).returncode==0
    applicable=applied or subprocess.run(command+['--check',str(patch)],capture_output=True).returncode==0
    report(applicable,'Preserved MoveIt patch','already applied' if applied else 'apply with tools/apply_vendor_patches.py')
    sys.path.insert(0,str(ROOT/'src/ur_vision_tp'))
    try:
        from ur_vision_tp.active_calibration import active_candidate
        candidate=active_candidate(ROOT)
        report(candidate.is_file(),'Selected hand-eye candidate',str(candidate.relative_to(ROOT)))
    except (ValueError,OSError,KeyError) as error:report(False,'Selected hand-eye candidate',str(error))
    for path in ('tp_data/ur3e_calibration.yaml','tp_data/vision/lying_bottle/teaching.json',
                 'tp_data/vision/lying_bottle/capward_clearance_validation.json'):
        report((ROOT/path).is_file(),path)
    if not args.static:
        for module in ('rclpy','cv_bridge','numpy','scipy','yaml','ament_index_python'):
            try:importlib.import_module(module);report(True,module)
            except Exception as error:report(False,module,str(error))
        try:
            cv=importlib.import_module('cv2')
            report(hasattr(cv,'aruco'),'OpenCV ArUco',cv.__version__)
        except Exception as error:report(False,'OpenCV ArUco',str(error))
    if ROOT!=Path.home()/'ros2_tp_ws':
        print('NOTE  This checkout is outside ~/ros2_tp_ws; review runtime default paths before launching.')
    print('NOTE  Raw recordings are separate; historical paths/approvals do not authorize a new physical session.')
    print('No ROS nodes, network connections, arm commands or gripper commands were started.')
    return 1 if failures else 0


if __name__=='__main__':raise SystemExit(main())
