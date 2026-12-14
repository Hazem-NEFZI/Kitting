#!/usr/bin/env python3
"""Apply the preserved lab driver patch. No ROS or hardware interaction."""
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
EXPECTED='9091458e6990b4e6954ebc94c1bbd18a00c24cd9'


def main():
    driver=ROOT/'src/Universal_Robots_ROS2_Driver'
    patch=ROOT/'vendor_patches/ur_driver_humble.patch'
    if not (driver/'.git').exists():
        raise SystemExit('Initialize submodules first: git submodule update --init --recursive')
    actual=subprocess.check_output(['git','-C',str(driver),'rev-parse','HEAD'],text=True).strip()
    if actual!=EXPECTED:raise SystemExit('Unexpected driver revision; review the vendor patch before applying')
    command=['git','-C',str(driver),'apply']
    if subprocess.run(command+['--reverse','--check',str(patch)],capture_output=True).returncode==0:
        print('Lab driver patch already applied.');return
    result=subprocess.run(command+['--check',str(patch)],capture_output=True,text=True)
    if result.returncode:
        raise SystemExit('Vendor patch conflicts; existing files were not changed.\n'+result.stderr)
    subprocess.run(command+[str(patch)],check=True)
    print('Applied preserved lab MoveIt parameters/configuration. No ROS requests sent.')


if __name__=='__main__':main()
