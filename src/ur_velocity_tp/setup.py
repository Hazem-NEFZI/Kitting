from glob import glob
from setuptools import setup

setup(
    name='ur_velocity_tp', version='0.1.0', packages=['ur_velocity_tp'],
    data_files=[('share/ament_index/resource_index/packages', ['resource/ur_velocity_tp']),
                ('share/ur_velocity_tp', ['package.xml', 'README.md']),
                ('share/ur_velocity_tp/launch', glob('launch/*.launch.py'))],
    install_requires=['setuptools', 'numpy'], tests_require=['pytest'], zip_safe=True,
    maintainer='Robotics TP', maintainer_email='student@example.com',
    description='Velocity feedback for a real UR3e without MoveIt', license='Apache-2.0',
    entry_points={'console_scripts': ['servo = ur_velocity_tp.cli:main']},
)
