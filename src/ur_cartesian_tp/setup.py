from setuptools import setup
from glob import glob

setup(
    name='ur_cartesian_tp', version='0.1.0',
    packages=['ur_cartesian_tp'],
    data_files=[('share/ament_index/resource_index/packages', ['resource/ur_cartesian_tp']),
                ('share/ur_cartesian_tp', ['package.xml', 'README.md', 'INSPECTION.md', 'CHECKUP.md']),
                ('share/ur_cartesian_tp/launch', glob('launch/*.py')),
                ('share/ur_cartesian_tp/config', glob('config/*.yaml'))],
    install_requires=['setuptools'], tests_require=['pytest'], zip_safe=True,
    maintainer='Robotics TP', maintainer_email='student@example.com',
    description='Measured Cartesian teaching and reviewed MoveIt planning for UR arms',
    license='Apache-2.0',
    entry_points={'console_scripts': ['cartesian = ur_cartesian_tp.cli:main']},
)
