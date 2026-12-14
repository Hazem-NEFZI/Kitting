from glob import glob
from setuptools import setup

setup(
    name='ur_vision_tp', version='0.1.0', packages=['ur_vision_tp'],
    package_data={'ur_vision_tp':['web/*.html','web/*.css','web/*.js']},
    data_files=[('share/ament_index/resource_index/packages', ['resource/ur_vision_tp']),
                ('share/ur_vision_tp', ['package.xml', 'README.md']),
                ('share/ur_vision_tp/launch', glob('launch/*.launch.py')),
                ('share/ur_vision_tp/config', glob('config/*.json'))],
    install_requires=['setuptools', 'numpy'], tests_require=['pytest'], zip_safe=True,
    maintainer='Robotics Project', maintainer_email='student@example.com',
    description='RGB vision, hand-eye calibration and explicitly confirmed visual feedback', license='Apache-2.0',
    entry_points={'console_scripts': ['vision = ur_vision_tp.cli:main',
                                     'kitting = ur_vision_tp.kitting:main',
                                     'lying-bottle = ur_vision_tp.lying_bottle:main',
                                     'lying-plan = ur_vision_tp.lying_plan:main',
                                     'lying-hover = ur_vision_tp.lying_hover:main',
                                     'lying-teach = ur_vision_tp.lying_teach:main',
                                     'kitting-trials = ur_vision_tp.kitting_trials:main',
                                     'kitting-search = ur_vision_tp.kitting_search:main',
                                     'kitting-web = ur_vision_tp.dashboard:main']},
)
