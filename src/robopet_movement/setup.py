from glob import glob
from setuptools import find_packages, setup


package_name = 'robopet_movement'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='elijah',
    maintainer_email='elijah.chang@hotmail.com',
    description='RoboPet movement and safety nodes',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'safety_node=robopet_movement.safety_node:main',
            'gap_follow_node=robopet_movement.gap_follow_node:main',
            'fsm_node=robopet_movement.fsm_node:main',
            'pure_pursuit=robopet_movement.pure_pursuit:main',
            'gesture_test_node=robopet_movement.gesture_test_node:main',
        ],
    },
)
