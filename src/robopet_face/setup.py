from glob import glob
from setuptools import find_packages, setup

package_name = 'robopet_face'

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
    description='RoboPet face recognition',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            "face_node=robopet_face.face_node:main",
            "body_node=robopet_face.body_node:main",
            "owner_node=robopet_face.owner_node:main"
        ],
    },
)
