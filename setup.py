from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'apriltag_detection'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ksubramanian',
    maintainer_email='ksubramanian@d3embedded.com',
    description='AprilTag detection and TF broadcasting for robot arm applications',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'apriltag_tf_publisher = apriltag_detection.apriltag_base_pose:main',
            'tag_gui = apriltag_detection.tag_gui:main',
        ],
    },
)
