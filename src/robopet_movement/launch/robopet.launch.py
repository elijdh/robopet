"""Everything: perception (face, body, owner) plus gestures and movement (hand_drive)."""
import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Arguments given on the command line (e.g. owner_name:=..., spin_speed:=...)
    # reach both included files.
    include = lambda pkg, name: IncludeLaunchDescription(PythonLaunchDescriptionSource(
        os.path.join(get_package_share_directory(pkg), 'launch', name)))
    return LaunchDescription([
        include('robopet_face', 'perception.launch.py'),
        include('robopet_movement', 'hand_drive.launch.py'),
    ])
