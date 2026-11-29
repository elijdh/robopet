"""Everything: perception (face, body, owner), hand signs and movement."""
import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Arguments given on the command line (e.g. owner_name:=..., wiggle_steer_deg:=...)
    # reach every included file.
    launch_dir = os.path.join(get_package_share_directory('robopet_bringup'), 'launch')
    include = lambda name: IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(launch_dir, name)))
    return LaunchDescription([include('perception.launch.py'),
                              include('gestures.launch.py'),
                              include('movement.launch.py')])
