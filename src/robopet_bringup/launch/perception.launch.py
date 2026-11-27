"""Face, body and owner nodes; start the camera separately (or camera:=true)."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def start(context):
    value = lambda key: LaunchConfiguration(key).perform(context)
    face_dir = value('face_dir') or get_package_share_directory('robopet_perception')
    actions = []
    if value('camera').lower() == 'true':
        rs = os.path.join(get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(rs),
            # profile names differ between realsense2_camera versions, so both are set
            launch_arguments={'align_depth.enable': 'true',
                              'rgb_camera.color_profile': value('camera_profile'),
                              'rgb_camera.profile': value('camera_profile'),
                              # depth is aligned (resized) to the colour image, so it can stay smaller
                              'depth_module.depth_profile': value('depth_profile'),
                              'depth_module.profile': value('depth_profile')}.items()))
    actions += [
        Node(package='robopet_perception', executable='face_node', output='screen',
             parameters=[{'face_dir': face_dir}]),
        Node(package='robopet_perception', executable='body_node', output='screen',
             parameters=[{'yolo_path': os.path.join(face_dir, 'models', 'yolov8n.onnx'),
                          'show_window': value('show_window').lower() == 'true'}]),
        Node(package='robopet_perception', executable='owner_node', output='screen',
             parameters=[{'owner_name': value('owner_name')}]),
    ]
    return actions


def generate_launch_description():
    # face_dir: folder holding models/; empty = the models installed with robopet_perception
    defaults = dict(face_dir='', owner_name='elijah,jerry',
                    camera='false', camera_profile='1280x720x15', depth_profile='640x480x15',
                    show_window='false')
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
                             + [OpaqueFunction(function=start)])
