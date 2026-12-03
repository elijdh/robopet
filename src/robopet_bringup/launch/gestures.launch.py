"""Hand sign node; start the camera separately."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start(context):
    value = lambda key: LaunchConfiguration(key).perform(context)
    params = {key + '_command': value(key + '_command') for key in ('palm', 'point', 'point_down', 'thumb_side')}
    params['image_topic'] = value('image_topic')
    params['loss_timeout'] = float(value('loss_timeout'))
    return [Node(package='robopet_gestures', executable='hand_sign_node', output='screen', parameters=[params])]


def generate_launch_description():
    defaults = dict(image_topic='/camera/camera/color/image_raw', loss_timeout='1.0',
                    palm_command='stop', point_command='switch_owner',
                    point_down_command='come', thumb_side_command='wiggle')
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
                             + [OpaqueFunction(function=start)])
