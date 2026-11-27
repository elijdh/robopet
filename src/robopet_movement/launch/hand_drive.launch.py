"""Gesture and movement nodes; start hardware and camera separately."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def start(context):
    value = lambda key: LaunchConfiguration(key).perform(context)
    actions = []
    gestures = {key + '_command': value(key + '_command') for key in ('palm','point','point_down','thumb_side')}
    gestures['image_topic'] = value('image_topic')
    gestures['loss_timeout'] = float(value('loss_timeout'))
    actions += [
        Node(package='robopet_gestures', executable='hand_sign_node', output='screen', parameters=[gestures]),
        Node(package='robopet_movement', executable='fsm_node', output='screen',
             parameters=[{'spin_speed': float(value('spin_speed'))}]),
        Node(package='robopet_movement', executable='pure_pursuit', output='screen',
             parameters=[{'steering_trim_deg': float(value('steering_trim_deg'))}]),
        Node(package='robopet_movement', executable='gap_follow_node', output='screen',
             parameters=[{'steering_trim_deg': float(value('steering_trim_deg'))}],
             remappings=[('/scan', value('scan_topic'))]),
        Node(package='robopet_movement', executable='safety_node', output='screen',
             parameters=[{'steering_trim_deg': float(value('steering_trim_deg'))}],
             remappings=[('drive', value('drive_topic')), ('scan', value('scan_topic')),
                         ('odom', value('odom_topic'))]),
    ]
    return actions

def generate_launch_description():
    defaults = dict(image_topic='/camera/camera/color/image_raw', drive_topic='/drive',
                    scan_topic='/scan', odom_topic='/odom', spin_speed='0.8',
                    steering_trim_deg='0.0', loss_timeout='1.0', palm_command='stop',
                    point_command='switch_owner', point_down_command='come', thumb_side_command='spin')
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k,v in defaults.items()]
                             + [OpaqueFunction(function=start)])
