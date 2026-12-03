"""FSM, gap follow and safety nodes (plus pure pursuit if follow_controller:=pursuit); start the car hardware separately."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start(context):
    value = lambda key: LaunchConfiguration(key).perform(context)
    trim = {'steering_trim_deg': float(value('steering_trim_deg'))}
    follow = 'pursuit' if value('follow_controller') == 'pursuit' else 'gap'
    nodes = [
        Node(package='robopet_movement', executable='fsm_node', output='screen',
             parameters=[{'wiggle_steer_deg': float(value('wiggle_steer_deg'))}]),
        Node(package='robopet_movement', executable='gap_follow_node', output='screen', parameters=[trim],
             remappings=[('/scan', value('scan_topic'))]),
        Node(package='robopet_movement', executable='safety_node', output='screen',
             parameters=[trim, {'follow_source': follow}],
             remappings=[('drive', value('drive_topic')), ('scan', value('scan_topic')),
                         ('odom', value('odom_topic'))]),
    ]
    if follow == 'pursuit':
        nodes.append(Node(package='robopet_movement', executable='pure_pursuit', output='screen', parameters=[trim]))
    return nodes


def generate_launch_description():
    defaults = dict(drive_topic='/drive', scan_topic='/scan', odom_topic='/odom',
                    wiggle_steer_deg='15.0', steering_trim_deg='7.0', follow_controller='gap')
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
                             + [OpaqueFunction(function=start)])
