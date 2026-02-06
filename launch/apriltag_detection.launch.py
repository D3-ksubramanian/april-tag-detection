from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'cal_file',
            default_value='~/calib_output/cam_data.yml',
            description='Path to camera calibration file',
        ),
        DeclareLaunchArgument(
            'hand_eye_file',
            default_value='~/calib_output/hand_eye_calibration_apriltag_20260202_161925.yml',
            description='Path to hand-eye calibration file',
        ),
        DeclareLaunchArgument(
            'tag_size',
            default_value='0.0998',
            description='AprilTag size in meters',
        ),
        DeclareLaunchArgument(
            'device',
            default_value='/dev/video0',
            description='Camera device path',
        ),

        Node(
            package='apriltag_detection',
            executable='apriltag_tf_publisher',
            name='apriltag_tf_publisher',
            output='screen',
            arguments=[
                '--cal_file', LaunchConfiguration('cal_file'),
                '--hand_eye', LaunchConfiguration('hand_eye_file'),
                '--tag_size', LaunchConfiguration('tag_size'),
                '--device', LaunchConfiguration('device'),
            ],
        ),
    ])
