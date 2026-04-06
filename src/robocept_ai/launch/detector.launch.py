"""Launch the detector node."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory('robocept_ai'),
        'config', 'detector.yaml',
    )

    model_path_arg = DeclareLaunchArgument(
        'model_path', default_value='',
        description='Path to the ONNX or TFLite model file',
    )

    detector = Node(
        package='robocept_ai',
        executable='detector_node',
        name='detector_node',
        namespace='robocept',
        parameters=[
            config,
            {'model_path': LaunchConfiguration('model_path')},
        ],
        output='screen',
    )

    return LaunchDescription([
        model_path_arg,
        detector,
    ])
