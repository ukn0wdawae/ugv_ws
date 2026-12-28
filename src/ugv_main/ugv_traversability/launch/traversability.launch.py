"""Start the terrain traversability node (and optional semantic segmentation node).

  ros2 launch ugv_traversability traversability.launch.py [use_sim_time:=true]
       [traversability_params:=...] [rviz:=true]
       [semantic_enabled:=false] [semantic_backend:=tensorrt_fp16] [semantic_model:=...]

The params argument is deliberately NOT called `params_file`: launch configurations are global, and
gazebo_ros' gzserver.launch.py declares `params_file` with an empty default, which would silently
replace ours when both are included in one launch.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _as_bool(val: str) -> bool:
    return str(val).strip().lower() in ('true', '1', 'yes')


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    share = get_package_share_directory('ugv_traversability')
    use_sim_time_bool = _as_bool(lc('use_sim_time'))
    semantic_enabled = _as_bool(lc('semantic_enabled'))
    rviz_enabled = _as_bool(lc('rviz'))
    trav_params_path = lc('traversability_params') or os.path.join(share, 'config', 'traversability.yaml')

    trav_overrides = {'use_sim_time': use_sim_time_bool}
    if semantic_enabled:
        trav_overrides['semantic_enabled'] = True

    actions = [
        Node(
            package='ugv_traversability',
            executable='traversability_node',
            name='terrain_traversability',
            output='screen',
            parameters=[trav_params_path, trav_overrides],
        ),
    ]

    if semantic_enabled:
        sem_python = lc('semantic_python').strip()
        prefix = sem_python if (sem_python and os.path.isfile(sem_python)) else None
        sem_node_kwargs = {
            'package': 'ugv_traversability',
            'executable': 'semantic_segmentation_node',
            'name': 'semantic_segmentation',
            'output': 'screen',
            'parameters': [{
                'use_sim_time': use_sim_time_bool,
                'backend': lc('semantic_backend'),
                'model_path': lc('semantic_model'),
                'max_fps': float(lc('semantic_max_fps')),
            }],
        }
        if prefix:
            sem_node_kwargs['prefix'] = prefix
        actions.append(Node(**sem_node_kwargs))

    if rviz_enabled:
        actions.append(Node(
            package='rviz2',
            executable='rviz2',
            name='traversability_rviz',
            arguments=['-d', os.path.join(share, 'rviz', 'traversability.rviz')],
            parameters=[{'use_sim_time': use_sim_time_bool}],
            sigterm_timeout='1',
            sigkill_timeout='2',
        ))

    return actions


def generate_launch_description():
    share = get_package_share_directory('ugv_traversability')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument(
            'traversability_params',
            default_value=os.path.join(share, 'config', 'traversability.yaml'),
        ),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('semantic_enabled', default_value='false'),
        DeclareLaunchArgument('semantic_backend', default_value='tensorrt_fp16'),
        DeclareLaunchArgument(
            'semantic_model',
            default_value='/root/ugv_ws/offroad_traversability_ml/engines/segformer_b0_gazebo_4world_fp16.engine',
        ),
        DeclareLaunchArgument('semantic_max_fps', default_value='6.0'),
        DeclareLaunchArgument('semantic_python', default_value='/root/ugv_ws/.venv_ml/bin/python'),
        OpaqueFunction(function=_setup),
    ])
