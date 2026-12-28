import os
from glob import glob

from setuptools import Extension, setup


extensions = []
try:
    import numpy

    extensions.append(
        Extension(
            'ugv_traversability._terrain_native',
            ['ugv_traversability/terrain_native.cpp'],
            include_dirs=[numpy.get_include()],
            language='c++',
            extra_compile_args=['-O3', '-std=c++11'],
            optional=True,
        )
    )
except ImportError:
    pass

package_name = 'ugv_traversability'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ugv',
    maintainer_email='user@example.com',
    description='Terrain traversability estimation (elevation map -> slope/step/drop-off cost)',
    license='Apache-2.0',
    tests_require=['pytest'],
    ext_modules=extensions,
    entry_points={
        'console_scripts': [
            'traversability_node = ugv_traversability.traversability_node:main',
            'semantic_segmentation_node = ugv_traversability.semantic_segmentation_node:main',
            'speed_governor = ugv_traversability.speed_governor:main',
            'traversability_snapshot = ugv_traversability.snapshot:main',
        ],
    },
)
