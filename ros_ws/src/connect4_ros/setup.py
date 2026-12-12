from setuptools import find_packages, setup

package_name = 'connect4_ros'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='course-5250',
    maintainer_email='course-5250@todo.todo',
    description='Bridge from Connect-4 simulator poses to the UR12e (dry-run by default)',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'column_move = connect4_ros.column_move:main',
            'play_game = connect4_ros.play_game:main',
            'hande_urcap_bridge = connect4_ros.hande_urcap_bridge:main',
        ],
    },
)
