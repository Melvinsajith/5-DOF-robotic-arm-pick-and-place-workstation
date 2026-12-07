from setuptools import find_packages, setup

package_name = 'robotic_arm_control_gui'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/models', ['models/gesture_recognizer.task']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='melvin',
    maintainer_email='melvin@todo.todo',
    description='V2 GUI Controller for Robotic Arm',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'arm_panel = robotic_arm_control_gui.arm_control_panel:main',
            'camera_viewer = robotic_arm_control_gui.dual_camera_viewer:main',
            'dashboard = robotic_arm_control_gui.robotic_arm_dashboard:main',
        ],
    },
)