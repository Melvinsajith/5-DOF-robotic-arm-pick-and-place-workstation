# 5-DOF-robotic-arm-pick-and-place-workstation

Purpose of the Project

The goal of this project is to build a full-stack simulated 5-DOF robotic arm pick-and-place workstation in ROS 2 Humble and Gazebo Sim that bridges classical robotics, computer vision, natural language task planning, and human-robot interaction.

Specifically, the project solves four practical robotics problems:

Physical Simulation & Table Manipulation: Mounting a 5-DOF robotic arm onto a workbench with colored target cubes and a placement tray, with realistic contact/friction physics so objects can be reliably grasped without slipping.
Dynamic Real-World Scene Understanding (No Hardcoded Pick Coordinates): Instead of replaying blind fixed joint angles, the robot uses an overhead global camera and a wrist-mounted eye-in-hand camera to detect moved or rotated cubes in real time, project them to metric world coordinates, solve Inverse Kinematics (IK) on the fly, and visually verify the grasp.
Vision-Language-Action (VLA) Multi-Task Autonomy: Translating natural-language instructions (e.g., "clear the table", "pick red and green", "pick all cubes from left to right") into ordered object queues and collision-free placement tray slots.
Unified Multi-Mode Human Control: Providing a single mission dashboard to seamlessly switch between Manual Joint Teleoperation, Autonomous VLA Pick & Place, and Webcam Hand Gesture Control (OpenCV + MediaPipe).
2. Workspace & Package Architecture

The ROS 2 workspace (robotic_arm_pick_place_ws) is organized into three packages under src/:

A. robotic_arm_description (Robot Model, Meshes, & Worlds)

Build system: ament_cmake (CMakeLists.txt, package.xml)

robotic_arm.urdf.xacro: Full robot kinematics, STL meshes (meshes/turntable/, meshes/arm/), 5-DOF arm joints, active dual-finger parallel gripper with retention shelves and high-friction contact tuning, tcp_link, and the wrist-mounted wrist_camera sensor.
ros2_control.xacro: Configures the gz_ros2_control/GazeboSimSystem hardware interface and GazeboSimROS2ControlPlugin (position_proportional_gain = 100.0) for all arm and gripper joints.
materials.xacro: RViz/URDF material color definitions.
table_pick_place.sdf: The Gazebo Sim workbench world containing lighting, the table, the overhead camera rig, the 4 colored cubes, and the placement tray.
B. robotic_arm_gazebo (Simulation Launch, Controllers, & Autonomous Scripts)

Build system: ament_cmake (CMakeLists.txt, package.xml)

spawn_robot.launch.py: Master launch file that processes the Xacro URDF (base_z: 0.5), starts Gazebo Sim (ros_gz_sim), spawns the robot entity, launches robot_state_publisher, bridges /clock, CameraInfo, and camera image topics (ros_gz_bridge & ros_gz_image), spawns ROS 2 controllers in sequence, and launches the Mission Dashboard (dashboard:=true by default).
gazebo_controllers.yaml: Configures controller_manager at 100 Hz with joint_state_broadcaster, arm_controller (ForwardCommandController for 5 arm joints), and gripper_controller (ForwardCommandController for both finger joints).
vision_pick_and_place.py: Standalone CLI autonomous VLA node (HighPrecisionVLANode) supporting --prompt "..." for single-object or multi-object pick-and-place missions.
pick_and_place_demo.py: Earlier fixed-pose pick-and-place script kept in the package.
C. robotic_arm_control_gui (Unified Dashboard & Vision GUIs)

Build system: ament_python (setup.py, package.xml)

robotic_arm_dashboard.py (dashboard executable): Unified 3-mode Tkinter dashboard (Manual Control, Autonomous VLA, and MediaPipe Hand Gesture Teleop).
dual_camera_viewer.py (camera_viewer executable): Dedicated dual-camera VLA GUI.
arm_control_panel.py (arm_panel executable): Standalone manual joint/gripper slider panel.
gesture_recognizer.task: Pre-trained Google MediaPipe hand landmark and gesture classification model bundled into the package share directory.
3. Technologies & Tools Used
Layer	Technologies / Packages Used
Middleware & Control	ROS 2 Humble (rclpy, rclcpp, std_msgs, sensor_msgs), ros2_control, controller_manager, ForwardCommandController, JointStateBroadcaster
Simulation & Physics	Gazebo Sim / Ignition Gazebo (ros_gz_sim, ros_gz_bridge, ros_gz_image, gz_ros2_control), Xacro/URDF, SDF 1.x
Computer Vision	OpenCV (cv2 for HSV color segmentation, contour detection, cv2.minAreaRect yaw estimation, 3×3 Homography, HUD overlays), Pillow (PIL.Image, ImageTk)
Kinematics & Math	NumPy (4×4 homogeneous transforms), SciPy (scipy.optimize.minimize with SLSQP solver for constrained 5-DOF IK)
Hand Gesture AI	Google MediaPipe Tasks (mediapipe.tasks.python.vision.GestureRecognizer with gesture_recognizer.task, 21-landmark skeleton + gesture classification)
User Interface	Python tkinter / ttk (Catppuccin-inspired dark theme, non-blocking threaded webcam capture & ROS 2 spinning)
4. How We Built It (Subsystem Breakdown)
Step 1: Gazebo World & Robot Hardware Setup
Workbench & Objects (table_pick_place.sdf):
Table surface sits at z = 0.50 m (0.70 m × 0.90 m), matching the robot's base_z = 0.50 m mount point.
4 Target Cubes (0.028 m × 0.028 m × 0.028 m, 20 g each, resting at z = 0.514 m):
Red (0.16, 0.16), Green (0.12, 0.21), Blue (0.21, 0.12), Yellow (0.04, 0.24).
Placement Tray (placement_tray) positioned at (-0.16, 0.16, 0.50) (0.14 m × 0.14 m base with 0.020 m raised perimeter rims).
5-DOF Arm + Active Parallel Gripper (robotic_arm.urdf.xacro):
Joints: turntable_joint (±3.14159 rad), shoulder_joint (0.185 m link), elbow_joint (0.1175 m link), forearm_joint (0.080 m link), fixed wrist_joint (+0.0097 m Y, 1.5708 rad yaw), and box_rotate_joint (±1.5708 rad wrist rotation). Servo joints are modeled with DS3240 limits (±1.5708 rad, effort=100.0, velocity=6.16 rad/s).
Gripper Fix: Gazebo Sim's gz_ros2_control ignores URDF <mimic> tags, which previously left the right finger unactuated and loose. Both left_finger_joint and right_finger_joint (prismatic, 0.0 to 0.022 m, effort=40.0) were explicitly added to ros2_control.xacro and gazebo_controllers.yaml so both jaws drive synchronously ([pos, pos]).
Mechanical Grip Tuning: Wide 0.028 m finger jaws include high-friction contact surfaces (mu = 100.0, mu2 = 100.0, kp = 500000.0, kd = 200.0) and bottom L-bracket retention shelves (0.004 m tall lip) at z = 0.070 m (tcp_link) to cradle cubes securely during lifts.
Step 2: Dual-Camera Perception Setup
Overhead Global Camera (overhead_camera in table_pick_place.sdf):
Mounted on a gantry rig at (0.0, 0.16, 1.35) looking straight down (640×480, 30 Hz, horizontal_fov = 1.15, topic /overhead_camera/image_raw).
Detects cubes via HSV thresholding, masks out the robot base turntable region ([270:390, 270:370]), filters objects already inside the tray (X <= -0.05 m), and projects centroids (u, v) to metric world coordinates (Xw, Yw) using the calibrated 3×3 Homography matrix HOMOGRAPHY_H (sub-millimeter/millimeter calibration accuracy).
Also computes each cube's orientation angle (angle_deg) via cv2.minAreaRect normalized to [-45°, +45°].
Eye-in-Hand Wrist Camera (wrist_camera in robotic_arm.urdf.xacro):
Attached to gripper_base_link at xyz="0.034 0.0 0.020", rpy="0 -1.885 0" (640×480, 30 Hz, horizontal_fov = 1.25, topic /wrist_camera/image_raw).
Used during hover to measure pixel centering error (du, dv) relative to the calibrated TCP optical projection (320, 271) and iteratively nudge the arm before descending, and again after lifting to verify the cube is visibly held between the jaws.
Step 3: Dynamic 5-DOF Inverse Kinematics & Smooth Control

In vision_pick_and_place.py and robotic_arm_dashboard.py:

solve_dynamic_ik(x, y, z_target, initial_q, yaw_offset):
Computes base yaw analytically (base_yaw = -arctan2(x, y)) and aligns wrist yaw (gripper_yaw = -base_yaw + yaw_offset) so the parallel jaws match the cube's flat faces.
Uses scipy.optimize.minimize (SLSQP) over (shoulder, elbow, forearm) to minimize TCP position error plus a vertical-downward wrist orientation penalty (z_dir -> [0, 0, -1]).
Trajectory Smoothing: Moves between poses using cosine interpolation (move_arm_smooth and set_gripper_smooth) with micro-dithering (1e-5 / 1e-6) to keep Gazebo's forward position controllers responsive.
Step 4: High-Level VLA Task Planning & Multi-Slot Tray Management

In HighPrecisionVLANode (vision_pick_and_place.py):

plan_task_sequence() parses natural language commands into ordered target lists:
Full-table commands (clear, all, every, entire, table) → ['RED', 'GREEN', 'BLUE', 'YELLOW'] (filtered to detected cubes).
Multi-color sequences ("pick red and green") → ordered by appearance in the prompt.
Spatial queries ("left to right", "right to left", "closest", "furthest").
4 Non-Overlapping Tray Slots: Drops successive cubes into distinct slots inside the 14 cm × 14 cm tray ((-0.18, 0.18), (-0.14, 0.18), (-0.18, 0.14), (-0.14, 0.14)) so cubes don't collide.
Re-scans the overhead camera before each object in the queue to adapt if another cube was moved.
Step 5: Unified 3-Mode Mission Dashboard & MediaPipe Hand Gestures

In robotic_arm_dashboard.py:

Mode 1 — Manual Control: 5 joint sliders with radian/degree readouts, gripper open/grasp/clamp presets + slider, quick pose presets (Home, Table Hover, Pick Pose, Tray Drop), and switchable Overhead/Wrist camera monitor.
Mode 2 — Autonomous VLA: Side-by-side Overhead & Wrist CV HUDs, natural-language goal input + quick mission buttons, queue progress badge, 6-step manual stepper (Scan → Hover → Servo → Grasp → Lift → Place), and one-click Run Autonomous VLA Mission.
Mode 3 — Hand Gesture Control:
Uses a background WebcamCaptureThread (/dev/video0, /dev/video1, or a mouse-driven Virtual Hand Simulation fallback) and mediapipe.tasks.python.vision.GestureRecognizer.
Maps wrist/palm center (cx_norm, cy_norm) outside a central deadzone ([0.44, 0.56] X, [0.42, 0.58] Y) to turntable yaw and shoulder/elbow pitch, maps thumb–index pinch distance & Closed_Fist/Open_Palm gestures to continuous gripper opening (0.004 m to 0.020 m), resets to Home on Victory, applies an adjustable Exponential Moving Average (ema_alpha) filter to eliminate jitter, and gates all motion behind a manual Engage / Pause safety toggle + Emergency Home button.
5. How to Run the Project
Launch Simulation + Unified Dashboard
bash
cd ~/ros2_projects/robotic_arm_pick_place_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch robotic_arm_gazebo spawn_robot.launch.py
Run Standalone Autonomous VLA CLI (with Gazebo running)
bash
source /opt/ros/humble/setup.bash
source ~/ros2_projects/robotic_arm_pick_place_ws/install/setup.bash
ros2 run robotic_arm_gazebo vision_pick_and_place.py --prompt "clear the table and put all cubes in the tray"
Run Unified Dashboard Standalone (with Gazebo running)
bash
ros2 run robotic_arm_control_gui dashboard
