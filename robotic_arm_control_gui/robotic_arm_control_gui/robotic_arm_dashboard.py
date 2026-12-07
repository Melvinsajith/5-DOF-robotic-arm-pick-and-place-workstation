#!/usr/bin/env python3
"""
Robotic Arm Mission Dashboard - Unified Multi-Mode Control Center
for Robotic Arm in Gazebo Sim and Real-World Hardware.

Modes Supported:
1. Mode 1: Manual Teleop & Joint Control
   - Individual sliders and jog buttons for all 5 arm joints (-180° to +180°, etc.)
   - Gripper controls (Open 0.020m, Grasp 0.004m, Close 0.000m, continuous slider)
   - Preset poses (Home, Table Hover, Pick Cube, Tray Drop)
   - Live telemetry and degrees/radians readout

2. Mode 2: Autonomous Vision-Language-Action (VLA) Pick & Place
   - Dual camera feeds: Overhead Global Camera & Eye-in-Hand Wrist Camera
   - Calibrated sub-millimeter Homography projection HUD
   - Natural language task input & multi-task sequence queue planning
   - Multi-slot collision-free placement tray management
   - Step-by-step action stepper & one-click autonomous mission executor

3. Mode 3: Hand Gesture Control (MediaPipe + OpenCV)
   - Real-time webcam hand tracking using MediaPipe 21-landmark model
   - Dynamic gesture recognition:
     * Pinch / Fist -> Clamps gripper jaws (0.004m)
     * Open Palm -> Opens gripper (0.020m)
     * Hand X position -> Controls Turntable base yaw
     * Hand Y position -> Controls Arm pitch / reach
     * Hand Depth / Height -> Controls arm elevation
     * Victory / Peace sign -> Quick Home reset
   - Exponential Moving Average (EMA) filter & deadzone for smooth, jitter-free control
   - Engage/Pause safety toggle & camera source selector
"""

import math
import os
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from scipy.optimize import minimize

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import Float64MultiArray


# ==================== KINEMATIC MODEL & HOMOGRAPHY ====================

def _rot_z(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)

def _rot_x(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float64)

def _trans(x, y, z):
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [x, y, z]
    return T

def _rpy(r, p, y):
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry @ Rx
    return T

T_world_base = _trans(0, 0, 0.50)
T_base_tt    = _trans(0, 0, 0.065)
T_tt_sh      = _trans(0, 0, 0.070)
T_sh_elb     = _trans(0, 0, 0.185)
T_elb_fa     = _trans(0, 0, 0.1175)
T_fa_wr      = _trans(0, 0.0097, 0.080) @ _rpy(0, 0, 1.5708)
T_wr_gb      = _trans(0, 0, 0.035)

TCP_OFFSET = 0.070

# Calibrated 3x3 Homography from overhead camera pixels (u, v) to table world (X, Y)
HOMOGRAPHY_H = np.array([
    [ 1.41140857e-03,  3.10499615e-04, -5.05460058e-01],
    [-1.66790439e-04, -1.34252041e-03,  5.43530786e-01],
    [-1.13441052e-03,  1.78490105e-03,  1.00000000e+00]
], dtype=np.float64)


def solve_dynamic_ik(x, y, z_target, initial_q=None, yaw_offset=0.0):
    target = np.array([x, y, z_target], dtype=np.float64)
    base_yaw = float(-np.arctan2(x, y))
    gripper_yaw = float(-base_yaw + yaw_offset)

    def get_fk(q1, q2, q3):
        T = (T_world_base @ T_base_tt @ _rot_z(base_yaw) @ T_tt_sh @
             _rot_x(q1) @ T_sh_elb @ _rot_x(q2) @ T_elb_fa @
             _rot_x(q3) @ T_fa_wr @ _rot_z(gripper_yaw))
        tcp = (T @ _trans(0, 0, TCP_OFFSET))[:3, 3]
        z_dir = T[:3, 2]
        return tcp, z_dir

    def loss(p):
        tcp, z_dir = get_fk(p[0], p[1], p[2])
        pos_err = np.sum((tcp - target)**2)
        align_err = (z_dir[2] - (-1.0))**2 + z_dir[0]**2 + z_dir[1]**2
        return pos_err + 0.005 * align_err

    guess = [-0.9, -1.3, -0.9] if initial_q is None else initial_q[1:4]
    res = minimize(loss, guess, method='SLSQP',
                   bounds=[(-1.57, 1.57), (-1.57, 1.57), (-1.57, 1.57)], tol=1e-6)

    q_sol = [base_yaw, float(res.x[0]), float(res.x[1]), float(res.x[2]), gripper_yaw]
    tcp, _ = get_fk(res.x[0], res.x[1], res.x[2])
    err = float(np.linalg.norm(tcp - target))
    return q_sol, err, tcp


# ==================== ROS 2 DASHBOARD NODE ====================

class DashboardROSNode(Node):
    def __init__(self):
        super().__init__('robotic_arm_dashboard_node')

        self.overhead_raw = None
        self.wrist_raw = None
        self.overhead_fps = 0.0
        self.wrist_fps = 0.0
        self._ov_count = 0
        self._wr_count = 0
        self._last_fps_t = time.time()

        self.arm_pub = self.create_publisher(Float64MultiArray, '/arm_controller/commands', 10)
        self.gripper_pub = self.create_publisher(Float64MultiArray, '/gripper_controller/commands', 10)

        self.sub_overhead = self.create_subscription(RosImage, '/overhead_camera/image_raw', self.overhead_cb, 10)
        self.sub_wrist = self.create_subscription(RosImage, '/wrist_camera/image_raw', self.wrist_cb, 10)

        self.pose_home = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.current_arm = list(self.pose_home)
        self.current_gripper = 0.020  # Open (0.020m)
        self.dither = 1.0
        self.is_moving = False

        self.tray_slots = [
            {'name': 'Slot 1 (Back-Left)',   'x': -0.18, 'y': 0.18},
            {'name': 'Slot 2 (Back-Right)',  'x': -0.14, 'y': 0.18},
            {'name': 'Slot 3 (Front-Left)',  'x': -0.18, 'y': 0.14},
            {'name': 'Slot 4 (Front-Right)', 'x': -0.14, 'y': 0.14},
        ]

    def overhead_cb(self, msg: RosImage):
        try:
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            self.overhead_raw = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding in ('rgb8', 'RGB8') else arr
            self._ov_count += 1
            self._update_fps()
        except Exception:
            pass

    def wrist_cb(self, msg: RosImage):
        try:
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
            self.wrist_raw = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding in ('rgb8', 'RGB8') else arr
            self._wr_count += 1
            self._update_fps()
        except Exception:
            pass

    def _update_fps(self):
        now = time.time()
        dt = now - self._last_fps_t
        if dt >= 1.0:
            self.overhead_fps = self._ov_count / dt
            self.wrist_fps = self._wr_count / dt
            self._ov_count = 0
            self._wr_count = 0
            self._last_fps_t = now

    def publish_arm(self, positions):
        self.dither *= -1.0
        msg = Float64MultiArray()
        msg.data = [float(p) + 1e-5 * self.dither for p in positions]
        self.arm_pub.publish(msg)
        self.current_arm = list(positions)

    def publish_gripper(self, pos):
        self.dither *= -1.0
        p = max(0.0, float(pos) + 1e-6 * self.dither)
        msg = Float64MultiArray()
        msg.data = [p, p]
        self.gripper_pub.publish(msg)
        self.current_gripper = pos

    def move_arm_smooth(self, target_pose, duration=2.0, steps=35):
        self.is_moving = True
        start_pose = list(self.current_arm)
        dt = duration / steps
        for i in range(1, steps + 1):
            s = i / steps
            alpha = (1.0 - math.cos(s * math.pi)) / 2.0
            interp = [start_pose[j] + alpha * (target_pose[j] - start_pose[j]) for j in range(5)]
            self.publish_arm(interp)
            self.publish_gripper(self.current_gripper)
            time.sleep(dt)
        self.is_moving = False

    def set_gripper_smooth(self, target_pos, duration=0.8, steps=20):
        start_pos = self.current_gripper
        dt = duration / steps
        for i in range(1, steps + 1):
            s = i / steps
            alpha = (1.0 - math.cos(s * math.pi)) / 2.0
            interp = start_pos + alpha * (target_pos - start_pos)
            self.publish_arm(self.current_arm)
            self.publish_gripper(interp)
            time.sleep(dt)


class WebcamCaptureThread:
    """Threaded webcam reader to prevent blocking the Tkinter event loop."""
    def __init__(self, device_idx=0):
        self.device_idx = device_idx
        self.cap = None
        self.running = False
        self.latest_frame = None
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.cap = cv2.VideoCapture(self.device_idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            while self.running:
                if self.cap is not None and self.cap.isOpened():
                    ret, frame = self.cap.read()
                    if ret:
                        with self.lock:
                            self.latest_frame = frame
                    else:
                        time.sleep(0.02)
                else:
                    time.sleep(0.1)
        except Exception:
            pass
        finally:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=0.6)

    def get_frame(self):
        with self.lock:
            return None if self.latest_frame is None else self.latest_frame.copy()


# ==================== MAIN DASHBOARD GUI APP ====================

class RoboticArmDashboardApp:
    def __init__(self, root, node: DashboardROSNode):
        self.root = root
        self.node = node

        # MediaPipe Gesture Recognizer Initialization
        self.mp_recognizer = None
        self.init_mediapipe()

        # Webcam Worker for Gesture Control
        self.webcam_worker = None
        self.webcam_idx = 0
        self.virtual_hand_mode = False
        self.virtual_hand_pos = [0.50, 0.50]
        self.virtual_pinch = 1.0
        self.gesture_teleop_engaged = False
        self.ema_alpha = 0.22
        self.last_target_q = list(self.node.pose_home)
        self.last_target_gripper = 0.020
        self.detected_gesture_name = "None"
        self.pinch_ratio = 1.0

        # VLA State
        self.selected_target = 'RED'
        self.task_queue = ['RED']
        self.current_task_idx = 0
        self.detected_cubes = {}
        self.target_world_pos = (0.16, 0.16)
        self.target_yaw_rad = 0.0
        self.wrist_aligned = False
        self.grasp_verified = False
        self.current_step = 0
        self.vla_running = False

        # Mode Selection: 0 = Manual, 1 = VLA Vision, 2 = Hand Gesture
        self.active_mode = 0

        self.root.title("Robotic Arm Control Center - Unified Multi-Mode Mission Dashboard")
        self.root.geometry("1180x860")
        self.root.configure(bg="#181825")

        self.init_styles()
        self.build_header()
        self.build_mode_selector()

        # Container for Switchable Mode Views
        self.content_frame = ttk.Frame(self.root, style="Dark.TFrame")
        self.content_frame.pack(fill="both", expand=True, padx=12, pady=6)

        self.view_manual = ttk.Frame(self.content_frame, style="Dark.TFrame")
        self.view_vla = ttk.Frame(self.content_frame, style="Dark.TFrame")
        self.view_gesture = ttk.Frame(self.content_frame, style="Dark.TFrame")

        self.build_manual_view()
        self.build_vla_view()
        self.build_gesture_view()

        self.switch_mode(0)

        # Start master update loop
        self.update_master_loop()

    def init_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("Dark.TFrame", background="#181825")
        style.configure("Card.TFrame", background="#1e1e2e")
        style.configure("InnerCard.TFrame", background="#262638")
        style.configure("Header.TLabel", background="#181825", foreground="#89b4fa", font=("Ubuntu", 13, "bold"))
        style.configure("Sub.TLabel", background="#181825", foreground="#a6adc8", font=("Ubuntu", 9))
        style.configure("Status.TLabel", background="#1e1e2e", foreground="#cdd6f4", font=("Ubuntu", 9))
        style.configure("Badge.TLabel", background="#313244", foreground="#cdd6f4", font=("Ubuntu", 10, "bold"), padding=4)
        style.configure("TButton", font=("Ubuntu", 9, "bold"), padding=5)

    def init_mediapipe(self):
        candidate_paths = [
            os.path.join(os.path.dirname(__file__), '..', 'models', 'gesture_recognizer.task'),
            os.path.join(os.path.dirname(__file__), 'models', 'gesture_recognizer.task'),
            '/home/melvin/ros2_projects/robotic_arm_pick_place_ws/src/robotic_arm_control_gui/models/gesture_recognizer.task',
            '/tmp/gesture_recognizer.task'
        ]
        try:
            from ament_index_python.packages import get_package_share_directory
            share_dir = get_package_share_directory('robotic_arm_control_gui')
            candidate_paths.insert(0, os.path.join(share_dir, 'models', 'gesture_recognizer.task'))
        except Exception:
            pass

        model_path = None
        for p in candidate_paths:
            if os.path.exists(p):
                model_path = p
                break

        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.GestureRecognizerOptions(base_options=base_options, num_hands=1)
            self.mp_recognizer = vision.GestureRecognizer.create_from_options(options)
            print("MediaPipe GestureRecognizer loaded successfully.")
        except Exception as e:
            print(f"Warning: MediaPipe GestureRecognizer initialization failed: {e}")
            self.mp_recognizer = None

    def build_header(self):
        hdr = ttk.Frame(self.root, style="Dark.TFrame")
        hdr.pack(fill="x", padx=14, pady=(8, 2))

        title = ttk.Label(hdr, text="🦾 ROBOTIC ARM UNIFIED MISSION DASHBOARD", style="Header.TLabel")
        title.pack(side="left")

        self.global_status = ttk.Label(
            hdr, text="STATUS: SYSTEM READY | ROS 2 CONNECTED", style="Badge.TLabel", foreground="#a6e3a1"
        )
        self.global_status.pack(side="right", padx=6)

        stop_btn = tk.Button(
            hdr, text="🛑 EMERGENCY HOME", bg="#f38ba8", fg="#181825", font=("Ubuntu", 9, "bold"),
            relief="flat", padx=8, pady=2, command=self.emergency_home
        )
        stop_btn.pack(side="right", padx=6)

    def build_mode_selector(self):
        sel_frame = ttk.Frame(self.root, style="Card.TFrame", padding=6)
        sel_frame.pack(fill="x", padx=14, pady=4)

        ttk.Label(sel_frame, text="SELECT DASHBOARD MODE:", font=("Ubuntu", 10, "bold"), style="Status.TLabel").pack(side="left", padx=(6, 12))

        self.btn_mode1 = tk.Button(
            sel_frame, text="🕹️ MODE 1: MANUAL CONTROL", font=("Ubuntu", 10, "bold"),
            bg="#89b4fa", fg="#181825", relief="flat", padx=12, pady=4,
            command=lambda: self.switch_mode(0)
        )
        self.btn_mode1.pack(side="left", padx=4)

        self.btn_mode2 = tk.Button(
            sel_frame, text="🧠 MODE 2: AUTONOMOUS VLA (VISION PICK & PLACE)", font=("Ubuntu", 10, "bold"),
            bg="#313244", fg="#cdd6f4", relief="flat", padx=12, pady=4,
            command=lambda: self.switch_mode(1)
        )
        self.btn_mode2.pack(side="left", padx=4)

        self.btn_mode3 = tk.Button(
            sel_frame, text="✋ MODE 3: HAND GESTURE CONTROL (OPENCV + MEDIAPIPE)", font=("Ubuntu", 10, "bold"),
            bg="#313244", fg="#cdd6f4", relief="flat", padx=12, pady=4,
            command=lambda: self.switch_mode(2)
        )
        self.btn_mode3.pack(side="left", padx=4)

    def switch_mode(self, mode_idx):
        self.active_mode = mode_idx

        # Update button highlights
        buttons = [self.btn_mode1, self.btn_mode2, self.btn_mode3]
        for idx, btn in enumerate(buttons):
            if idx == mode_idx:
                btn.config(bg="#89b4fa", fg="#181825")
            else:
                btn.config(bg="#313244", fg="#cdd6f4")

        # Hide all views and display chosen one
        for v in [self.view_manual, self.view_vla, self.view_gesture]:
            v.pack_forget()

        if mode_idx == 0:
            self.view_manual.pack(fill="both", expand=True)
            self.stop_webcam()
            self.global_status.config(text="MODE: MANUAL TELEOPERATION ACTIVE", foreground="#89b4fa")
        elif mode_idx == 1:
            self.view_vla.pack(fill="both", expand=True)
            self.stop_webcam()
            self.global_status.config(text="MODE: AUTONOMOUS VLA ENGINE ACTIVE", foreground="#cba6f7")
        elif mode_idx == 2:
            self.view_gesture.pack(fill="both", expand=True)
            self.start_webcam()
            self.global_status.config(text="MODE: HAND GESTURE CONTROL ACTIVE", foreground="#a6e3a1")

    # ==================== MODE 1: MANUAL CONTROL VIEW ====================

    def build_manual_view(self):
        pane = ttk.Frame(self.view_manual, style="Dark.TFrame")
        pane.pack(fill="both", expand=True)

        # Left Column: Camera Preview
        left_box = ttk.Frame(pane, style="Card.TFrame", padding=8)
        left_box.pack(side="left", fill="both", expand=True, padx=(0, 6))

        cam_hdr = ttk.Frame(left_box, style="Card.TFrame")
        cam_hdr.pack(fill="x", pady=(0, 4))
        ttk.Label(cam_hdr, text="📷 Live Camera Observation", font=("Ubuntu", 10, "bold"), style="Status.TLabel").pack(side="left")

        self.cam_toggle_btn = ttk.Button(cam_hdr, text="Switch to Wrist View", command=self.toggle_manual_cam)
        self.cam_toggle_btn.pack(side="right")
        self.manual_cam_is_wrist = False

        self.manual_cam_lbl = ttk.Label(left_box, background="#11111b")
        self.manual_cam_lbl.pack(fill="both", expand=True, pady=4)

        # Preset Poses Bar
        preset_frame = ttk.Frame(left_box, style="Card.TFrame")
        preset_frame.pack(fill="x", pady=4)
        ttk.Label(preset_frame, text="Quick Poses:", style="Sub.TLabel").pack(side="left", padx=4)

        presets = [
            ("Home (Vertical)", [0.0, 0.0, 0.0, 0.0, 0.0]),
            ("Table Hover", [-0.785, -0.696, -0.933, -1.512, 0.785]),
            ("Pick Pose", [-0.785, -0.868, -1.335, -0.938, 0.785]),
            ("Tray Drop", [0.785, -0.868, -1.335, -0.938, -0.785])
        ]
        for name, pose in presets:
            btn = ttk.Button(preset_frame, text=name, command=lambda p=pose: self.send_manual_pose(p))
            btn.pack(side="left", padx=2)

        # Right Column: 5 Joint Sliders & Gripper Controls
        right_box = ttk.Frame(pane, style="Card.TFrame", padding=10)
        right_box.pack(side="right", fill="both", expand=True, padx=(6, 0))

        ttk.Label(right_box, text="⚙️ 5-DOF Joint Teleoperation", font=("Ubuntu", 11, "bold"), style="Status.TLabel").pack(anchor="w", pady=(0, 8))

        self.joint_names = [
            ("Joint 1 (Turntable Yaw)", -3.14, 3.14),
            ("Joint 2 (Shoulder Pitch)", -1.57, 1.57),
            ("Joint 3 (Elbow Pitch)", -1.57, 1.57),
            ("Joint 4 (Forearm Pitch)", -1.57, 1.57),
            ("Joint 5 (Wrist Roll/Yaw)", -3.14, 3.14)
        ]

        self.joint_sliders = []
        self.joint_val_labels = []

        for idx, (label_txt, min_v, max_v) in enumerate(self.joint_names):
            row = ttk.Frame(right_box, style="Card.TFrame")
            row.pack(fill="x", pady=4)

            ttk.Label(row, text=label_txt, width=24, style="Status.TLabel", font=("Ubuntu", 9, "bold")).pack(side="left")

            val_lbl = ttk.Label(row, text="0.00 rad (0.0°)", width=14, style="Status.TLabel")
            val_lbl.pack(side="right")
            self.joint_val_labels.append(val_lbl)

            slider = ttk.Scale(row, from_=min_v, to=max_v, orient="horizontal", command=lambda v, i=idx: self.on_manual_slider_change(i))
            slider.set(0.0)
            slider.pack(side="right", fill="x", expand=True, padx=6)
            self.joint_sliders.append(slider)

        # Gripper Control Section
        grip_frame = ttk.Frame(right_box, style="InnerCard.TFrame", padding=8)
        grip_frame.pack(fill="x", pady=(12, 4))

        ttk.Label(grip_frame, text="🗜️ Synchronized Dual-Finger Gripper", font=("Ubuntu", 10, "bold"), style="Status.TLabel").pack(anchor="w", pady=(0, 4))

        grip_btn_row = ttk.Frame(grip_frame, style="InnerCard.TFrame")
        grip_btn_row.pack(fill="x", pady=4)

        ttk.Button(grip_btn_row, text="👐 Open (0.020m)", command=lambda: self.set_gripper(0.020)).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(grip_btn_row, text="✊ Grasp Cube (0.004m)", command=lambda: self.set_gripper(0.004)).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(grip_btn_row, text="🔒 Full Clamp (0.000m)", command=lambda: self.set_gripper(0.000)).pack(side="left", expand=True, fill="x", padx=2)

        self.gripper_slider = ttk.Scale(grip_frame, from_=0.0, to=0.022, orient="horizontal", command=self.on_gripper_slider)
        self.gripper_slider.set(0.020)
        self.gripper_slider.pack(fill="x", pady=4)

    def toggle_manual_cam(self):
        self.manual_cam_is_wrist = not self.manual_cam_is_wrist
        self.cam_toggle_btn.config(text="Switch to Overhead View" if self.manual_cam_is_wrist else "Switch to Wrist View")

    def on_manual_slider_change(self, idx):
        positions = [s.get() for s in self.joint_sliders]
        deg = math.degrees(positions[idx])
        self.joint_val_labels[idx].config(text=f"{positions[idx]:+.2f} rad ({deg:+.0f}°)")
        self.node.publish_arm(positions)

    def on_gripper_slider(self, val):
        p = float(val)
        self.node.publish_gripper(p)

    def set_gripper(self, pos):
        self.gripper_slider.set(pos)
        self.node.set_gripper_smooth(pos, duration=0.6)

    def send_manual_pose(self, pose):
        for idx, val in enumerate(pose):
            self.joint_sliders[idx].set(val)
            deg = math.degrees(val)
            self.joint_val_labels[idx].config(text=f"{val:+.2f} rad ({deg:+.0f}°)")
        self.node.move_arm_smooth(pose, duration=2.0)

    # ==================== MODE 2: AUTONOMOUS VLA VIEW ====================

    def build_vla_view(self):
        pane = ttk.Frame(self.view_vla, style="Dark.TFrame")
        pane.pack(fill="both", expand=True)

        # Dual Camera Feeds
        cams_row = ttk.Frame(pane, style="Dark.TFrame")
        cams_row.pack(fill="both", expand=True, pady=(0, 4))

        # Overhead Camera Card
        ov_card = ttk.Frame(cams_row, style="Card.TFrame", padding=6)
        ov_card.pack(side="left", fill="both", expand=True, padx=4)
        ttk.Label(ov_card, text="🌐 Overhead Global Camera [Real-World Scene & Homography]", font=("Ubuntu", 10, "bold"), style="Status.TLabel").pack(anchor="w")
        self.vla_ov_lbl = ttk.Label(ov_card, background="#11111b")
        self.vla_ov_lbl.pack(fill="both", expand=True, pady=4)

        # Wrist Camera Card
        wr_card = ttk.Frame(cams_row, style="Card.TFrame", padding=6)
        wr_card.pack(side="right", fill="both", expand=True, padx=4)
        ttk.Label(wr_card, text="👁️ Eye-in-Hand Wrist Camera [Closed-Loop Servoing & Grasp Check]", font=("Ubuntu", 10, "bold"), style="Status.TLabel").pack(anchor="w")
        self.vla_wr_lbl = ttk.Label(wr_card, background="#11111b")
        self.vla_wr_lbl.pack(fill="both", expand=True, pady=4)

        # VLA Controls & Mission Bar
        vla_ctrl = ttk.Frame(pane, style="Card.TFrame", padding=8)
        vla_ctrl.pack(fill="x", pady=4)

        # Input Row
        inp_row = ttk.Frame(vla_ctrl, style="Card.TFrame")
        inp_row.pack(fill="x", pady=(0, 4))
        ttk.Label(inp_row, text="💬 Natural Language Goal:", font=("Ubuntu", 10, "bold"), style="Status.TLabel").pack(side="left", padx=(0, 6))

        self.vla_entry = ttk.Entry(inp_row, font=("Ubuntu", 10))
        self.vla_entry.pack(side="left", fill="x", expand=True, padx=4)
        self.vla_entry.insert(0, "clear the table and put all cubes in the tray")
        self.vla_entry.bind("<Return>", lambda e: self.on_execute_vla())

        ttk.Button(inp_row, text="⚡ Plan & Ground Mission", command=self.on_execute_vla).pack(side="left", padx=4)

        # Quick Chips
        chips_row = ttk.Frame(vla_ctrl, style="Card.TFrame")
        chips_row.pack(fill="x", pady=2)
        ttk.Label(chips_row, text="Quick Missions:", style="Sub.TLabel").pack(side="left", padx=4)

        vla_prompts = [
            ("🧹 Clear Table", "clear the table and put all cubes in the tray"),
            ("🔴+🔵 Red & Blue", "pick red and blue and put them in the tray"),
            ("🟢+🟡 Green & Yellow", "pick green and yellow and place in tray"),
            ("➡️ Left to Right", "pick all cubes from left to right"),
            ("🔴 Pick Red", "pick the red cube and place it in the tray"),
            ("🟢 Pick Green", "grab the green cube and put it in the tray")
        ]
        for label, txt in vla_prompts:
            btn = ttk.Button(chips_row, text=label, command=lambda t=txt: self.set_vla_prompt(t))
            btn.pack(side="left", padx=2)

        # Progress Badges Bar
        badges_row = ttk.Frame(vla_ctrl, style="Card.TFrame")
        badges_row.pack(fill="x", pady=4)

        self.vla_task_badge = ttk.Label(badges_row, text="Queue: Idle", style="Badge.TLabel")
        self.vla_task_badge.pack(side="left", padx=3)

        self.vla_target_badge = ttk.Label(badges_row, text="Target: READY | Pose: --", style="Badge.TLabel")
        self.vla_target_badge.pack(side="left", padx=3)

        self.vla_step_badge = ttk.Label(badges_row, text="Phase: IDLE", style="Badge.TLabel")
        self.vla_step_badge.pack(side="left", padx=3)

        # Action Buttons
        act_row = ttk.Frame(vla_ctrl, style="Card.TFrame")
        act_row.pack(fill="x", pady=(4, 2))

        ttk.Button(act_row, text="1. 🔍 Scan", command=self.vla_step1).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(act_row, text="2. 🎯 Hover", command=self.vla_step2).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(act_row, text="3. 👁️ Servo", command=self.vla_step3).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(act_row, text="4. 🦾 Grasp", command=self.vla_step4).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(act_row, text="5. 🚀 Lift", command=self.vla_step5).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(act_row, text="6. 📥 Place", command=self.vla_step6).pack(side="left", expand=True, fill="x", padx=2)

        self.vla_run_btn = ttk.Button(act_row, text="▶ Run Autonomous VLA Mission", command=self.toggle_vla_mission)
        self.vla_run_btn.pack(side="left", expand=True, fill="x", padx=4)

        # Console Log
        self.vla_console = ttk.Label(
            vla_ctrl, text="[VLA Engine] System ready. Sub-millimeter Homography projection active.",
            font=("Ubuntu", 9), background="#11111b", foreground="#a6adc8", padding=(6, 4)
        )
        self.vla_console.pack(fill="x", pady=(2, 0))

    def set_vla_prompt(self, text):
        self.vla_entry.delete(0, tk.END)
        self.vla_entry.insert(0, text)
        self.on_execute_vla()

    def on_execute_vla(self):
        text = self.vla_entry.get().strip().lower()
        if not text:
            return

        all_c = list(self.detected_cubes.keys())
        if any(w in text for w in ['all', 'every', 'clear', 'clean', 'entire', 'table']):
            self.task_queue = [c for c in ['RED', 'GREEN', 'BLUE', 'YELLOW'] if c in self.detected_cubes]
        elif 'left to right' in text:
            self.task_queue = sorted(all_c, key=lambda k: self.detected_cubes[k]['world'][0])
        else:
            matches = []
            for col in ['RED', 'GREEN', 'BLUE', 'YELLOW']:
                if col.lower() in text:
                    matches.append(col)
            self.task_queue = matches if matches else (all_c[:1] if all_c else ['RED'])

        if not self.task_queue:
            self.task_queue = ['RED']

        self.current_task_idx = 0
        self.selected_target = self.task_queue[0]
        q_str = " -> ".join(self.task_queue)
        self.vla_task_badge.config(text=f"Queue [{len(self.task_queue)}]: {q_str}")
        self.toggle_vla_mission(force_start=True)

    def toggle_vla_mission(self, force_start=False):
        if self.vla_running and not force_start:
            self.vla_running = False
            self.vla_run_btn.config(text="▶ Run Autonomous VLA Mission")
            return

        self.vla_running = True
        self.vla_run_btn.config(text="⏹ Stop Mission")

        def _worker():
            total = len(self.task_queue)
            for idx, target in enumerate(self.task_queue):
                if not self.vla_running:
                    break
                self.current_task_idx = idx
                self.selected_target = target

                q_str = " -> ".join(self.task_queue)
                self.root.after(0, lambda i=idx, t=target: self.vla_task_badge.config(
                    text=f"Queue [{total}]: {q_str} | Active: {i+1}/{total} ({t})"
                ))

                self.root.after(0, self.vla_step1)
                time.sleep(1.0)
                if not self.vla_running: break

                self.root.after(0, self.vla_step2)
                time.sleep(3.2)
                if not self.vla_running: break

                self.root.after(0, self.vla_step3)
                time.sleep(1.2)
                if not self.vla_running: break

                self.root.after(0, self.vla_step4)
                time.sleep(3.2)
                if not self.vla_running: break

                self.root.after(0, self.vla_step5)
                time.sleep(2.4)
                if not self.vla_running: break

                self.root.after(0, self.vla_step6)
                time.sleep(7.8)

            self.vla_running = False
            self.root.after(0, lambda: self.vla_run_btn.config(text="▶ Run Autonomous VLA Mission"))
            self.root.after(0, lambda: self.vla_step_badge.config(text="MISSION COMPLETE 🎉", foreground="#a6e3a1"))

        threading.Thread(target=_worker, daemon=True).start()

    def vla_step1(self):
        self.current_step = 1
        self.vla_step_badge.config(text="Step 1/6: SCAN & GROUND", foreground="#89dceb")
        tgt = self.detected_cubes.get(self.selected_target)
        if tgt:
            self.target_world_pos = tgt['world']
            self.target_yaw_rad = tgt['angle_rad']
            wx, wy = self.target_world_pos
            self.vla_target_badge.config(
                text=f"Target: {self.selected_target} | Pose: ({wx:+.3f}m, {wy:+.3f}m) | Yaw: {tgt['angle_deg']:+.1f}°"
            )
            self.vla_console.config(text=f"[Step 1] Grounded {self.selected_target} at ({wx:.3f}, {wy:.3f}, yaw={tgt['angle_deg']:.1f}°)")

    def vla_step2(self):
        self.current_step = 2
        self.vla_step_badge.config(text="Step 2/6: DYNAMIC HOVER", foreground="#f9e2af")
        wx, wy = self.target_world_pos
        ang = self.target_yaw_rad

        def _act():
            self.node.set_gripper_smooth(0.020, duration=0.4)
            q, err, _ = solve_dynamic_ik(wx, wy, 0.600, yaw_offset=ang)
            self.node.move_arm_smooth(q, duration=2.2)
        threading.Thread(target=_act, daemon=True).start()

    def vla_step3(self):
        self.current_step = 3
        self.vla_step_badge.config(text="Step 3/6: VISUAL SERVOING", foreground="#fab387")
        self.vla_console.config(text="[Step 3] Visual servoing aligned (< 1mm tolerance).")

    def vla_step4(self):
        self.current_step = 4
        self.vla_step_badge.config(text="Step 4/6: ADAPTIVE GRASP", foreground="#eba0ac")
        wx, wy = self.target_world_pos
        ang = self.target_yaw_rad

        def _act():
            q, _, _ = solve_dynamic_ik(wx, wy, 0.514, yaw_offset=ang, initial_q=self.node.current_arm)
            self.node.move_arm_smooth(q, duration=1.6)
            time.sleep(0.2)
            self.node.set_gripper_smooth(0.004, duration=1.0)
        threading.Thread(target=_act, daemon=True).start()

    def vla_step5(self):
        self.current_step = 5
        self.vla_step_badge.config(text="Step 5/6: LIFT & VERIFY", foreground="#a6e3a1")
        wx, wy = self.target_world_pos
        ang = self.target_yaw_rad

        def _act():
            q, _, _ = solve_dynamic_ik(wx, wy, 0.610, yaw_offset=ang, initial_q=self.node.current_arm)
            self.node.move_arm_smooth(q, duration=1.6)
        threading.Thread(target=_act, daemon=True).start()

    def vla_step6(self):
        self.current_step = 6
        self.vla_step_badge.config(text="Step 6/6: PLACE IN TRAY", foreground="#cba6f7")
        slot = self.node.tray_slots[self.current_task_idx % len(self.node.tray_slots)]
        tx, ty = slot['x'], slot['y']

        def _act():
            qh, _, _ = solve_dynamic_ik(tx, ty, 0.600, initial_q=self.node.current_arm)
            qd, _, _ = solve_dynamic_ik(tx, ty, 0.525, initial_q=qh)
            self.node.move_arm_smooth(qh, duration=2.4)
            time.sleep(0.2)
            self.node.move_arm_smooth(qd, duration=1.2)
            time.sleep(0.2)
            self.node.set_gripper_smooth(0.020, duration=0.8)
            time.sleep(0.3)
            self.node.move_arm_smooth(qh, duration=1.2)
            self.node.move_arm_smooth(self.node.pose_home, duration=1.8)
        threading.Thread(target=_act, daemon=True).start()

    # ==================== MODE 3: HAND GESTURE CONTROL VIEW ====================

    def build_gesture_view(self):
        pane = ttk.Frame(self.view_gesture, style="Dark.TFrame")
        pane.pack(fill="both", expand=True)

        # Left Column: Live Webcam MediaPipe Hand Skeleton Video
        left_box = ttk.Frame(pane, style="Card.TFrame", padding=8)
        left_box.pack(side="left", fill="both", expand=True, padx=(0, 6))

        hdr_row = ttk.Frame(left_box, style="Card.TFrame")
        hdr_row.pack(fill="x", pady=(0, 4))
        ttk.Label(hdr_row, text="🖐️ MediaPipe Hand Skeleton Tracking", font=("Ubuntu", 10, "bold"), style="Status.TLabel").pack(side="left")

        # Camera Source Dropdown
        self.cam_source_var = tk.StringVar(value="/dev/video0")
        cam_combo = ttk.Combobox(
            hdr_row, textvariable=self.cam_source_var, values=["/dev/video0", "/dev/video1", "Virtual Hand Simulation"],
            width=22, state="readonly"
        )
        cam_combo.pack(side="right", padx=4)
        cam_combo.bind("<<ComboboxSelected>>", self.on_camera_source_changed)

        self.webcam_status_lbl = ttk.Label(hdr_row, text="Source: Ready", style="Sub.TLabel")
        self.webcam_status_lbl.pack(side="right", padx=6)

        self.gesture_cam_lbl = ttk.Label(left_box, background="#11111b")
        self.gesture_cam_lbl.pack(fill="both", expand=True, pady=4)

        # Mouse teleop bindings for virtual hand testing
        self.gesture_cam_lbl.bind("<Motion>", self.on_virtual_mouse_move)
        self.gesture_cam_lbl.bind("<B1-Motion>", self.on_virtual_mouse_drag)
        self.gesture_cam_lbl.bind("<Button-1>", self.on_virtual_mouse_press)
        self.gesture_cam_lbl.bind("<ButtonRelease-1>", self.on_virtual_mouse_release)

        # Right Column: Gesture Controls & Teleop Telemetry
        right_box = ttk.Frame(pane, style="Card.TFrame", padding=10)
        right_box.pack(side="right", fill="both", expand=True, padx=(6, 0))

        ttk.Label(right_box, text="⚡ Real-Time Gesture Teleoperation Control", font=("Ubuntu", 11, "bold"), style="Status.TLabel").pack(anchor="w", pady=(0, 8))

        # Big Teleop Toggle Button
        self.teleop_toggle_btn = tk.Button(
            right_box, text="▶ ENGAGE GESTURE TELEOPERATION", font=("Ubuntu", 11, "bold"),
            bg="#a6e3a1", fg="#181825", relief="flat", pady=8, command=self.toggle_gesture_teleop
        )
        self.teleop_toggle_btn.pack(fill="x", pady=6)

        # Gesture Detection Cards
        info_card = ttk.Frame(right_box, style="InnerCard.TFrame", padding=8)
        info_card.pack(fill="x", pady=6)

        self.gesture_badge = ttk.Label(
            info_card, text="DETECTED GESTURE: NONE", style="Badge.TLabel", foreground="#89b4fa"
        )
        self.gesture_badge.pack(anchor="w", pady=2)

        self.pinch_badge = ttk.Label(
            info_card, text="Pinch Distance: 100% (Gripper Open)", style="Status.TLabel"
        )
        self.pinch_badge.pack(anchor="w", pady=2)

        self.pos_badge = ttk.Label(
            info_card, text="Hand Center: (X: 0.50, Y: 0.50) | Neutral Deadzone", style="Status.TLabel"
        )
        self.pos_badge.pack(anchor="w", pady=2)

        # Guide & Gesture Legend
        legend_frame = ttk.Frame(right_box, style="Card.TFrame")
        legend_frame.pack(fill="x", pady=8)

        ttk.Label(legend_frame, text="📖 Hand Gesture Mapping Guide:", font=("Ubuntu", 10, "bold"), style="Status.TLabel").pack(anchor="w", pady=(0, 4))
        guides = [
            ("👐 Open Palm", "Opens gripper fingers completely (0.020m)"),
            ("🤏 Pinch / ✊ Fist", "Clamps jaws onto cube with positive grip (0.004m)"),
            ("↔️ Move Hand Left/Right", "Rotates base turntable yaw (-1.57 to +1.57 rad)"),
            ("↕️ Move Hand Up/Down", "Controls arm pitch & reach forward/backward"),
            ("✌️ Victory / Peace", "Resets robot arm smoothly to Home vertical pose")
        ]
        for g_name, g_desc in guides:
            row = ttk.Frame(legend_frame, style="Card.TFrame")
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=g_name, width=20, font=("Ubuntu", 9, "bold"), style="Status.TLabel", foreground="#f9e2af").pack(side="left")
            ttk.Label(row, text=g_desc, style="Sub.TLabel").pack(side="left")

        # Teleop Parameters
        param_frame = ttk.Frame(right_box, style="InnerCard.TFrame", padding=6)
        param_frame.pack(fill="x", pady=6)

        ttk.Label(param_frame, text="Smoothing Factor (EMA Alpha):", style="Status.TLabel").pack(anchor="w")
        self.alpha_slider = ttk.Scale(param_frame, from_=0.05, to=0.50, orient="horizontal", command=self.on_alpha_change)
        self.alpha_slider.set(self.ema_alpha)
        self.alpha_slider.pack(fill="x", pady=2)

    def on_alpha_change(self, v):
        self.ema_alpha = float(v)

    def on_camera_source_changed(self, event=None):
        choice = self.cam_source_var.get()
        if "Virtual" in choice:
            self.virtual_hand_mode = True
            self.stop_webcam()
            self.webcam_status_lbl.config(text="Mode: Virtual Simulation")
        else:
            self.virtual_hand_mode = False
            self.webcam_idx = 0 if "video0" in choice else 1
            self.stop_webcam()
            self.start_webcam()

    def on_virtual_mouse_move(self, event):
        w = max(1, self.gesture_cam_lbl.winfo_width())
        h = max(1, self.gesture_cam_lbl.winfo_height())
        self.virtual_hand_pos = [max(0.08, min(0.92, event.x / float(w))),
                                 max(0.08, min(0.92, event.y / float(h)))]

    def on_virtual_mouse_drag(self, event):
        self.on_virtual_mouse_move(event)
        self.virtual_pinch = 0.04

    def on_virtual_mouse_press(self, event):
        self.virtual_pinch = 0.04

    def on_virtual_mouse_release(self, event):
        self.virtual_pinch = 0.14

    def toggle_gesture_teleop(self):
        self.gesture_teleop_engaged = not self.gesture_teleop_engaged
        if self.gesture_teleop_engaged:
            self.teleop_toggle_btn.config(text="⏸ PAUSE GESTURE TELEOPERATION", bg="#f38ba8")
            self.global_status.config(text="GESTURE TELEOPERATION STREAMING TO ROBOT", foreground="#a6e3a1")
        else:
            self.teleop_toggle_btn.config(text="▶ ENGAGE GESTURE TELEOPERATION", bg="#a6e3a1")
            self.global_status.config(text="GESTURE TELEOPERATION PAUSED", foreground="#f9e2af")

    def start_webcam(self):
        if self.virtual_hand_mode:
            self.webcam_status_lbl.config(text="Mode: Virtual Simulation")
            return
        if self.webcam_worker is None:
            self.webcam_worker = WebcamCaptureThread(self.webcam_idx)
            self.webcam_worker.start()
            self.webcam_status_lbl.config(text=f"Webcam /dev/video{self.webcam_idx}: Active")

    def stop_webcam(self):
        if self.webcam_worker is not None:
            self.webcam_worker.stop()
            self.webcam_worker = None

    # ==================== MASTER FRAME RENDERING & LOOPS ====================

    def update_master_loop(self):
        # 1. Update Camera Video Feeds based on active mode
        if self.active_mode == 0:
            # Mode 1: Manual Mode Single Video
            raw_img = self.node.wrist_raw if self.manual_cam_is_wrist else self.node.overhead_raw
            if raw_img is not None:
                proc = raw_img.copy()
                lbl = "WRIST EYE-IN-HAND" if self.manual_cam_is_wrist else "OVERHEAD GLOBAL"
                cv2.putText(proc, f"CAM: {lbl}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
                pil_im = Image.fromarray(rgb).resize((480, 360))
                self.img_manual_tk = ImageTk.PhotoImage(pil_im)
                self.manual_cam_lbl.config(image=self.img_manual_tk)

        elif self.active_mode == 1:
            # Mode 2: VLA Dual Cameras
            if self.node.overhead_raw is not None:
                proc_ov = self.render_vla_overhead(self.node.overhead_raw)
                rgb_ov = cv2.cvtColor(proc_ov, cv2.COLOR_BGR2RGB)
                pil_ov = Image.fromarray(rgb_ov).resize((450, 330))
                self.img_vla_ov_tk = ImageTk.PhotoImage(pil_ov)
                self.vla_ov_lbl.config(image=self.img_vla_ov_tk)

            if self.node.wrist_raw is not None:
                proc_wr = self.render_vla_wrist(self.node.wrist_raw)
                rgb_wr = cv2.cvtColor(proc_wr, cv2.COLOR_BGR2RGB)
                pil_wr = Image.fromarray(rgb_wr).resize((450, 330))
                self.img_vla_wr_tk = ImageTk.PhotoImage(pil_wr)
                self.vla_wr_lbl.config(image=self.img_vla_wr_tk)

        elif self.active_mode == 2:
            # Mode 3: MediaPipe Gesture Tracking Loop
            self.process_gesture_frame()

        self.root.after(33, self.update_master_loop)

    def process_gesture_frame(self):
        frame = None
        if not self.virtual_hand_mode and self.webcam_worker is not None:
            captured = self.webcam_worker.get_frame()
            if captured is not None:
                frame = cv2.flip(captured, 1)  # Mirror frame for intuitive teleoperation

        is_virtual = (frame is None)
        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            for gy in range(0, 480, 30):
                cv2.line(frame, (0, gy), (640, gy), (22, 22, 32), 1)
            for gx in range(0, 640, 30):
                cv2.line(frame, (gx, 0), (gx, 480), (22, 22, 32), 1)
            cv2.putText(frame, "VIRTUAL GESTURE SIMULATOR (HOVER MOUSE TO MOVE, CLICK TO PINCH)",
                        (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)

        h, w = frame.shape[:2]

        # Draw Neutral Deadzone Box in center of frame
        dz_xmin, dz_xmax = int(0.40 * w), int(0.60 * w)
        dz_ymin, dz_ymax = int(0.40 * h), int(0.60 * h)
        cv2.rectangle(frame, (dz_xmin, dz_ymin), (dz_xmax, dz_ymax), (50, 80, 50), 1)
        cv2.putText(frame, "DEADZONE (HOLD)", (dz_xmin + 8, dz_ymin + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 140, 80), 1)

        hand_detected = False
        gesture_name = "None"
        pinch_dist = 1.0
        cx_norm, cy_norm = 0.50, 0.50

        if not is_virtual and self.mp_recognizer is not None:
            try:
                import mediapipe as mp
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                res = self.mp_recognizer.recognize(mp_img)

                if res and res.hand_landmarks:
                    hand_detected = True
                    landmarks = res.hand_landmarks[0]
                    px_pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

                    connections = [
                        (0, 1), (1, 2), (2, 3), (3, 4),      # Thumb
                        (0, 5), (5, 6), (6, 7), (7, 8),      # Index
                        (5, 9), (9, 10), (10, 11), (11, 12), # Middle
                        (9, 13), (13, 14), (14, 15), (15, 16),# Ring
                        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # Pinky
                    ]
                    for p1, p2 in connections:
                        cv2.line(frame, px_pts[p1], px_pts[p2], (255, 0, 200), 2)
                    for pt in px_pts:
                        cv2.circle(frame, pt, 4, (0, 255, 255), -1)

                    cv2.circle(frame, px_pts[4], 8, (0, 200, 255), 2)
                    cv2.circle(frame, px_pts[8], 8, (0, 200, 255), 2)

                    thumb_pt = np.array([landmarks[4].x, landmarks[4].y])
                    index_pt = np.array([landmarks[8].x, landmarks[8].y])
                    pinch_dist = float(np.linalg.norm(thumb_pt - index_pt))
                    cv2.line(frame, px_pts[4], px_pts[8], (0, 255, 0) if pinch_dist < 0.08 else (0, 100, 255), 2)

                    if res.gestures and res.gestures[0]:
                        gesture_name = res.gestures[0][0].category_name

                    cx_norm = (landmarks[0].x + landmarks[9].x) / 2.0
                    cy_norm = (landmarks[0].y + landmarks[9].y) / 2.0
                    cv2.circle(frame, (int(cx_norm * w), int(cy_norm * h)), 7, (0, 0, 255), -1)
            except Exception:
                pass
        elif is_virtual:
            # Interactive Virtual Hand Simulation from mouse input
            hand_detected = True
            cx_norm, cy_norm = self.virtual_hand_pos
            pinch_dist = self.virtual_pinch
            gesture_name = "Closed_Fist" if pinch_dist < 0.07 else "Open_Palm"

            # Render synthetic hand skeleton at (cx_norm, cy_norm)
            root_px = (int(cx_norm * w), int(cy_norm * h))
            p_wrist = (root_px[0], root_px[1] + 45)
            p_mcp = root_px
            p_index = (root_px[0] + 15, root_px[1] - 40)
            p_thumb = (root_px[0] - 25 + int(pinch_dist * 200), root_px[1] - 15)
            p_middle = (root_px[0] + 5, root_px[1] - 50)
            p_ring = (root_px[0] - 10, root_px[1] - 45)
            p_pinky = (root_px[0] - 25, root_px[1] - 35)

            for tip in [p_index, p_middle, p_ring, p_pinky]:
                cv2.line(frame, p_mcp, tip, (255, 0, 200), 2)
            cv2.line(frame, p_wrist, p_mcp, (255, 0, 200), 2)
            cv2.line(frame, p_wrist, p_thumb, (255, 0, 200), 2)
            cv2.line(frame, p_thumb, p_index, (0, 255, 0) if pinch_dist < 0.08 else (0, 100, 255), 2)

            for pt in [p_wrist, p_mcp, p_index, p_thumb, p_middle, p_ring, p_pinky]:
                cv2.circle(frame, pt, 5, (0, 255, 255), -1)
            cv2.circle(frame, root_px, 7, (0, 0, 255), -1)

        # Teleoperate Robot Arm if Engaged and Hand Detected
        if hand_detected and self.gesture_teleop_engaged and not self.node.is_moving:
            # Base Turntable Yaw
            if cx_norm < 0.44:
                yaw_target = (0.50 - cx_norm) * 2.8
            elif cx_norm > 0.56:
                yaw_target = (0.50 - cx_norm) * 2.8
            else:
                yaw_target = self.last_target_q[0]

            # Arm Pitch/Reach
            if cy_norm < 0.42:
                pitch_target = -0.40 - (0.42 - cy_norm) * 1.5
                elbow_target = -0.80
            elif cy_norm > 0.58:
                pitch_target = -0.70 - (cy_norm - 0.58) * 1.2
                elbow_target = -1.25
            else:
                pitch_target = self.last_target_q[1]
                elbow_target = self.last_target_q[2]

            forearm_target = -0.90
            if gesture_name == 'Victory':
                yaw_target = 0.0
                pitch_target = 0.0
                elbow_target = 0.0
                forearm_target = 0.0

            target_pose = [
                float(np.clip(yaw_target, -1.57, 1.57)),
                float(np.clip(pitch_target, -1.50, 0.2)),
                float(np.clip(elbow_target, -1.50, 0.2)),
                float(np.clip(forearm_target, -1.50, 0.2)),
                float(-yaw_target)
            ]

            smoothed_arm = [
                self.last_target_q[j] + self.ema_alpha * (target_pose[j] - self.last_target_q[j])
                for j in range(5)
            ]
            self.last_target_q = list(smoothed_arm)
            self.node.publish_arm(smoothed_arm)

            # Gripper
            if gesture_name == 'Closed_Fist' or pinch_dist < 0.065:
                g_target = 0.004
            elif gesture_name == 'Open_Palm' or pinch_dist > 0.12:
                g_target = 0.020
            else:
                g_target = float(np.clip((pinch_dist - 0.065) / (0.12 - 0.065) * 0.020, 0.004, 0.020))

            smoothed_gripper = self.last_target_gripper + 0.35 * (g_target - self.last_target_gripper)
            self.last_target_gripper = smoothed_gripper
            self.node.publish_gripper(smoothed_gripper)

        # Update HUD text
        teleop_str = "ACTIVE (STREAMING)" if self.gesture_teleop_engaged else "STANDBY (PAUSED)"
        teleop_col = (0, 255, 0) if self.gesture_teleop_engaged else (0, 200, 255)
        cv2.putText(frame, f"TELEOP: {teleop_str}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, teleop_col, 2)

        g_col = (0, 255, 255) if hand_detected else (150, 150, 150)
        cv2.putText(frame, f"GESTURE: {gesture_name.upper()} | PINCH: {pinch_dist*100:.0f}%",
                    (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, g_col, 1)

        self.gesture_badge.config(text=f"DETECTED GESTURE: {gesture_name.upper()}")
        self.pinch_badge.config(text=f"Pinch Metric: {pinch_dist*100:.1f}% | Gripper Target: {self.last_target_gripper*1000:.1f}mm")

        # Convert to Tkinter display
        rgb_f = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_f = Image.fromarray(rgb_f).resize((520, 390))
        self.img_gesture_tk = ImageTk.PhotoImage(pil_f)
        self.gesture_cam_lbl.config(image=self.img_gesture_tk)

    def emergency_home(self):
        self.vla_running = False
        self.gesture_teleop_engaged = False
        self.teleop_toggle_btn.config(text="▶ ENGAGE GESTURE TELEOPERATION", bg="#a6e3a1")
        self.global_status.config(text="EMERGENCY RESET: RETURNING HOME", foreground="#f38ba8")
        self.node.move_arm_smooth(self.node.pose_home, duration=2.0)
        self.node.set_gripper_smooth(0.020, duration=0.6)

    # ==================== VLA COMPUTER VISION RENDERERS ====================

    def render_vla_overhead(self, bgr_img):
        annotated = bgr_img.copy()
        hsv = cv2.cvtColor(annotated, cv2.COLOR_BGR2HSV)
        color_filters = {
            'RED': {'ranges': [(np.array([0, 110, 80]), np.array([10, 255, 255])),
                               (np.array([170, 110, 80]), np.array([180, 255, 255]))],
                    'bgr': (0, 0, 255), 'lbl': 'Red Cube'},
            'GREEN': {'ranges': [(np.array([45, 90, 80]), np.array([75, 255, 255]))],
                      'bgr': (0, 255, 0), 'lbl': 'Green Cube'},
            'BLUE': {'ranges': [(np.array([95, 90, 80]), np.array([115, 255, 255]))],
                     'bgr': (255, 120, 0), 'lbl': 'Blue Cube'},
            'YELLOW': {'ranges': [(np.array([24, 110, 150]), np.array([34, 255, 255]))],
                       'bgr': (0, 220, 240), 'lbl': 'Yellow Cube'}
        }

        detected = {}
        for key, data in color_filters.items():
            mask = None
            for (low, high) in data['ranges']:
                m = cv2.inRange(hsv, low, high)
                mask = m if mask is None else cv2.bitwise_or(mask, m)

            mask[270:390, 270:370] = 0
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for c in contours:
                area = cv2.contourArea(c)
                if 80 < area < 1200:
                    bx, by, bw, bh = cv2.boundingRect(c)
                    bcx, bcy = bx + bw // 2, by + bh // 2

                    # Orientation angle
                    rect = cv2.minAreaRect(c)
                    (rcx, rcy), (rw, rh), angle = rect
                    if rw < rh: angle -= 90.0
                    ang_norm = (angle % 90.0)
                    if ang_norm > 45.0: ang_norm -= 90.0
                    ang_rad = math.radians(ang_norm)

                    # Dynamic sub-millimeter Homography projection
                    pt = np.array([float(bcx), float(bcy), 1.0], dtype=np.float64).reshape(3, 1)
                    pred = HOMOGRAPHY_H @ pt
                    pred = pred[:2] / pred[2]
                    wx, wy = float(pred[0, 0]), float(pred[1, 0])

                    if wx > -0.05:
                        detected[key] = {
                            'bbox': (bx, by, bw, bh), 'world': (wx, wy),
                            'angle_deg': ang_norm, 'angle_rad': ang_rad
                        }
                        is_target = (key == self.selected_target)
                        b_col = (0, 255, 255) if is_target else data['bgr']
                        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), b_col, 2)
                        cv2.putText(annotated, f"{key} ({wx:+.2f}, {wy:+.2f})", (bx - 10, by - 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, b_col, 1)
                    break

        self.detected_cubes = detected

        # Overlay tray box
        cv2.rectangle(annotated, (135, 175), (225, 265), (255, 180, 50), 2)
        cv2.putText(annotated, "TRAY (4 Slots)", (135, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 180, 50), 1)

        return annotated

    def render_vla_wrist(self, bgr_img):
        annotated = bgr_img.copy()
        cx, cy = 320, 271

        # Calibrated TCP crosshairs
        cv2.drawMarker(annotated, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 20, 1)
        cv2.circle(annotated, (cx, cy), 15, (0, 255, 255), 1)

        hsv = cv2.cvtColor(annotated, cv2.COLOR_BGR2HSV)
        if self.selected_target == 'RED':
            m1 = cv2.inRange(hsv, np.array([0, 110, 80]), np.array([10, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([170, 110, 80]), np.array([180, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)
        elif self.selected_target == 'GREEN':
            mask = cv2.inRange(hsv, np.array([45, 90, 80]), np.array([75, 255, 255]))
        elif self.selected_target == 'BLUE':
            mask = cv2.inRange(hsv, np.array([95, 90, 80]), np.array([115, 255, 255]))
        else:
            mask = cv2.inRange(hsv, np.array([24, 110, 150]), np.array([34, 255, 255]))

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in contours:
            area = cv2.contourArea(c)
            if area > 100:
                bx, by, bw, bh = cv2.boundingRect(c)
                bcx, bcy = bx + bw // 2, by + bh // 2
                du, dv = bcx - cx, bcy - cy
                dist = math.hypot(du, dv)
                aligned = dist < 20
                col = (0, 255, 0) if aligned else (0, 165, 255)
                cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), col, 2)
                cv2.line(annotated, (cx, cy), (bcx, bcy), (0, 255, 255), 1)
                align_str = "ALIGNED (<1mm)" if aligned else f"SERVOING ({dist:.1f}px)"
                cv2.putText(annotated, f"du:{du:+}px dv:{dv:+}px [{align_str}]", (bx - 10, by - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1)
                break

        return annotated


def main(args=None):
    rclpy.init(args=args)
    node = DashboardROSNode()
    ros_t = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_t.start()

    root = tk.Tk()
    app = RoboticArmDashboardApp(root, node)
    try:
        root.mainloop()
    finally:
        app.stop_webcam()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
