#!/usr/bin/env python3
import math
import threading
import tkinter as tk
from tkinter import ttk

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


class RoboticArmGUI(Node):
    def __init__(self):
        super().__init__('robotic_arm_v2_gui_node')

        self.arm_pub = self.create_publisher(
            Float64MultiArray, '/arm_controller/commands', 10
        )
        self.gripper_pub = self.create_publisher(
            Float64MultiArray, '/gripper_controller/commands', 10
        )

        # (joint_name, min_rad, max_rad, default_start_rad)
        self.arm_joints = [
            ('turntable_joint', -3.14, 3.14, 0.0),
            ('shoulder_joint', -1.57, 1.57, 0.0),
            ('elbow_joint', -1.57, 1.57, 0.0),
            ('forearm_joint', -1.57, 1.57, 0.0),
            ('box_rotate_joint', -1.57, 1.57, 0.0),
        ]
        self.gripper_joint = ('left_finger_joint', 0.0, 0.022, 0.020)

        self.dither_toggle = 1.0
        self.get_logger().info('Robotic Arm V2 Control Panel Started!')

    def publish_arm_positions(self, positions):
        self.dither_toggle *= -1.0
        eps = 1e-5 * self.dither_toggle

        msg = Float64MultiArray()
        msg.data = [float(p) + eps for p in positions]
        self.arm_pub.publish(msg)

    def publish_gripper_position(self, position):
        eps = 1e-6 * self.dither_toggle
        msg = Float64MultiArray()
        pos = max(0.0, float(position) + eps)
        # Actuate BOTH left and right fingers synchronously
        msg.data = [pos, pos]
        self.gripper_pub.publish(msg)


class ControlPanelApp:
    def __init__(self, root, ros_node: RoboticArmGUI):
        self.root = root
        self.node = ros_node
        self.gui_ready = False

        self.root.title("Robotic Arm V2 - Master Control (Pick & Place)")
        self.root.geometry("620x780")
        self.root.configure(bg="#1e1e2e")

        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TFrame", background="#1e1e2e")
        style.configure("TLabel", background="#1e1e2e", foreground="#cdd6f4", font=("Ubuntu", 10, "bold"))
        style.configure("Header.TLabel", background="#1e1e2e", foreground="#89b4fa", font=("Ubuntu", 13, "bold"))
        style.configure("TButton", background="#313244", foreground="#cdd6f4", font=("Ubuntu", 10, "bold"), padding=6)
        style.map("TButton", background=[("active", "#45475a")])

        self.sliders = []
        self.val_labels = []

        # --- Section 1: Turntable ---
        tt_header = ttk.Label(root, text="1. Base Turntable", style="Header.TLabel")
        tt_header.pack(pady=(12, 4))

        tt_frame = ttk.Frame(root, padding=10)
        tt_frame.pack(fill="x", padx=15)

        tt_row = ttk.Frame(tt_frame)
        tt_row.pack(fill="x", pady=4)
        ttk.Label(tt_row, text="turntable_joint:", width=18).pack(side="left")
        tt_val_lbl = ttk.Label(tt_row, text="0.00 rad (0°)", width=16)
        tt_val_lbl.pack(side="right")
        self.val_labels.append(tt_val_lbl)

        tt_slider = tk.Scale(
            tt_row, from_=-3.14, to=3.14, resolution=0.01,
            orient="horizontal", bg="#313244", fg="#f9e2af",
            highlightthickness=0, troughcolor="#11111b", showvalue=False
        )
        tt_slider.set(self.node.arm_joints[0][3])
        tt_slider.configure(command=lambda val: self.on_arm_slider_change(0, val))
        tt_slider.pack(side="left", fill="x", expand=True, padx=8)
        self.sliders.append(tt_slider)

        tt_btn_row = ttk.Frame(tt_frame)
        tt_btn_row.pack(fill="x", pady=4)
        ttk.Button(tt_btn_row, text="◀ -5°", command=lambda: self.step_turntable(-0.087)).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(tt_btn_row, text="0°", command=lambda: self.set_single_joint(0, 0.0)).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(tt_btn_row, text="+5° ▶", command=lambda: self.step_turntable(0.087)).pack(side="left", expand=True, fill="x", padx=4)

        # --- Section 2: Arm Servos ---
        servo_header = ttk.Label(root, text="2. Arm Servos", style="Header.TLabel")
        servo_header.pack(pady=(12, 4))

        arm_frame = ttk.Frame(root, padding=10)
        arm_frame.pack(fill="x", padx=15)

        for idx in range(1, len(self.node.arm_joints)):
            j_name, min_val, max_val, start_val = self.node.arm_joints[idx]
            row = ttk.Frame(arm_frame)
            row.pack(fill="x", pady=6)

            ttk.Label(row, text=f"{j_name}:", width=22).pack(side="left")
            deg = int(math.degrees(start_val))
            val_lbl = ttk.Label(row, text=f"{start_val:.2f} rad ({deg}°)", width=16)
            val_lbl.pack(side="right")
            self.val_labels.append(val_lbl)

            slider = tk.Scale(
                row, from_=min_val, to=max_val, resolution=0.01,
                orient="horizontal", bg="#313244", fg="#89b4fa",
                highlightthickness=0, troughcolor="#11111b", showvalue=False
            )
            slider.set(start_val)
            slider.configure(command=lambda val, i=idx: self.on_arm_slider_change(i, val))
            slider.pack(side="left", fill="x", expand=True, padx=8)
            self.sliders.append(slider)

        # --- Section 3: Gripper ---
        grip_header = ttk.Label(root, text="3. Gripper (Dual Finger Synchronous)", style="Header.TLabel")
        grip_header.pack(pady=(10, 2))

        grip_frame = ttk.Frame(root, padding=10)
        grip_frame.pack(fill="x", padx=15)

        ttk.Label(grip_frame, text="gripper_stroke:", width=22).pack(side="left")
        self.grip_val_lbl = ttk.Label(grip_frame, text="0.020 m (OPEN)", width=16)
        self.grip_val_lbl.pack(side="right")

        self.grip_slider = tk.Scale(
            grip_frame, from_=0.0, to=0.022, resolution=0.001,
            orient="horizontal", bg="#313244", fg="#a6e3a1",
            highlightthickness=0, troughcolor="#11111b", showvalue=False
        )
        self.grip_slider.set(self.node.gripper_joint[3])
        self.grip_slider.configure(command=self.on_gripper_slider_change)
        self.grip_slider.pack(side="left", fill="x", expand=True, padx=8)

        grip_btn_frame = ttk.Frame(root, padding=4)
        grip_btn_frame.pack(fill="x", padx=20)
        ttk.Button(grip_btn_frame, text="Open (0.020m)", command=lambda: self.set_gripper(0.020)).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(grip_btn_frame, text="Grasp Cube (0.004m)", command=lambda: self.set_gripper(0.004)).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(grip_btn_frame, text="Close (0.000m)", command=lambda: self.set_gripper(0.0)).pack(side="left", expand=True, fill="x", padx=3)

        # --- Section 4: Pick & Place Presets ---
        preset_header = ttk.Label(root, text="4. Pick & Place Presets", style="Header.TLabel")
        preset_header.pack(pady=(12, 4))

        row_basic = ttk.Frame(root, padding=2)
        row_basic.pack(fill="x", padx=25, pady=2)
        ttk.Button(
            row_basic, text="Home (Vertical)",
            command=lambda: self.apply_preset([0.0, 0.0, 0.0, 0.0, 0.0])
        ).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(
            row_basic, text="Ready (Mid Air)",
            command=lambda: self.apply_preset([-0.7854, -0.400, -0.600, -0.600, 0.7854])
        ).pack(side="left", expand=True, fill="x", padx=4)

        row_pick = ttk.Frame(root, padding=2)
        row_pick.pack(fill="x", padx=25, pady=2)
        ttk.Button(
            row_pick, text="1. Pick Hover",
            command=lambda: self.apply_preset([-0.7854, -0.7139, -1.0698, -1.3579, 0.7854])
        ).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(
            row_pick, text="2. Pick Grasp",
            command=lambda: self.apply_preset([-0.7854, -0.9277, -1.3684, -0.8455, 0.7854])
        ).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(
            row_pick, text="3. Lift Cube",
            command=lambda: self.apply_preset([-0.7854, -0.6965, -0.9332, -1.5119, 0.7854])
        ).pack(side="left", expand=True, fill="x", padx=4)

        row_place = ttk.Frame(root, padding=2)
        row_place.pack(fill="x", padx=25, pady=2)
        ttk.Button(
            row_place, text="4. Place Hover",
            command=lambda: self.apply_preset([0.7854, -0.6965, -0.9332, -1.5119, -0.7854])
        ).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(
            row_place, text="5. Place Drop",
            command=lambda: self.apply_preset([0.7854, -0.8686, -1.3351, -0.9379, -0.7854])
        ).pack(side="left", expand=True, fill="x", padx=4)

        row_auto = ttk.Frame(root, padding=4)
        row_auto.pack(fill="x", padx=25, pady=4)
        ttk.Button(
            row_auto, text="▶ Run Full Pick & Place Routine",
            command=self.trigger_auto_sequence
        ).pack(fill="x", expand=True, padx=4)

        self.gui_ready = True
        self.root.after(40, self.hold_positions_loop)

    def trigger_auto_sequence(self):
        t = threading.Thread(target=self._run_auto_sequence_thread, daemon=True)
        t.start()

    def _run_auto_sequence_thread(self):
        import time
        steps = [
            ("Open Gripper", None, 0.020, 0.5),
            ("Pick Hover", [-0.7854, -0.7139, -1.0698, -1.3579, 0.7854], None, 2.0),
            ("Pick Grasp", [-0.7854, -0.9277, -1.3684, -0.8455, 0.7854], None, 1.5),
            ("Grasp Cube", None, 0.004, 1.0),
            ("Lift Cube", [-0.7854, -0.6965, -0.9332, -1.5119, 0.7854], None, 1.5),
            ("Place Hover", [0.7854, -0.6965, -0.9332, -1.5119, -0.7854], None, 2.5),
            ("Place Drop", [0.7854, -0.8686, -1.3351, -0.9379, -0.7854], None, 1.5),
            ("Open Gripper (Release)", None, 0.020, 1.0),
            ("Place Hover", [0.7854, -0.6965, -0.9332, -1.5119, -0.7854], None, 1.5),
            ("Home", [0.0, 0.0, 0.0, 0.0, 0.0], None, 2.0),
        ]
        for name, arm_pos, grip_pos, wait_sec in steps:
            if arm_pos is not None:
                self.root.after(0, lambda p=arm_pos: self.apply_preset(p))
            if grip_pos is not None:
                self.root.after(0, lambda g=grip_pos: self.set_gripper(g))
            time.sleep(wait_sec)

    def hold_positions_loop(self):
        positions = [s.get() for s in self.sliders]
        self.node.publish_arm_positions(positions)
        self.node.publish_gripper_position(self.grip_slider.get())
        self.root.after(40, self.hold_positions_loop)

    def on_arm_slider_change(self, idx, val):
        if not self.gui_ready:
            return
        rad = float(val)
        deg = int(math.degrees(rad))
        self.val_labels[idx].config(text=f"{rad:.2f} rad ({deg}°)")
        positions = [s.get() for s in self.sliders]
        self.node.publish_arm_positions(positions)

    def on_gripper_slider_change(self, val):
        if not self.gui_ready:
            return
        pos = float(val)
        self.grip_val_lbl.config(text=f"{pos:.3f} m")
        self.node.publish_gripper_position(pos)

    def step_turntable(self, delta_rad):
        cur = self.sliders[0].get()
        new_val = max(-3.14, min(3.14, cur + delta_rad))
        self.set_single_joint(0, new_val)

    def set_single_joint(self, idx, pos):
        self.gui_ready = False
        self.sliders[idx].set(pos)
        deg = int(math.degrees(pos))
        self.val_labels[idx].config(text=f"{pos:.2f} rad ({deg}°)")
        self.gui_ready = True
        positions = [s.get() for s in self.sliders]
        self.node.publish_arm_positions(positions)

    def set_gripper(self, pos):
        self.gui_ready = False
        self.grip_slider.set(pos)
        self.grip_val_lbl.config(text=f"{pos:.3f} m")
        self.gui_ready = True
        self.node.publish_gripper_position(pos)

    def apply_preset(self, target_positions):
        self.gui_ready = False
        for idx, pos in enumerate(target_positions):
            self.sliders[idx].set(pos)
            deg = int(math.degrees(pos))
            self.val_labels[idx].config(text=f"{pos:.2f} rad ({deg}°)")
        self.gui_ready = True
        self.node.publish_arm_positions(target_positions)


def main(args=None):
    rclpy.init(args=args)
    ros_node = RoboticArmGUI()

    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    root = tk.Tk()
    app = ControlPanelApp(root, ros_node)
    try:
        root.mainloop()
    finally:
        ros_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()