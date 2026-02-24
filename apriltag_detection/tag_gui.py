#!/usr/bin/env python3
"""
Qt GUI: TCP Pose + AprilTag Pose monitor (both wrt base_link).
Subscribes to TF for base_link→tool0 (TCP) and base_link→apriltag.
"""

import os
os.environ['DISPLAY'] = ':0'

import sys
import threading
import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from scipy.spatial.transform import Rotation

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QGroupBox, QGridLayout, QFrame
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject
from PyQt5.QtGui import QFont


STYLE = """
    QWidget { background-color: #1e1e2e; color: #cdd6f4; }
    QGroupBox {
        border: 1px solid #45475a;
        border-radius: 6px;
        margin-top: 8px;
        padding-top: 14px;
        font-weight: bold;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 6px;
    }
"""


class Signals(QObject):
    tcp_update = pyqtSignal(dict)
    tag_update = pyqtSignal(dict)
    tag_cam_update = pyqtSignal(dict)
    tag_lost = pyqtSignal()
    tag_cam_lost = pyqtSignal()


class TFListener(Node):
    def __init__(self, signals):
        super().__init__('pose_monitor')
        self.signals = signals
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(1.0 / 15.0, self.poll)

    def _lookup(self, parent, child):
        tf = self.tf_buffer.lookup_transform(
            parent, child, rclpy.time.Time(),
            timeout=rclpy.duration.Duration(seconds=0.05)
        )
        t = tf.transform.translation
        q = tf.transform.rotation
        rot = Rotation.from_quat([q.x, q.y, q.z, q.w])
        euler = rot.as_euler('xyz', degrees=True)
        return {
            'x': t.x, 'y': t.y, 'z': t.z,
            'roll': euler[0], 'pitch': euler[1], 'yaw': euler[2],
            'qx': q.x, 'qy': q.y, 'qz': q.z, 'qw': q.w,
        }

    def poll(self):
        # TCP (tool0)
        try:
            self.signals.tcp_update.emit(self._lookup('base_link', 'tool0'))
        except (LookupException, ConnectivityException, ExtrapolationException):
            pass

        # AprilTag wrt base_link
        try:
            self.signals.tag_update.emit(self._lookup('base_link', 'apriltag'))
        except (LookupException, ConnectivityException, ExtrapolationException):
            self.signals.tag_lost.emit()

        # AprilTag wrt camera
        try:
            self.signals.tag_cam_update.emit(self._lookup('camera_optical_frame', 'apriltag'))
        except (LookupException, ConnectivityException, ExtrapolationException):
            self.signals.tag_cam_lost.emit()


def make_pose_panel(title, accent_color):
    """Create a pose display panel. Returns (QWidget, label_dict)."""
    panel = QGroupBox(title)
    panel.setStyleSheet(f'QGroupBox {{ color: {accent_color}; }}')
    layout = QVBoxLayout(panel)
    layout.setSpacing(4)

    labels = {}

    # Status
    status = QLabel('---')
    status.setAlignment(Qt.AlignCenter)
    status.setFont(QFont('monospace', 10, QFont.Bold))
    status.setStyleSheet(
        'color: #6c7086; background-color: #313244; '
        'border-radius: 3px; padding: 4px;'
    )
    layout.addWidget(status)
    labels['status'] = status

    # Position
    pos_group = QGroupBox('Position (m)')
    pos_group.setStyleSheet('QGroupBox { color: #a6adc8; }')
    pos_grid = QGridLayout(pos_group)
    pos_grid.setSpacing(2)

    for row, (axis, color) in enumerate([('X', '#f38ba8'), ('Y', '#a6e3a1'), ('Z', '#89b4fa')]):
        ax = QLabel(f'{axis}:')
        ax.setFont(QFont('monospace', 12, QFont.Bold))
        ax.setStyleSheet(f'color: {color};')
        pos_grid.addWidget(ax, row, 0)

        val = QLabel('  ---')
        val.setFont(QFont('monospace', 16, QFont.Bold))
        val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        val.setStyleSheet('color: #cdd6f4;')
        pos_grid.addWidget(val, row, 1)

        labels[f'pos_{axis.lower()}'] = val

    layout.addWidget(pos_group)

    # Orientation
    ori_group = QGroupBox('Orientation (deg)')
    ori_group.setStyleSheet('QGroupBox { color: #a6adc8; }')
    ori_grid = QGridLayout(ori_group)
    ori_grid.setSpacing(2)

    for row, (name, key, color) in enumerate([
        ('R', 'roll', '#f38ba8'), ('P', 'pitch', '#a6e3a1'), ('Y', 'yaw', '#89b4fa')
    ]):
        nm = QLabel(f'{name}:')
        nm.setFont(QFont('monospace', 12, QFont.Bold))
        nm.setStyleSheet(f'color: {color};')
        ori_grid.addWidget(nm, row, 0)

        val = QLabel('  ---')
        val.setFont(QFont('monospace', 16, QFont.Bold))
        val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        val.setStyleSheet('color: #cdd6f4;')
        ori_grid.addWidget(val, row, 1)

        labels[f'ori_{key}'] = val

    layout.addWidget(ori_group)

    # Quaternion (compact)
    quat_group = QGroupBox('Quaternion')
    quat_group.setStyleSheet('QGroupBox { color: #585b70; }')
    quat_grid = QGridLayout(quat_group)
    quat_grid.setSpacing(1)

    for col, comp in enumerate(['qx', 'qy', 'qz', 'qw']):
        hdr = QLabel(comp.upper())
        hdr.setFont(QFont('monospace', 8))
        hdr.setAlignment(Qt.AlignCenter)
        hdr.setStyleSheet('color: #6c7086;')
        quat_grid.addWidget(hdr, 0, col)

        val = QLabel('---')
        val.setFont(QFont('monospace', 9))
        val.setAlignment(Qt.AlignCenter)
        val.setStyleSheet('color: #a6adc8;')
        quat_grid.addWidget(val, 1, col)

        labels[f'q_{comp}'] = val

    layout.addWidget(quat_group)

    return panel, labels


def update_panel(labels, data, status_text, status_color):
    labels['status'].setText(status_text)
    labels['status'].setStyleSheet(
        f'color: {status_color}; background-color: #313244; '
        'border-radius: 3px; padding: 4px;'
    )
    labels['pos_x'].setText(f'{data["x"]:+.4f}')
    labels['pos_y'].setText(f'{data["y"]:+.4f}')
    labels['pos_z'].setText(f'{data["z"]:+.4f}')
    labels['ori_roll'].setText(f'{data["roll"]:+.1f}')
    labels['ori_pitch'].setText(f'{data["pitch"]:+.1f}')
    labels['ori_yaw'].setText(f'{data["yaw"]:+.1f}')
    labels['q_qx'].setText(f'{data["qx"]:+.3f}')
    labels['q_qy'].setText(f'{data["qy"]:+.3f}')
    labels['q_qz'].setText(f'{data["qz"]:+.3f}')
    labels['q_qw'].setText(f'{data["qw"]:+.3f}')


class PoseMonitor(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Pose Monitor')
        self.setMinimumWidth(1050)
        self.setStyleSheet(STYLE)

        root = QVBoxLayout(self)
        root.setSpacing(4)

        # Side-by-side panels
        columns = QHBoxLayout()
        columns.setSpacing(8)

        self.tcp_panel, self.tcp_labels = make_pose_panel('TCP  (wrt base_link)', '#fab387')
        self.tag_panel, self.tag_labels = make_pose_panel('Tag  (wrt base_link)', '#89b4fa')
        self.tag_cam_panel, self.tag_cam_labels = make_pose_panel('Tag  (wrt camera)', '#a6e3a1')

        columns.addWidget(self.tcp_panel)
        columns.addWidget(self.tag_panel)
        columns.addWidget(self.tag_cam_panel)
        root.addLayout(columns)

    def on_tcp_update(self, data):
        update_panel(self.tcp_labels, data, 'Connected', '#a6e3a1')

    def on_tag_update(self, data):
        update_panel(self.tag_labels, data, 'Tag Detected', '#a6e3a1')

    def on_tag_cam_update(self, data):
        update_panel(self.tag_cam_labels, data, 'Tag Detected', '#a6e3a1')

    def on_tag_lost(self):
        self.tag_labels['status'].setText('Tag Lost')
        self.tag_labels['status'].setStyleSheet(
            'color: #f38ba8; background-color: #313244; '
            'border-radius: 3px; padding: 4px;'
        )

    def on_tag_cam_lost(self):
        self.tag_cam_labels['status'].setText('Tag Lost')
        self.tag_cam_labels['status'].setStyleSheet(
            'color: #f38ba8; background-color: #313244; '
            'border-radius: 3px; padding: 4px;'
        )


def main():
    rclpy.init(args=sys.argv)
    app = QApplication(sys.argv)

    signals = Signals()
    node = TFListener(signals)

    window = PoseMonitor()
    signals.tcp_update.connect(window.on_tcp_update)
    signals.tag_update.connect(window.on_tag_update)
    signals.tag_cam_update.connect(window.on_tag_cam_update)
    signals.tag_lost.connect(window.on_tag_lost)
    signals.tag_cam_lost.connect(window.on_tag_cam_lost)
    window.show()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    exit_code = app.exec_()
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
