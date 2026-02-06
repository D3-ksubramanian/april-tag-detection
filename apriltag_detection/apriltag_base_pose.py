#!/usr/bin/env python3
"""
AprilTag Detection with TF Broadcasting
Opens camera directly, applies calibration, detects AprilTags,
and publishes their pose as TF frames relative to base_link.
"""

import os
os.environ['DISPLAY'] = ':0'

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster, Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException
from scipy.spatial.transform import Rotation
import numpy as np
import cv2
import yaml
import argparse
import time

try:
    from dt_apriltags import Detector as AprilTagDetector
except ImportError:
    print("ERROR: dt_apriltags not installed. Install with: pip3 install dt-apriltags")
    exit(1)


class AprilTagTFPublisher(Node):
    def __init__(self, cal_file, hand_eye_file, tag_size=0.16515, device='/dev/video0'):
        super().__init__('apriltag_tf_publisher')

        self.tag_size = tag_size
        self.tf_broadcaster = TransformBroadcaster(self)

        # TF buffer and listener for getting robot pose
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Load calibrations
        self.load_camera_calibration(cal_file)
        self.load_hand_eye_calibration(hand_eye_file)

        # Open camera (try device path, then integer index as fallback)
        self.cap = cv2.VideoCapture(device)
        if not self.cap.isOpened():
            self.get_logger().warn(f'Failed to open {device}, trying index 0...')
            self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.get_logger().error(f'Failed to open camera')
            raise RuntimeError(f'Cannot open camera')
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Read one frame to get actual capture resolution
        ret, test_frame = self.cap.read()
        if not ret:
            raise RuntimeError('Cannot read from camera')
        cap_h, cap_w = test_frame.shape[:2]
        self.get_logger().info(f'Camera capture resolution: {cap_w}x{cap_h}')

        # Scale camera matrix to match capture resolution
        scale_x = cap_w / self.cal_width
        scale_y = cap_h / self.cal_height
        self.scaled_camera_matrix = self.camera_matrix.copy()
        self.scaled_camera_matrix[0, 0] *= scale_x  # fx
        self.scaled_camera_matrix[0, 2] *= scale_x  # cx
        self.scaled_camera_matrix[1, 1] *= scale_y  # fy
        self.scaled_camera_matrix[1, 2] *= scale_y  # cy

        self.get_logger().info(f'Calibration resolution: {self.cal_width}x{self.cal_height}')
        self.get_logger().info(f'Scale factors: x={scale_x:.3f}, y={scale_y:.3f}')
        self.get_logger().info(f'Scaled fx={self.scaled_camera_matrix[0,0]:.1f}, '
                               f'fy={self.scaled_camera_matrix[1,1]:.1f}, '
                               f'cx={self.scaled_camera_matrix[0,2]:.1f}, '
                               f'cy={self.scaled_camera_matrix[1,2]:.1f}')

        # Compute undistortion maps for the scaled resolution
        self.new_camera_matrix, self.roi = cv2.getOptimalNewCameraMatrix(
            self.scaled_camera_matrix, self.dist_coeffs, (cap_w, cap_h), 0, (cap_w, cap_h)
        )
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.scaled_camera_matrix, self.dist_coeffs, None,
            self.new_camera_matrix, (cap_w, cap_h), cv2.CV_16SC2
        )

        self.get_logger().info(f'Undistorted fx={self.new_camera_matrix[0,0]:.1f}, '
                               f'fy={self.new_camera_matrix[1,1]:.1f}, '
                               f'cx={self.new_camera_matrix[0,2]:.1f}, '
                               f'cy={self.new_camera_matrix[1,2]:.1f}')

        # Initialize AprilTag detector
        self.detector = AprilTagDetector(
            families='tag36h11',
            nthreads=4,
            quad_decimate=2.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
            debug=0
        )

        # Create OpenCV window
        cv2.namedWindow('AprilTag Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('AprilTag Detection', 960, 540)

        # Timer to process frames
        self.timer = self.create_timer(1.0 / 15.0, self.process_frame)  # 15 Hz
        self.frame_count = 0

        self.get_logger().info(f'AprilTag TF Publisher initialized (tag_size={tag_size}m)')
        self.get_logger().info('Publishing TF: base_link -> apriltag')

    def load_camera_calibration(self, cal_file):
        """Load camera intrinsic calibration"""
        with open(cal_file, 'r') as f:
            cal_data = yaml.safe_load(f)

        self.camera_matrix = np.array(cal_data['camera_matrix']['data']).reshape(3, 3)
        self.dist_coeffs = np.array(cal_data['distortion_coefficients']['data'])
        self.cal_width = cal_data['image_width']
        self.cal_height = cal_data['image_height']

        self.get_logger().info(f'✓ Loaded camera calibration from {cal_file}')

    def load_hand_eye_calibration(self, hand_eye_file):
        """Load hand-eye calibration (T_cam2gripper)"""
        with open(hand_eye_file, 'r') as f:
            he_data = yaml.safe_load(f)

        T_data = he_data['T_cam2gripper']['data']
        rows = he_data['T_cam2gripper']['rows']
        cols = he_data['T_cam2gripper']['cols']
        self.T_cam2gripper = np.array(T_data).reshape(rows, cols)

        self.get_logger().info(f'✓ Loaded hand-eye calibration from {hand_eye_file}')
        self.get_logger().info(f'  T_cam2gripper translation: {self.T_cam2gripper[:3, 3]}')

    def process_frame(self):
        """Capture, undistort, detect, transform, publish"""
        ret, frame = self.cap.read()
        if not ret:
            return

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Undistort
        gray_undist = cv2.remap(gray, self.map1, self.map2, cv2.INTER_LINEAR)
        color_undist = cv2.remap(frame, self.map1, self.map2, cv2.INTER_LINEAR)

        # Use new_camera_matrix for pose estimation (matches undistorted image)
        camera_params = [
            self.new_camera_matrix[0, 0],  # fx
            self.new_camera_matrix[1, 1],  # fy
            self.new_camera_matrix[0, 2],  # cx
            self.new_camera_matrix[1, 2]   # cy
        ]

        detections = self.detector.detect(
            gray_undist,
            estimate_tag_pose=True,
            camera_params=camera_params,
            tag_size=self.tag_size
        )

        # Draw detections
        for det in detections:
            corners = det.corners.astype(int)
            for i in range(4):
                pt1 = tuple(corners[i])
                pt2 = tuple(corners[(i + 1) % 4])
                cv2.line(color_undist, pt1, pt2, (0, 255, 0), 2)
            center = det.center.astype(int)
            cv2.circle(color_undist, tuple(center), 5, (0, 0, 255), -1)
            cv2.putText(color_undist, f'ID:{det.tag_id}',
                        (center[0] - 20, center[1] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.imshow('AprilTag Detection', color_undist)
        cv2.waitKey(1)

        if not detections:
            return

        # Process first detection
        det = detections[0]
        t_cam = det.pose_t.flatten()
        R_cam = det.pose_R

        self.frame_count += 1
        if self.frame_count % 30 == 1:
            self.get_logger().info(f'Tag in CAMERA frame: X={t_cam[0]:.4f}, Y={t_cam[1]:.4f}, Z={t_cam[2]:.4f}')

        # T_cam_tag: tag pose in camera frame
        T_cam_tag = np.eye(4)
        T_cam_tag[:3, :3] = R_cam
        T_cam_tag[:3, 3] = t_cam

        # Get current robot pose: base_link -> tool0
        try:
            tf_stamped = self.tf_buffer.lookup_transform(
                'base_link', 'tool0',
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.1)
            )
            T_base_tool0 = np.eye(4)
            T_base_tool0[0, 3] = tf_stamped.transform.translation.x
            T_base_tool0[1, 3] = tf_stamped.transform.translation.y
            T_base_tool0[2, 3] = tf_stamped.transform.translation.z
            q = tf_stamped.transform.rotation
            T_base_tool0[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            self.get_logger().warn(f'Cannot get robot pose: {e}')
            return

        # Eye-in-hand: T_base_tag = T_base_tool0 * T_cam2gripper * T_cam_tag
        T_base_tag = T_base_tool0 @ self.T_cam2gripper @ T_cam_tag

        # Offset: tag sits on a 5mm plate, subtract to get table surface Z
        T_base_tag[2, 3] -= 0.005

        position = T_base_tag[:3, 3]
        rotation_matrix = T_base_tag[:3, :3]
        rot = Rotation.from_matrix(rotation_matrix)
        quat = rot.as_quat()  # [x, y, z, w]
        euler = rot.as_euler('xyz', degrees=True)

        # Publish TF
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'base_link'
        t.child_frame_id = 'apriltag'
        t.transform.translation.x = float(position[0])
        t.transform.translation.y = float(position[1])
        t.transform.translation.z = float(position[2])
        t.transform.rotation.x = float(quat[0])
        t.transform.rotation.y = float(quat[1])
        t.transform.rotation.z = float(quat[2])
        t.transform.rotation.w = float(quat[3])
        self.tf_broadcaster.sendTransform(t)

        # Print
        print(f"\rTag {det.tag_id} base_link: "
              f"X={position[0]:+.4f} Y={position[1]:+.4f} Z={position[2]:+.4f}  "
              f"euler: [{euler[0]:.1f}, {euler[1]:.1f}, {euler[2]:.1f}]", end='  ')

    def destroy_node(self):
        if self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main():
    import sys
    
    rclpy.init(args=sys.argv)
    
    # Strip ROS args before parsing with argparse
    try:
        from rclpy.utilities import remove_ros_args
        clean_args = remove_ros_args(sys.argv)[1:]  # skip script name
    except ImportError:
        clean_args = sys.argv[1:]
    
    parser = argparse.ArgumentParser(description='AprilTag Detection with TF Broadcasting')
    parser.add_argument('--cal_file', type=str, required=True,
                        help='Path to camera calibration YAML file')
    parser.add_argument('--hand_eye', type=str, required=True,
                        help='Path to hand-eye calibration YAML file')
    parser.add_argument('--tag_size', type=float, default=0.16515,
                        help='AprilTag size in meters (default: 0.16515)')
    parser.add_argument('--device', type=str, default='/dev/video0',
                        help='Camera device (default: /dev/video0)')

    args = parser.parse_args(clean_args)
    cal_file = os.path.expanduser(args.cal_file)
    hand_eye = os.path.expanduser(args.hand_eye)
    device = os.path.expanduser(args.device)
    node = AprilTagTFPublisher(cal_file, hand_eye, args.tag_size, device)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
