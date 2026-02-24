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
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster, Buffer, TransformListener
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
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)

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
            quad_decimate=1.0,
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

        # Publish static TF: tool0 -> camera_optical_frame
        # In this codebase T_cam2gripper is used as T_tool0_cam (camera pose in tool0 frame)
        # as seen in: T_base_tag = T_base_tool0 @ T_cam2gripper @ T_cam_tag
        cam_pos = self.T_cam2gripper[:3, 3]
        cam_quat = Rotation.from_matrix(self.T_cam2gripper[:3, :3]).as_quat()  # [x,y,z,w]

        self.static_broadcaster = StaticTransformBroadcaster(self)
        st = TransformStamped()
        st.header.stamp = self.get_clock().now().to_msg()
        st.header.frame_id = 'tool0'
        st.child_frame_id = 'camera_optical_frame'
        st.transform.translation.x = float(cam_pos[0])
        st.transform.translation.y = float(cam_pos[1])
        st.transform.translation.z = float(cam_pos[2])
        st.transform.rotation.x = float(cam_quat[0])
        st.transform.rotation.y = float(cam_quat[1])
        st.transform.rotation.z = float(cam_quat[2])
        st.transform.rotation.w = float(cam_quat[3])
        self.static_broadcaster.sendTransform(st)
        self.get_logger().info(f'  Published static TF: tool0 -> camera_optical_frame')

    def solvepnp_tag(self, corners_2d):
        """Estimate tag pose using cv2.solvePnP with full distortion model.
        This handles distortion analytically instead of relying on image warping."""
        half = self.tag_size / 2.0
        # 3D tag corners in tag frame (Z=0 plane), matching dt_apriltags corner order:
        # bottom-left (-,-), bottom-right (+,-), top-right (+,+), top-left (-,+)
        obj_pts = np.array([
            [-half, -half, 0.0],
            [ half, -half, 0.0],
            [ half,  half, 0.0],
            [-half,  half, 0.0],
        ], dtype=np.float64)

        img_pts = corners_2d.astype(np.float64)

        # Use IPPE_SQUARE - specifically designed for square planar markers
        success, rvec, tvec = cv2.solvePnP(
            obj_pts, img_pts,
            self.camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not success:
            return None, None

        R_cam, _ = cv2.Rodrigues(rvec)
        t_cam = tvec.flatten()
        return R_cam, t_cam

    def process_frame(self):
        """Capture, detect in raw image, estimate pose with full distortion model, transform, publish"""
        ret, frame = self.cap.read()
        if not ret:
            return

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect tags in RAW image (no undistortion) - detection is robust to moderate distortion
        # Use scaled_camera_matrix for dt_apriltags detection (just for tag finding, not pose)
        camera_params = [
            self.scaled_camera_matrix[0, 0],  # fx
            self.scaled_camera_matrix[1, 1],  # fy
            self.scaled_camera_matrix[0, 2],  # cx
            self.scaled_camera_matrix[1, 2]   # cy
        ]

        detections = self.detector.detect(
            gray,
            estimate_tag_pose=True,
            camera_params=camera_params,
            tag_size=self.tag_size
        )

        # Undistort color frame for display only
        color_undist = cv2.remap(frame, self.map1, self.map2, cv2.INTER_LINEAR)

        # Draw detections on undistorted display
        for det in detections:
            # Map raw corners to undistorted image for drawing
            raw_corners = det.corners.reshape(-1, 1, 2).astype(np.float64)
            undist_corners = cv2.undistortPoints(
                raw_corners, self.scaled_camera_matrix, self.dist_coeffs,
                P=self.new_camera_matrix
            ).reshape(-1, 2).astype(int)
            for i in range(4):
                pt1 = tuple(undist_corners[i])
                pt2 = tuple(undist_corners[(i + 1) % 4])
                cv2.line(color_undist, pt1, pt2, (0, 255, 0), 2)
            raw_center = det.center.reshape(1, 1, 2).astype(np.float64)
            undist_center = cv2.undistortPoints(
                raw_center, self.scaled_camera_matrix, self.dist_coeffs,
                P=self.new_camera_matrix
            ).reshape(2).astype(int)
            cv2.circle(color_undist, tuple(undist_center), 5, (0, 0, 255), -1)
            cv2.putText(color_undist, f'ID:{det.tag_id}',
                        (undist_center[0] - 20, undist_center[1] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        if not detections:
            cv2.imshow('AprilTag Detection', color_undist)
            cv2.waitKey(1)
            return

        # Process first detection
        det = detections[0]

        self.frame_count += 1

        # ── cornerSubPix refinement on raw corners ──────────────────────────
        raw_corners = det.corners.astype(np.float32).reshape(-1, 1, 2)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
        refined_corners = cv2.cornerSubPix(gray, raw_corners, (5, 5), (-1, -1), criteria)
        refined_corners_2d = refined_corners.reshape(-1, 2).astype(np.float64)

        # ── Method A: dt_apriltags library pose (uses unrefined corners internally) ──
        t_lib = det.pose_t.flatten()
        R_lib = det.pose_R

        # Ray-cast XY with library Z for position
        center_px = det.center.reshape(1, 1, 2).astype(np.float64)
        ray_norm = cv2.undistortPoints(
            center_px, self.scaled_camera_matrix, self.dist_coeffs
        )
        ray_cam = np.array([ray_norm[0, 0, 0], ray_norm[0, 0, 1], 1.0])
        Z_lib = t_lib[2]
        t_raycast = ray_cam * Z_lib

        # ── Method B: cv2.solvePnP with cornerSubPix-refined corners ──────────
        half = self.tag_size / 2.0
        obj_pts = np.array([
            [-half, -half, 0.0],
            [ half, -half, 0.0],
            [ half,  half, 0.0],
            [-half,  half, 0.0],
        ], dtype=np.float64)

        # SQPNP: globally optimal, no two-solution ambiguity unlike IPPE_SQUARE
        pnp_ok, rvec_pnp, tvec_pnp = cv2.solvePnP(
            obj_pts, refined_corners_2d,
            self.scaled_camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_SQPNP
        )
        if pnp_ok:
            # RefineLM returns (rvec, tvec) — not (ok, rvec, tvec)
            rvec_pnp, tvec_pnp = cv2.solvePnPRefineLM(
                obj_pts, refined_corners_2d,
                self.scaled_camera_matrix, self.dist_coeffs,
                rvec_pnp, tvec_pnp
            )
        t_pnp = None
        R_pnp = None
        t_pnp_raycast = None
        if pnp_ok:
            R_pnp, _ = cv2.Rodrigues(rvec_pnp)
            t_pnp = tvec_pnp.flatten()
            # Ray-cast XY for pnp too (use refined center from mean of refined corners)
            refined_center = refined_corners_2d.mean(axis=0).reshape(1, 1, 2)
            ray_norm_pnp = cv2.undistortPoints(
                refined_center, self.scaled_camera_matrix, self.dist_coeffs
            )
            ray_cam_pnp = np.array([ray_norm_pnp[0, 0, 0], ray_norm_pnp[0, 0, 1], 1.0])
            t_pnp_raycast = ray_cam_pnp * t_pnp[2]

        # ── Use library pose as primary (most stable for near-top-down) ──────
        R_cam = R_lib
        t_raycast_use = t_raycast  # ray-cast XY + library Z

        if self.frame_count % 30 == 1:
            lib_euler = Rotation.from_matrix(R_lib).as_euler('xyz', degrees=True)
            self.get_logger().info(
                f'[LIB ] R=[{lib_euler[0]:.1f},{lib_euler[1]:.1f},{lib_euler[2]:.1f}]° '
                f't=[{t_lib[0]*1000:.1f},{t_lib[1]*1000:.1f},{t_lib[2]*1000:.1f}]mm (cam)'
            )
            if pnp_ok:
                pnp_euler = Rotation.from_matrix(R_pnp).as_euler('xyz', degrees=True)
                self.get_logger().info(
                    f'[PNP ] R=[{pnp_euler[0]:.1f},{pnp_euler[1]:.1f},{pnp_euler[2]:.1f}]° '
                    f't=[{t_pnp[0]*1000:.1f},{t_pnp[1]*1000:.1f},{t_pnp[2]*1000:.1f}]mm (cam)'
                )
                dr = np.abs(lib_euler - pnp_euler)
                dt_mm = np.abs(t_lib - t_pnp) * 1000
                self.get_logger().info(
                    f'[DIFF] dR=[{dr[0]:.1f},{dr[1]:.1f},{dr[2]:.1f}]° '
                    f'dt=[{dt_mm[0]:.1f},{dt_mm[1]:.1f},{dt_mm[2]:.1f}]mm'
                )

        # T_cam_tag: primary rotation + ray-cast XY + library Z
        T_cam_tag = np.eye(4)
        T_cam_tag[:3, :3] = R_cam
        T_cam_tag[:3, 3] = t_raycast_use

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
            cv2.imshow('AprilTag Detection', color_undist)
            cv2.waitKey(1)
            return

        # Eye-in-hand: T_base_tag = T_base_tool0 * T_cam2gripper * T_cam_tag
        T_base_tag = T_base_tool0 @ self.T_cam2gripper @ T_cam_tag

        # Tag is now at 0mm height (flush with surface) - no offset needed

        # Depth info: camera position from FK (independent of solvePnP)
        T_base_cam = T_base_tool0 @ self.T_cam2gripper
        cam_pos_base = T_base_cam[:3, 3]
        # Camera optical axis in base_link (Z column of camera rotation)
        cam_z_axis = T_base_cam[:3, 2]
        if self.frame_count % 30 == 1:
            self.get_logger().info(
                f'Camera pos (FK): [{cam_pos_base[0]:.4f}, {cam_pos_base[1]:.4f}, {cam_pos_base[2]:.4f}], '
                f'cam Z height={cam_pos_base[2]:.4f}m, lib Z={t_lib[2]:.4f}m, '
                f'lib dist={np.linalg.norm(t_lib):.4f}m'
            )
            # Base-frame comparison: LIB vs PNP
            pos_lib = (T_base_tool0 @ self.T_cam2gripper @ np.append(t_raycast, 1.0))[:3]
            self.get_logger().info(
                f'[BASE-LIB] XYZ=[{pos_lib[0]*1000:.1f},{pos_lib[1]*1000:.1f},{pos_lib[2]*1000:.1f}]mm'
            )
            if pnp_ok and t_pnp_raycast is not None:
                T_cam_tag_pnp = np.eye(4)
                T_cam_tag_pnp[:3, :3] = R_pnp
                T_cam_tag_pnp[:3, 3] = t_pnp_raycast
                pos_pnp = (T_base_tool0 @ self.T_cam2gripper @ T_cam_tag_pnp)[:3, 3]
                dp = (pos_pnp - pos_lib) * 1000
                self.get_logger().info(
                    f'[BASE-PNP] XYZ=[{pos_pnp[0]*1000:.1f},{pos_pnp[1]*1000:.1f},{pos_pnp[2]*1000:.1f}]mm '
                    f'delta=[{dp[0]:.1f},{dp[1]:.1f},{dp[2]:.1f}]mm'
                )

        position = T_base_tag[:3, 3]
        rotation_matrix = T_base_tag[:3, :3]
        rot = Rotation.from_matrix(rotation_matrix)
        quat = rot.as_quat()  # [x, y, z, w]
        euler = rot.as_euler('xyz', degrees=True)

        # Overlay XYZ and RPY on video display
        xyz_text = f"XYZ: [{position[0]:+.3f}, {position[1]:+.3f}, {position[2]:+.3f}] m"
        rpy_text = f"RPY: [{euler[0]:+.1f}, {euler[1]:+.1f}, {euler[2]:+.1f}] deg"
        cv2.putText(color_undist, xyz_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(color_undist, rpy_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(color_undist, "ref: base_link", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow('AprilTag Detection', color_undist)
        cv2.waitKey(1)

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
