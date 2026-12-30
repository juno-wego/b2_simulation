#!/usr/bin/env python3
"""MuJoCo simulator for the Unitree B2, speaking the robot's own low-level interface.

The node loads Unitree's official B2 model and exchanges exactly the messages the
real B2 does -- `unitree_go/LowState` out, `unitree_go/LowCmd` in -- so the policy
runner driving this simulator is the same code that would drive the hardware.
On top of that it publishes what the physical robot's sensor head provides and
`unitree_mujoco` does not: a raycast 3D LiDAR cloud, joint states and `/clock`.

Motor indices follow the Unitree SDK order (FR, FL, RR, RL), which is also the
actuator order of Unitree's B2 MJCF, so no remapping happens here.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

# Must precede the imports below: it puts the b2sim virtualenv on sys.path
# when the node was launched without sourcing b2_env.sh.
import b2_mujoco._venv  # noqa: F401
import mujoco
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
  qos_profile_sensor_data,
  QoSDurabilityPolicy,
  QoSHistoryPolicy,
  QoSProfile,
  QoSReliabilityPolicy,
)
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import BatteryState, CameraInfo, Image, Imu, JointState, PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from unitree_go.msg import LowCmd, LowState

from b2_mujoco.lidar import RaycastLidar
from b2_mujoco.front_camera import (
  BACK_CAMERA_OFFSET,
  BACK_CAMERA_NAME,
  CAMERA_NAME,
  FrontCameraConfig,
  LatestFrameRenderer,
  NOMINAL_CAMERA_OFFSET,
  OPTICAL_QUATERNION_XYZW,
  load_model,
)

NUM_MOTORS = 12

# Unitree SDK motor order.  Identical to the actuator order in Unitree's B2 MJCF.
JOINT_NAMES = [
  "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
  "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
  "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
  "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
FOOT_GEOM_ORDER = ("FR", "FL", "RR", "RL")


def _quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
  """MuJoCo (w, x, y, z) quaternion to roll/pitch/yaw."""
  w, x, y, z = q
  roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
  pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
  yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
  return float(roll), float(pitch), float(yaw)


class B2MujocoSim(Node):
  def __init__(self) -> None:
    super().__init__("b2_mujoco_sim")

    default_scene = str(
      Path(__file__).resolve().parents[1] / "models" / "b2_nav_scene.xml"
    )
    self.declare_parameter("scene_file", default_scene)
    self.declare_parameter("low_state_topic", "/lowstate")
    self.declare_parameter("low_cmd_topic", "/lowcmd")
    self.declare_parameter("points_topic", "/b2/points")
    self.declare_parameter("odom_topic", "/b2/odom_gt")
    self.declare_parameter("imu_topic", "/b2/imu")
    self.declare_parameter("joint_state_topic", "/b2/joint_states")
    self.declare_parameter("base_frame", "base_link")
    self.declare_parameter("lidar_frame", "b2/lidar_link")
    self.declare_parameter("odom_frame", "odom")
    self.declare_parameter("publish_clock", True)
    # Ground-truth odom->base_link TF.  Off by default: KISS-ICP owns that edge in
    # the SLAM stack, and two publishers on one edge corrupt the transform tree.
    self.declare_parameter("publish_ground_truth_tf", False)
    self.declare_parameter("lidar_offset", [0.34218, 0.0, 0.20])
    self.declare_parameter("lidar_rate_hz", 10.0)
    # ground_segmentation subscribes RELIABLE, and a best-effort publisher cannot
    # feed a reliable subscriber -- the cloud would silently never arrive.  Gazebo's
    # ros_gz_bridge publishes reliably for the same reason.
    self.declare_parameter("points_reliable", True)
    self.declare_parameter("lidar_rings", 32)
    self.declare_parameter("lidar_azimuth", 720)
    self.declare_parameter("lidar_fov_lower_deg", -30.0)
    self.declare_parameter("lidar_fov_upper_deg", 12.0)
    self.declare_parameter("lidar_range_max", 30.0)
    self.declare_parameter("state_rate_hz", 200.0)
    self.declare_parameter("battery_topic", "/b2/battery_state")
    # B2 ships a 58 V 45 Ah pack. Capacity and idle draw are the only figures
    # here that are not measured from the simulation itself; everything else
    # comes out of MuJoCo. See _publish_battery.
    self.declare_parameter("battery_wh", 2610.0)
    self.declare_parameter("battery_nominal_v", 58.0)
    self.declare_parameter("battery_idle_w", 120.0)
    self.declare_parameter("battery_efficiency", 0.75)
    self.declare_parameter("battery_start_soc", 0.92)
    # Until a controller connects there is no /lowcmd, and an unpowered 83 kg B2
    # would just collapse into a heap the stand-up script cannot recover from.
    # Hold the spawn pose instead: it stands in for the physical robot already
    # resting on its feet when you plug the controller in.
    self.declare_parameter("startup_hold_kp", 400.0)
    self.declare_parameter("startup_hold_kd", 10.0)
    self.declare_parameter("realtime_factor", 1.0)
    self.declare_parameter("viewer", True)
    self.declare_parameter("front_camera_enabled", False)
    self.declare_parameter("front_camera_width", 640)
    self.declare_parameter("front_camera_height", 480)
    self.declare_parameter("front_camera_rate_hz", 10.0)
    self.declare_parameter("front_camera_fovy", 60.0)
    self.declare_parameter("front_camera_offset", list(NOMINAL_CAMERA_OFFSET))
    self.declare_parameter("front_camera_image_topic", "/b2/front_camera/image_raw")
    self.declare_parameter("front_camera_info_topic", "/b2/front_camera/camera_info")
    self.declare_parameter("front_camera_link", "b2/front_camera_link")
    self.declare_parameter("front_camera_optical_frame", "f_oc_link")
    self._front_camera_link = self.get_parameter("front_camera_link").value
    self._front_camera_optical_frame = self.get_parameter("front_camera_optical_frame").value

    self.declare_parameter("back_camera_offset", list(BACK_CAMERA_OFFSET))
    self._back_camera_offset = None
    self._optics = {}
    self._front_camera_config = None
    if self.get_parameter("front_camera_enabled").value:
      self._back_camera_offset = tuple(self.get_parameter("back_camera_offset").value)
      self._front_camera_config = FrontCameraConfig(
        width=self.get_parameter("front_camera_width").value,
        height=self.get_parameter("front_camera_height").value,
        rate_hz=self.get_parameter("front_camera_rate_hz").value,
        fovy_deg=self.get_parameter("front_camera_fovy").value,
        offset=self.get_parameter("front_camera_offset").value,
      )

    scene_file = self.get_parameter("scene_file").value
    self.model = load_model(scene_file, self._front_camera_config, back_offset=self._back_camera_offset)
    self.data = mujoco.MjData(self.model)
    self.dt = float(self.model.opt.timestep)
    if self._front_camera_config is not None and self._front_camera_config.rate_hz > 1.0 / self.dt:
      raise ValueError("front camera rate must not exceed the physics step rate")

    key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key < 0:
      raise RuntimeError(f"{scene_file} has no 'stand' keyframe")
    mujoco.mj_resetDataKeyframe(self.model, self.data, key)
    mujoco.mj_forward(self.model, self.data)

    self._resolve_model_indices()

    self.lidar = RaycastLidar(
      num_rings=int(self.get_parameter("lidar_rings").value),
      num_azimuth=int(self.get_parameter("lidar_azimuth").value),
      fov_lower_deg=float(self.get_parameter("lidar_fov_lower_deg").value),
      fov_upper_deg=float(self.get_parameter("lidar_fov_upper_deg").value),
      range_max=float(self.get_parameter("lidar_range_max").value),
    )
    self.lidar_offset = np.asarray(
      self.get_parameter("lidar_offset").value, dtype=np.float64
    )

    # Command state, written by the /lowcmd callback and read by the physics thread.
    self._cmd_lock = threading.Lock()
    self._spawn_q = self.data.qpos[self._qpos_adr].copy()
    self._hold_kp = np.full(
      NUM_MOTORS, float(self.get_parameter("startup_hold_kp").value)
    )
    self._hold_kd = np.full(
      NUM_MOTORS, float(self.get_parameter("startup_hold_kd").value)
    )
    self._q_des = self._spawn_q.copy()
    self._dq_des = np.zeros(NUM_MOTORS)
    self._kp = np.zeros(NUM_MOTORS)
    self._kd = np.zeros(NUM_MOTORS)
    self._tau_ff = np.zeros(NUM_MOTORS)
    self._got_cmd = False

    sensor_qos = QoSProfile(
      history=QoSHistoryPolicy.KEEP_LAST,
      depth=1,
      reliability=QoSReliabilityPolicy.BEST_EFFORT,
    )

    self.low_state_pub = self.create_publisher(
      LowState, self.get_parameter("low_state_topic").value, sensor_qos
    )
    points_qos = QoSProfile(
      history=QoSHistoryPolicy.KEEP_LAST,
      depth=5,
      reliability=(
        QoSReliabilityPolicy.RELIABLE
        if self.get_parameter("points_reliable").value
        else QoSReliabilityPolicy.BEST_EFFORT
      ),
    )
    self.points_pub = self.create_publisher(
      PointCloud2, self.get_parameter("points_topic").value, points_qos
    )
    self.odom_pub = self.create_publisher(
      Odometry, self.get_parameter("odom_topic").value, sensor_qos
    )
    self.imu_pub = self.create_publisher(
      Imu, self.get_parameter("imu_topic").value, sensor_qos
    )
    self._front_camera_renderer = None
    self._front_camera_capture_enabled = self._front_camera_config is not None
    if self._front_camera_config is not None:
      self.front_image_pub = self.create_publisher(
        Image, self.get_parameter("front_camera_image_topic").value, qos_profile_sensor_data
      )
      self.front_info_pub = self.create_publisher(
        CameraInfo, self.get_parameter("front_camera_info_topic").value, qos_profile_sensor_data
      )
      self.back_image_pub = self.create_publisher(Image, "/b2/back_camera/image_raw", qos_profile_sensor_data)
      self.back_info_pub = self.create_publisher(CameraInfo, "/b2/back_camera/camera_info", qos_profile_sensor_data)
      self.rect_image_pub = self.create_publisher(Image, "/b2/front_camera/image_rect", qos_profile_sensor_data)
      self.rect_info_pub = self.create_publisher(CameraInfo, "/b2/front_camera/camera_info_rect", qos_profile_sensor_data)
      from b2_mujoco.camera_optics import load_optics
      for side, name in (("front", CAMERA_NAME), ("back", BACK_CAMERA_NAME)):
        try:
          self._optics[name] = load_optics(side, self._front_camera_config)
        except (ImportError, OSError, LookupError, ValueError, TypeError) as exc:
          self.get_logger().warning(f"{side} camera uses ideal intrinsics: {exc}")
      self._front_camera_renderer = LatestFrameRenderer(
        self.model, self._front_camera_config, self._publish_front_camera,
        back_callback=self._publish_back_camera, rect_callback=self._publish_rect_camera,
        optics=self._optics,
      )
    self.joint_pub = self.create_publisher(
      JointState, self.get_parameter("joint_state_topic").value, sensor_qos
    )
    # Latched: a control station that connects late should not sit with an
    # empty gauge until the next second ticks.
    self.battery_pub = self.create_publisher(
      BatteryState,
      self.get_parameter("battery_topic").value,
      QoSProfile(
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=1,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
      ),
    )
    self.clock_pub = (
      self.create_publisher(Clock, "/clock", 10)
      if self.get_parameter("publish_clock").value
      else None
    )

    self.create_subscription(
      LowCmd, self.get_parameter("low_cmd_topic").value, self._on_low_cmd, sensor_qos
    )

    self.tf_broadcaster = TransformBroadcaster(self)
    self.static_tf_broadcaster = StaticTransformBroadcaster(self)
    self._publish_static_tf()

    self.base_frame = self.get_parameter("base_frame").value
    self.lidar_frame = self.get_parameter("lidar_frame").value
    self.odom_frame = self.get_parameter("odom_frame").value
    self.publish_gt_tf = bool(self.get_parameter("publish_ground_truth_tf").value)

    self._state_decim = max(
      1, round(1.0 / (self.dt * float(self.get_parameter("state_rate_hz").value)))
    )
    self._lidar_decim = max(
      1, round(1.0 / (self.dt * float(self.get_parameter("lidar_rate_hz").value)))
    )
    # The pack moves slowly; 1 Hz is what the protocol asks for.
    self._battery_decim = max(1, round(1.0 / self.dt))

    self._battery_wh = float(self.get_parameter("battery_wh").value)
    self._battery_nominal_v = float(self.get_parameter("battery_nominal_v").value)
    self._battery_idle_w = float(self.get_parameter("battery_idle_w").value)
    self._battery_eff = max(0.05, float(self.get_parameter("battery_efficiency").value))
    self._battery_wh_left = self._battery_wh * float(
      self.get_parameter("battery_start_soc").value
    )
    self._battery_draw_w = 0.0

    self._viewer = None
    try:
      # GL context creation, use and cleanup all belong to the camera worker.
      # No live-state snapshots are submitted until that worker is ready.
      if self._front_camera_renderer is not None:
        self._front_camera_renderer.start()
        self.get_logger().info(
          f"B2 front/back cameras enabled on demand at {self._front_camera_config.rate_hz:g} Hz, "
          f"frame={self._front_camera_optical_frame}"
        )
      if self.get_parameter("viewer").value:
        # Bound under its own name: importing mujoco.viewer here would make
        # mujoco a local. Headless runs do not need the passive viewer.
        from mujoco import viewer as mj_viewer

        self._viewer = mj_viewer.launch_passive(
          self.model, self.data, show_left_ui=False, show_right_ui=False
        )
    except BaseException:
      # A failed viewer startup must not leave the camera context/thread alive.
      if self._front_camera_renderer is not None:
        try:
          self._front_camera_renderer.stop()
        except TimeoutError as exc:
          self.get_logger().error(str(exc))
      raise

    self._running = True
    self._thread = threading.Thread(target=self._physics_loop, daemon=True)
    self._thread.start()

    self.get_logger().info(
      f"B2 MuJoCo sim up: scene={Path(scene_file).name} dt={self.dt * 1000:.1f} ms, "
      f"LiDAR {self.lidar.num_rays} rays @ "
      f"{self.get_parameter('lidar_rate_hz').value:.0f} Hz"
    )

  def _resolve_model_indices(self) -> None:
    """Map SDK motor order onto MuJoCo joint/actuator/sensor addresses."""
    m = self.model

    self._qpos_adr = np.empty(NUM_MOTORS, dtype=int)
    self._qvel_adr = np.empty(NUM_MOTORS, dtype=int)
    self._ctrl_adr = np.empty(NUM_MOTORS, dtype=int)
    for i, joint in enumerate(JOINT_NAMES):
      jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
      if jid < 0:
        raise RuntimeError(f"joint {joint} missing from model")
      self._qpos_adr[i] = m.jnt_qposadr[jid]
      self._qvel_adr[i] = m.jnt_dofadr[jid]
      # Unitree names the actuator after the joint minus the "_joint" suffix.
      aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, joint[: -len("_joint")])
      if aid < 0:
        raise RuntimeError(f"actuator for {joint} missing from model")
      self._ctrl_adr[i] = aid

    # Torque ceilings come from the model's own ctrlrange rather than a constant,
    # so this can never disagree with the MJCF MuJoCo is actually enforcing.
    # (Unitree's own files differ slightly here: the B2 MJCF caps the calf motor
    # at 300 Nm while their IsaacLab B2 config says 320.)
    self._torque_limit = np.abs(m.actuator_ctrlrange[self._ctrl_adr, 1])

    def sensor_slice(name: str) -> slice:
      sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
      if sid < 0:
        raise RuntimeError(f"sensor {name} missing from model")
      adr = m.sensor_adr[sid]
      return slice(adr, adr + m.sensor_dim[sid])

    self._imu_quat = sensor_slice("imu_quat")
    self._imu_gyro = sensor_slice("imu_gyro")
    self._imu_acc = sensor_slice("imu_acc")

    self._base_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    self._twist = np.zeros(6)
    # Unitree's MJCF leaves the foot colliders unnamed, so foot contact is
    # attributed at calf-body level.  Only used for the diagnostic foot_force field.
    self._foot_bids = {
      leg: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf")
      for leg in FOOT_GEOM_ORDER
    }

  def _publish_static_tf(self) -> None:
    tf = TransformStamped()
    tf.header.frame_id = self.get_parameter("base_frame").value
    tf.child_frame_id = self.get_parameter("lidar_frame").value
    offset = self.get_parameter("lidar_offset").value
    tf.transform.translation.x = float(offset[0])
    tf.transform.translation.y = float(offset[1])
    tf.transform.translation.z = float(offset[2])
    tf.transform.rotation.w = 1.0
    transforms = [tf]
    if self._front_camera_config is not None:
      camera_link = self._front_camera_link
      mount = TransformStamped()
      mount.header.stamp = tf.header.stamp
      mount.header.frame_id = self.get_parameter("base_frame").value
      mount.child_frame_id = camera_link
      x, y, z = self._front_camera_config.offset
      mount.transform.translation.x = x
      mount.transform.translation.y = y
      mount.transform.translation.z = z
      mount.transform.rotation.w = 1.0
      transforms.append(mount)

      optical = TransformStamped()
      optical.header.stamp = tf.header.stamp
      optical.header.frame_id = camera_link
      optical.child_frame_id = self._front_camera_optical_frame
      x, y, z, w = OPTICAL_QUATERNION_XYZW
      optical.transform.rotation.x = x
      optical.transform.rotation.y = y
      optical.transform.rotation.z = z
      optical.transform.rotation.w = w
      transforms.append(optical)
      if self._back_camera_offset is not None:
        rear = TransformStamped()
        rear.header = mount.header
        rear.child_frame_id = "b2/back_camera_link"
        pos = rear.transform.translation
        pos.x, pos.y, pos.z = self._back_camera_offset
        rear.transform.rotation.z = 1.0
        rear.transform.rotation.w = 0.0
        rear_optical = TransformStamped()
        rear_optical.header.stamp = tf.header.stamp
        rear_optical.header.frame_id = rear.child_frame_id
        rear_optical.child_frame_id = "r_oc_link"
        rear_optical.transform.rotation = optical.transform.rotation
        transforms.extend((rear, rear_optical))
    self.static_tf_broadcaster.sendTransform(transforms)

  def _publish_front_camera(self, rgb: np.ndarray, sim_time: float) -> None:
    B2MujocoSim._publish_camera(self, rgb, sim_time, back=False)

  def _publish_back_camera(self, rgb: np.ndarray, sim_time: float) -> None:
    B2MujocoSim._publish_camera(self, rgb, sim_time, back=True)

  def _publish_rect_camera(self, rgb: np.ndarray, sim_time: float) -> None:
    B2MujocoSim._publish_camera(self, rgb, sim_time, back=False, rect=True)

  def _publish_camera(self, rgb: np.ndarray, sim_time: float, *, back: bool, rect: bool = False) -> None:
    """Publish a matched pair stamped at snapshot capture, not render finish."""
    if not self._running or not rclpy.ok(context=self.context):
      return
    config = self._front_camera_config
    stamp = TimeMsg()
    stamp.sec = int(sim_time)
    stamp.nanosec = int((sim_time - stamp.sec) * 1e9)
    image = Image()
    image.header.stamp = stamp
    image.header.frame_id = "r_oc_link" if back else self._front_camera_optical_frame
    image.height, image.width = rgb.shape[:2]
    image.encoding = "bgr8"
    image.is_bigendian = False
    image.step = image.width * 3
    image.data = np.ascontiguousarray(rgb[..., ::-1]).tobytes()

    fx, fy, cx, cy = config.intrinsics
    info = CameraInfo()
    info.header = image.header
    info.height, info.width = image.height, image.width
    info.distortion_model = "plumb_bob"
    info.d = [0.0] * 5
    info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    if rect:
      image_pub, info_pub = self.rect_image_pub, self.rect_info_pub
    else:
      lens = self._optics.get(BACK_CAMERA_NAME if back else CAMERA_NAME)
      if lens:
        lens.set_calibration(info)
      image_pub, info_pub = ((self.back_image_pub, self.back_info_pub) if back else
                             (self.front_image_pub, self.front_info_pub))
    image_pub.publish(image)
    info_pub.publish(info)

  def _on_low_cmd(self, msg: LowCmd) -> None:
    q = np.empty(NUM_MOTORS)
    dq = np.empty(NUM_MOTORS)
    kp = np.empty(NUM_MOTORS)
    kd = np.empty(NUM_MOTORS)
    tau = np.empty(NUM_MOTORS)
    for i in range(NUM_MOTORS):
      cmd = msg.motor_cmd[i]
      q[i], dq[i], kp[i], kd[i], tau[i] = cmd.q, cmd.dq, cmd.kp, cmd.kd, cmd.tau
    with self._cmd_lock:
      self._q_des, self._dq_des = q, dq
      self._kp, self._kd, self._tau_ff = kp, kd, tau
      self._got_cmd = True

  def _sim_time(self) -> TimeMsg:
    t = self.data.time
    msg = TimeMsg()
    msg.sec = int(t)
    msg.nanosec = int((t - msg.sec) * 1e9)
    return msg

  def _foot_forces(self) -> list[int]:
    """Normal force magnitude under each foot, in the LowState int16 convention."""
    forces = {leg: 0.0 for leg in FOOT_GEOM_ORDER}
    buf = np.zeros(6)
    for i in range(self.data.ncon):
      con = self.data.contact[i]
      b1 = self.model.geom_bodyid[con.geom1]
      b2 = self.model.geom_bodyid[con.geom2]
      for leg, bid in self._foot_bids.items():
        if bid in (b1, b2):
          mujoco.mj_contactForce(self.model, self.data, i, buf)
          forces[leg] += abs(float(buf[0]))
    return [int(np.clip(forces[leg], 0, 32767)) for leg in FOOT_GEOM_ORDER]

  def _publish_low_state(self) -> None:
    d = self.data
    msg = LowState()
    stamp = self._sim_time()

    quat = d.sensordata[self._imu_quat].copy()
    msg.imu_state.quaternion = [float(v) for v in quat]
    msg.imu_state.gyroscope = [float(v) for v in d.sensordata[self._imu_gyro]]
    msg.imu_state.accelerometer = [float(v) for v in d.sensordata[self._imu_acc]]
    msg.imu_state.rpy = [float(v) for v in _quat_to_rpy(quat)]

    q = d.qpos[self._qpos_adr]
    dq = d.qvel[self._qvel_adr]
    tau = d.actuator_force[self._ctrl_adr]
    for i in range(NUM_MOTORS):
      motor = msg.motor_state[i]
      motor.mode = 1
      motor.q = float(q[i])
      motor.dq = float(dq[i])
      motor.tau_est = float(tau[i])

    msg.foot_force = self._foot_forces()
    msg.tick = int(d.time * 1e3) & 0xFFFFFFFF
    self.low_state_pub.publish(msg)

    imu = Imu()
    imu.header.stamp = stamp
    imu.header.frame_id = self.base_frame
    imu.orientation.w, imu.orientation.x, imu.orientation.y, imu.orientation.z = (
      float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    )
    gyro = d.sensordata[self._imu_gyro]
    acc = d.sensordata[self._imu_acc]
    imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = map(float, gyro)
    imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = map(float, acc)
    self.imu_pub.publish(imu)

    js = JointState()
    js.header.stamp = stamp
    js.name = JOINT_NAMES
    js.position = [float(v) for v in q]
    js.velocity = [float(v) for v in dq]
    js.effort = [float(v) for v in tau]
    self.joint_pub.publish(js)

    self._publish_odom(stamp)

  def _publish_odom(self, stamp: TimeMsg) -> None:
    d = self.data
    pos = d.xpos[self._base_bid]
    quat = d.xquat[self._base_bid]
    # XBODY uses base_link's own axes and origin, matching child_frame_id below.
    # BODY instead uses the body's rotated/offset inertial frame; d.cvel uses
    # world axes at the subtree CoM.  Neither is the ROS base-frame twist.
    mujoco.mj_objectVelocity(
      self.model, d, mujoco.mjtObj.mjOBJ_XBODY, self._base_bid, self._twist, 1
    )
    ang, lin = self._twist[0:3], self._twist[3:6]

    odom = Odometry()
    odom.header.stamp = stamp
    odom.header.frame_id = self.odom_frame
    odom.child_frame_id = self.base_frame
    odom.pose.pose.position.x = float(pos[0])
    odom.pose.pose.position.y = float(pos[1])
    odom.pose.pose.position.z = float(pos[2])
    odom.pose.pose.orientation.w = float(quat[0])
    odom.pose.pose.orientation.x = float(quat[1])
    odom.pose.pose.orientation.y = float(quat[2])
    odom.pose.pose.orientation.z = float(quat[3])
    odom.twist.twist.linear.x = float(lin[0])
    odom.twist.twist.linear.y = float(lin[1])
    odom.twist.twist.linear.z = float(lin[2])
    odom.twist.twist.angular.x = float(ang[0])
    odom.twist.twist.angular.y = float(ang[1])
    odom.twist.twist.angular.z = float(ang[2])
    self.odom_pub.publish(odom)

    if self.publish_gt_tf:
      tf = TransformStamped()
      tf.header.stamp = stamp
      tf.header.frame_id = self.odom_frame
      tf.child_frame_id = self.base_frame
      tf.transform.translation.x = float(pos[0])
      tf.transform.translation.y = float(pos[1])
      tf.transform.translation.z = float(pos[2])
      tf.transform.rotation.w = float(quat[0])
      tf.transform.rotation.x = float(quat[1])
      tf.transform.rotation.y = float(quat[2])
      tf.transform.rotation.z = float(quat[3])
      self.tf_broadcaster.sendTransform(tf)

  def _publish_points(self) -> None:
    d = self.data
    rot = d.xmat[self._base_bid].reshape(3, 3)
    origin = d.xpos[self._base_bid] + rot @ self.lidar_offset
    pts = self.lidar.scan(self.model, d, origin, rot)

    msg = PointCloud2()
    msg.header.stamp = self._sim_time()
    msg.header.frame_id = self.lidar_frame
    msg.height = 1
    msg.width = pts.shape[0]
    msg.fields = [
      PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
      PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
      PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * pts.shape[0]
    msg.is_dense = True
    msg.data = np.ascontiguousarray(pts).tobytes()
    self.points_pub.publish(msg)

  def _apply_control(self) -> None:
    d = self.data
    with self._cmd_lock:
      if self._got_cmd:
        q_des, dq_des = self._q_des, self._dq_des
        kp, kd, tau_ff = self._kp, self._kd, self._tau_ff
      else:
        q_des, dq_des = self._spawn_q, np.zeros(NUM_MOTORS)
        kp, kd, tau_ff = self._hold_kp, self._hold_kd, np.zeros(NUM_MOTORS)

    q = d.qpos[self._qpos_adr]
    dq = d.qvel[self._qvel_adr]
    # The same law B2's motor controllers run on-board.
    tau = kp * (q_des - q) + kd * (dq_des - dq) + tau_ff
    d.ctrl[self._ctrl_adr] = np.clip(tau, -self._torque_limit, self._torque_limit)

  def _drain_battery(self) -> None:
    """Integrate one step of energy out of the pack.

    The mechanical power is real: MuJoCo knows the torque it applied and the
    speed each joint turned at, so `|tau . dq|` is what the legs actually cost
    this step. Only three numbers are modelled rather than measured - the pack's
    capacity, the drivetrain efficiency that turns electrical watts into
    mechanical ones, and the idle draw of the computers and sensors. They are
    parameters, and they are the whole model.

    Absolute value on the joint power: regenerative braking exists in these
    motors but a quadruped does not put meaningful energy back, and pretending
    it does would make the pack last longer in simulation than on the robot.
    """
    joint_w = float(np.abs(self.data.qfrc_actuator[6:] * self.data.qvel[6:]).sum())
    draw_w = self._battery_idle_w + joint_w / self._battery_eff
    self._battery_wh_left -= draw_w * self.dt / 3600.0
    self._battery_wh_left = max(0.0, self._battery_wh_left)
    self._battery_draw_w = draw_w

  def _publish_battery(self) -> None:
    soc = self._battery_wh_left / self._battery_wh if self._battery_wh > 0 else 0.0
    msg = BatteryState()
    msg.header.stamp = self._sim_time()
    msg.percentage = float(soc)
    # A 15S lithium pack runs about 3.3 V a cell empty to 4.2 V full. Linear in
    # SOC is not the real curve, but it puts the voltage in the range an
    # operator recognises instead of leaving it at zero.
    msg.voltage = float(15.0 * (3.3 + 0.9 * soc))
    msg.current = float(-self._battery_draw_w / max(msg.voltage, 1.0))
    msg.charge = float(self._battery_wh_left / max(msg.voltage, 1.0))
    msg.capacity = float(self._battery_wh / self._battery_nominal_v)
    msg.design_capacity = msg.capacity
    msg.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
    msg.power_supply_health = BatteryState.POWER_SUPPLY_HEALTH_GOOD
    msg.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_LION
    msg.present = True
    self.battery_pub.publish(msg)

  def _physics_loop(self) -> None:
    rtf = max(1e-3, float(self.get_parameter("realtime_factor").value))
    step = 0
    next_wall = time.perf_counter()
    next_camera_time = float(self.data.time)
    while self._running:
      self._apply_control()
      mujoco.mj_step(self.model, self.data)
      step += 1

      if self.clock_pub is not None:
        clock = Clock()
        clock.clock = self._sim_time()
        self.clock_pub.publish(clock)
      self._drain_battery()
      if step % self._state_decim == 0:
        self._publish_low_state()
      if step % self._battery_decim == 0:
        self._publish_battery()
      if step % self._lidar_decim == 0:
        self._publish_points()
      if self._front_camera_capture_enabled and self.data.time + 1e-9 >= next_camera_time:
        try:
          # Only this physics thread copies the live state. The render worker
          # owns a separate MjData and replaces old pending frames, not queues.
          front = bool(self.front_image_pub.get_subscription_count() or
                       self.front_info_pub.get_subscription_count())
          back = bool(self.back_image_pub.get_subscription_count() or
                      self.back_info_pub.get_subscription_count())
          rect = bool(self.rect_image_pub.get_subscription_count() or
                      self.rect_info_pub.get_subscription_count())
          self._front_camera_renderer.submit(self.data, front=front, back=back, rect=rect)
        except RuntimeError as exc:
          self.get_logger().error(f"B2 camera output disabled: {exc}")
          self._front_camera_capture_enabled = False
        next_camera_time = float(self.data.time) + 1.0 / self._front_camera_config.rate_hz
      if self._viewer is not None and step % 4 == 0:
        if not self._viewer.is_running():
          self._running = False
          rclpy.try_shutdown()
          break
        self._viewer.sync()

      next_wall += self.dt / rtf
      lag = next_wall - time.perf_counter()
      if lag > 0:
        time.sleep(lag)
      else:
        # Fell behind: give up on catching up rather than spiralling.
        next_wall = time.perf_counter()

  def destroy_node(self) -> bool:
    self._running = False
    if self._thread.is_alive():
      self._thread.join(timeout=5.0)
    if self._front_camera_renderer is not None:
      self._front_camera_renderer.stop()
    if self._thread.is_alive():
      raise TimeoutError("physics worker did not stop; simulator resources remain alive")
    if self._viewer is not None:
      self._viewer.close()
    return super().destroy_node()


def main() -> None:
  rclpy.init()
  node = None
  try:
    node = B2MujocoSim()
    rclpy.spin(node)
  except (KeyboardInterrupt, ExternalShutdownException):
    pass
  finally:
    try:
      if node is not None:
        node.destroy_node()
    finally:
      rclpy.try_shutdown()


if __name__ == "__main__":
  main()
