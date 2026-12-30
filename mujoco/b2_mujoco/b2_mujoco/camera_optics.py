"""Project the MuJoCo view into the selected B2 lens, without moving its mount."""

from pathlib import Path

import numpy as np


class CameraOptics:
  def __init__(self, profile, side, width, height):
    import cv2
    if (profile["camera_name"] != f"b2_{side}_camera"
        or profile["distortion_model"] != "equidistant"):
      raise ValueError(f"unexpected {side} camera calibration")
    scale = width / profile["image_width"]
    self.width = width
    self.height = round(profile["image_height"] * scale)
    self.k = np.array(profile["camera_matrix"]["data"], np.float64).reshape(3, 3)
    self.k[:2] *= scale
    self.d = np.array(profile["distortion_coefficients"]["data"], np.float64).reshape(4)
    self.p = np.array(profile["projection_matrix"]["data"], np.float64).reshape(3, 4)
    self.p[:2] *= scale
    if (min(width, height, self.height) < 4 or not np.isfinite(self.k).all()
        or not np.isfinite(self.d).all() or not np.isfinite(self.p).all()
        or min(self.k[0, 0], self.k[1, 1]) <= 0):
      raise ValueError("invalid camera size or calibration")

    # Back-project each raw output pixel once, including the calibrated skew.
    yy, xx = np.indices((self.height, self.width), dtype=np.float32)
    xx -= self.k[0, 1] * (yy - self.k[1, 2]) / self.k[1, 1]
    uv = np.stack((xx, yy), axis=-1)
    rays = cv2.fisheye.undistortPoints(uv, self.k, self.d)
    extrema = np.abs(rays).max(axis=(0, 1))
    if not np.isfinite(extrema).all() or np.any(extrema > 100) or np.any(extrema <= 0):
      raise ValueError("lens calibration exceeds the pinhole render aperture")
    center = np.array([(width - 1) / 2, (height - 1) / 2], np.float32)
    focal = float(np.min((center - 1) / extrema))
    self.half_height = height / (2 * focal)
    self.maps = cv2.convertMaps(rays * focal + center, None, cv2.CV_16SC2)

  def render(self, renderer):
    import cv2
    # The B2 lens mesh ends about 33.5 mm ahead of its URDF optical origin.
    # Clip that surface only in this renderer, keeping the body and legs visible.
    for eye in renderer.scene.camera:
      eye.frustum_near = 0.034
      eye.frustum_top = eye.frustum_near * self.half_height
      eye.frustum_bottom = -eye.frustum_top
    return cv2.remap(renderer.render(), *self.maps, interpolation=cv2.INTER_LINEAR)

  def set_calibration(self, info):
    info.distortion_model = "equidistant"
    info.k = self.k.ravel().tolist()
    info.d = self.d.tolist()
    info.p = self.p.ravel().tolist()


def load_optics(side, config):
  import yaml
  from ament_index_python.packages import get_package_share_directory
  import cv2
  root = Path(get_package_share_directory("b2_camera")) / "config/calibration/camera_info"
  try:
    profile = yaml.safe_load((root / f"b2_{side}_camera.yaml").read_text(encoding="utf-8"))
    return CameraOptics(profile, side, config.width, config.height)
  except (yaml.YAMLError, cv2.error, ArithmeticError) as exc:
    raise ValueError(f"invalid {side} lens profile") from exc
