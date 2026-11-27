"""Tool center point (TCP) helpers.

Frames:
    flange: link_6 origin (the ``tcp_site`` in the i2rt XML). Independent of
        the gripper.
    tcp: the gripper's working point (the ``grasp_site`` used for FK/IK,
        actions and ``ee_pose``). Defined as an offset from the flange in
        ``~/.config/raiden/tcp.json``::

            {"xyz": [0.0, 0.0, 0.1347], "rpy_deg": [0.0, 0.0, 0.0]}

        ``xyz`` is in meters and ``rpy_deg`` is an extrinsic XYZ rotation in
        degrees, both in the flange frame (+z points out of the flange).
        Without the file, the stock linear-4310 gripper offset is used.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from raiden._config import TCP_CONFIG

FLANGE_SITE = "tcp_site"
TCP_SITE = "grasp_site"

STOCK_TCP_XYZ = (0.0, 0.0, 0.1347)


def _make_T(xyz, rpy_deg=(0.0, 0.0, 0.0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    T[:3, 3] = xyz
    return T


STOCK_T_FLANGE_TO_TCP = _make_T(STOCK_TCP_XYZ)


def load_tcp_offset(path: Optional[str] = None) -> np.ndarray:
    """Load the flange→TCP transform.

    Args:
        path: TCP config file. Defaults to ``~/.config/raiden/tcp.json``.

    Returns:
        4×4 transform of the TCP in the flange frame. The stock gripper offset
        if the file does not exist.
    """
    p = Path(path or TCP_CONFIG)
    if not p.exists():
        return STOCK_T_FLANGE_TO_TCP.copy()
    cfg = json.loads(p.read_text())
    return _make_T(cfg.get("xyz", STOCK_TCP_XYZ), cfg.get("rpy_deg", (0, 0, 0)))


def hand_eye_to_tcp(he: dict) -> np.ndarray:
    """Return T_cam→tcp from a ``hand_eye_calibration`` result.

    Results tagged ``"ee_frame": "flange"`` are relative to the flange; untagged
    (older) results are relative to the stock gripper TCP.

    Args:
        he: ``hand_eye_calibration`` dict with ``rotation_matrix`` and
            ``translation_vector``.

    Returns:
        4×4 camera pose in the current TCP frame.
    """
    T = np.eye(4)
    T[:3, :3] = np.array(he["rotation_matrix"], dtype=np.float64)
    T[:3, 3] = np.array(he["translation_vector"], dtype=np.float64).flatten()
    if he.get("ee_frame") != "flange":
        T = STOCK_T_FLANGE_TO_TCP @ T  # stock TCP → flange
    return np.linalg.inv(load_tcp_offset()) @ T
