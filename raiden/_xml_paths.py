"""Cached robot XML path helpers."""

import functools
import xml.etree.ElementTree as ET

import numpy as np
from i2rt.robots.utils import (
    ARM_YAM_XML_PATH,
    GRIPPER_LINEAR_4310_PATH,
    combine_arm_and_gripper_xml,
)
from scipy.spatial.transform import Rotation

from raiden._tcp import FLANGE_SITE, TCP_SITE, load_tcp_offset


def _site_T(site: ET.Element) -> np.ndarray:
    T = np.eye(4)
    w, x, y, z = (float(v) for v in site.get("quat", "1 0 0 0").split())
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = [float(v) for v in site.get("pos", "0 0 0").split()]
    return T


@functools.lru_cache(maxsize=1)
def get_yam_4310_linear_xml_path() -> str:
    """Return path to the combined YAM arm + linear-4310 gripper XML.

    The ``grasp_site`` (TCP) is placed at the offset from
    ``~/.config/raiden/tcp.json`` (see :mod:`raiden._tcp`).
    """
    path = combine_arm_and_gripper_xml(ARM_YAM_XML_PATH, GRIPPER_LINEAR_4310_PATH)

    tree = ET.parse(path)
    flange = tree.getroot().find(f".//site[@name='{FLANGE_SITE}']")
    tcp = tree.getroot().find(f".//site[@name='{TCP_SITE}']")
    T = _site_T(flange) @ load_tcp_offset()  # TCP in link_6 body frame
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    tcp.set("pos", " ".join(f"{v:.9g}" for v in T[:3, 3]))
    tcp.set("quat", f"{w:.9g} {x:.9g} {y:.9g} {z:.9g}")

    out = path[: -len(".xml")] + "_raiden_tcp.xml"
    tree.write(out)
    return out
