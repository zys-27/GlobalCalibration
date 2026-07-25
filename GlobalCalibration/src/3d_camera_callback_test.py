import os
import sys
import enum
import time
import traceback
import numpy as np
import open3d as o3d
from pathlib import Path
from loguru import logger

BASE_DIR = Path(__file__).resolve().parent
LIBS_DIR = os.path.join(BASE_DIR, "libs")
sys.path.append(str(LIBS_DIR))


class CameraStateEnum(enum.Enum):
    Disconnected = 0
    UnderInit = 1
    StandBy = 2
    UnderExposure = 3
    UnderTransfer = 4


try:
    import megaphase
except ImportError as e:
    logger.error(f"Import private package error: {traceback.format_exc()}")
    sys.exit(-1)


def state_change_callback(state: int):
    state_enum = CameraStateEnum(state)
    logger.info(f"Receive Camera State Change: {state_enum.name}")


def data_callback(pcl_np: np.ndarray, gray: np.ndarray):
    logger.info(f"Receive PointCloud with shape: {pcl_np.shape}")
    logger.info(f"Receive 2D Image with shape: {gray.shape}")


def main():
    devices = megaphase.CameraWrapper.list_devices()
    if not devices:
        raise RuntimeError("No Device Found")
    logger.info(f"Device Found: {devices}")
    camera = megaphase.CameraWrapper()
    if not camera.open(devices[0]['serial_number'], 5000):
        raise RuntimeError("Fail Connecting Camera")
    camera.set_log_level(3)
    if not camera.load_settings_from_file(
            os.path.join(os.path.join(BASE_DIR, "config", "SizectorS_Settings.mpset"))
    ):
        raise RuntimeError("Fail Load Camera Config")
    camera.register_data_callback(data_callback)
    camera.register_state_change_callback(state_change_callback)

    count = 0
    camera.fire_trigger()
    while count < 100:
        time.sleep(0.1)
        count += 1

    camera.close()
    del camera


if __name__ == "__main__":
    main()
