import os
import sys
import traceback
import numpy as np
from typing import List
from pathlib import Path
from loguru import logger

BASE_DIR = Path(__file__).resolve().parent.parent.parent
LIBS_DIR = os.path.join(BASE_DIR, "libs")
sys.path.append(str(LIBS_DIR))

try:
    import jkrc
except ImportError as e:
    logger.error(f"Import private package error: {traceback.format_exc()}")
    sys.exit(-1)


class JakaRobot:
    def __init__(self, ip: str):
        self.robot = jkrc.RC(ip)
        self.robot.login()

    def get_cartesian_position(self) -> List[float]:
        """
        获取当前笛卡尔位置
        返回值:
            当前笛卡尔位置列表 [X, Y, Z, Rx, Ry, Rz]，位置单位为毫米，姿态单位为度
        """
        status_ret = self.robot.get_robot_status()
        if status_ret[0] == 0:
            target_pose = status_ret[1][18]
        else:
            raise RuntimeError(f"JAKA获取cart_position失败, 机器人状态返回错误: {status_ret = }")
        x, y, z, rx, ry, rz = target_pose
        logger.info(f"jaka robot position: {x, y, z, rx, ry, rz}")

        return [round(x, 4), round(y, 4), round(z, 4), round(rx*180/np.pi, 4), round(ry*180/np.pi, 4), round(rz*180/np.pi, 4)]


if __name__ == "__main__":
    jaka = JakaRobot("192.168.1.111")
    logger.info(jaka.get_cartesian_position())
