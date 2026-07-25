import time
import numpy as np
from typing import List
from loguru import logger
from flexivrdk import Robot, RobotStates, Tool
from scipy.spatial.transform import Rotation as R


class FlexivRobot:
    def __init__(self, sn: str, ip_white_list = ()):
        self.robot = Robot(sn, ip_white_list)
        self.robot.Enable()
        while not self.robot.operational():
            time.sleep(1)
        self.robot_state = RobotStates()
        if not self.robot.connected():
            raise RuntimeError(f"Flexiv连接失败: {sn = }, {ip_white_list = }")

    def get_cartesian_position(self) -> List[float]:
        """
        获取当前笛卡尔位置
        返回值:
            当前笛卡尔位置列表 [X, Y, Z, Rx, Ry, Rz]，位置单位为毫米，姿态单位为角度
        """
        self.robot_state: RobotStates = self.robot.states()
        pose = self.robot_state.tcp_pose
        logger.info(f"Flexiv robot cartesian position in quat: {pose}")
        if pose:
            x, y, z = pose[0] * 1000.0, pose[1] * 1000.0, pose[2] * 1000.0
            quat_xyzw = [pose[4], pose[5], pose[6], pose[3]]
            rotation = R.from_quat(quat_xyzw)
            rx, ry, rz = rotation.as_euler('xyz', degrees=True)
        else:
            raise RuntimeError(f"Flexiv获取cart_position失败, 机器人状态返回错误: {self.robot.states() = }")

        logger.info(f"Flexiv robot cartesian position in euler (mm, deg): {x, y, z, rx, ry, rz}")

        return [round(x, 2), round(y, 2), round(z, 2), round(float(rx), 2), round(float(ry), 2), round(float(rz), 2)]


if __name__ == "__main__":
    flexiv = FlexivRobot("Rizon10-062089")
    logger.info(f"x,y,z,rx,ry,rz = {flexiv.get_cartesian_position()}")
