from typing import List
from loguru import logger
from .rmi.rmi import RMIDriver


class FanucRobot:
    def __init__(self, ip: str):
        self.robot = RMIDriver()
        ret = self.robot.init(ip, 6)
        if not ret:
            raise RuntimeError(f"Fanuc RMI协议连接失败: {ip = }, {ret =}")

    def get_cartesian_position(self) -> List[float]:
        """
        获取当前笛卡尔位置
        返回值:
            当前笛卡尔位置列表 [X, Y, Z, Rx, Ry, Rz]，位置单位为毫米，姿态单位为度
        """
        cartesian_position_list = []
        cartesian_position = self.robot.get_cartesian_position()
        cartesian_position_list.append(cartesian_position['X'])
        cartesian_position_list.append(cartesian_position['Y'])
        cartesian_position_list.append(cartesian_position['Z'])
        cartesian_position_list.append(cartesian_position['W'])
        cartesian_position_list.append(cartesian_position['P'])
        cartesian_position_list.append(cartesian_position['R'])
        logger.debug(f"cartesian_position :{cartesian_position_list}")

        return cartesian_position_list

    def get_joint_position(self):
        """
        获取关节值
        :return:
        """

        joint_position_rad = self.robot.get_joint_position()
        joint_position_rad[2] += joint_position_rad[1]

        return joint_position_rad

    def disconnect(self):
        self.robot.close()


if __name__ == "__main__":
    fanuc = FanucRobot("192.168.1.100")
    logger.info(fanuc.get_cartesian_position())
    fanuc.disconnect()
