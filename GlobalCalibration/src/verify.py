import numpy as np
from loguru import logger
from jaka import JakaRobot
from scipy.spatial.transform import Rotation as R

np.set_printoptions(precision=4, suppress=True, linewidth=120)

# T_HandEye (相机 -> 相机机械臂法兰)
T_HE = np.array([
    [0.0058, -0.0221, -0.9997, -50.1522],
    [0.0034, -0.9997, 0.0221, 1.7827],
    [-1., -0.0035, -0.0057, 44.4142],
    [0., 0., 0., 1.]
])

# T_HE = np.array([
#     [0.0074, -0.0223, -0.9997, -50.1188],
#     [0.004, -0.9997, 0.0223, 1.7413],
#     [-1., -0.0042, -0.0073, 44.7338],
#     [0., 0., 0., 1.]
# ])

# T_Base2Base (相机机械臂基座 -> 打磨机械臂基座)
T_B2B = np.array([
    [-0.5052, 0.8628, -0.0205, 481.1533],
    [-0.863, -0.5049, 0.0174, -986.0631],
    [0.0046, 0.0265, 0.9996, -153.0503],
    [0., 0., 0., 1.]
])

# T_B2B = np.array([
#     [-0.5052, 0.8628, -0.0205, 481.1068],
#     [-0.863, -0.5049, 0.0173, -986.0049],
#     [0.0046, 0.0264, 0.9996, -153.1346],
#     [0., 0., 0., 1.]
# ])

# P_TCP (针尖在打磨机械臂的法兰坐标系下的偏移量)
P_TCP = np.array([1.61, -2.39, 189.64])


def get_mat(x, y, z, rx, ry, rz, is_degrees=True):
    """生成 4x4 变换矩阵 (xyz 欧拉角)"""
    rot_mat = R.from_euler('xyz', [rx, ry, rz], degrees=is_degrees).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot_mat
    T[:3, 3] = [x, y, z]
    return T


def verify(cam_arm_pose, cam_target_point):
    """
    标定验证：计算相机识别到的点，在打磨机械臂基座坐标系下的坐标
    :param cam_arm_pose: 拍照时，相机机械臂的法兰位姿 [X, Y, Z, Rx, Ry, Rz]
    :param cam_target_point: 3D相机识别到的目标点坐标 [x, y, z] (相机坐标系下)
    :return: 打磨机械臂针尖需要到达的基座系坐标 [X, Y, Z]
    """
    p_cam = np.append(cam_target_point, 1.0)
    T_cam_arm = get_mat(*cam_arm_pose)
    p_polish_base = T_B2B @ T_cam_arm @ T_HE @ p_cam
    target_xyz = p_polish_base[:3]

    return target_xyz


if __name__ == "__main__":
    jaka_robot = JakaRobot("192.168.1.26")

    current_cam_arm_pose = jaka_robot.get_cartesian_position()
    target_point_in_cam = [3.332, 18.994, 176.26]
    logger.info(f"相机机械臂当前位姿: {current_cam_arm_pose}")
    target_in_polish_base = verify(current_cam_arm_pose, target_point_in_cam)
    logger.info(f"打磨机械臂针尖(TCP)需要到达的 XYZ 坐标为: {target_in_polish_base} mm")
