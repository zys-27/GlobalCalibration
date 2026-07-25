import os
import sys
import cv2
import json
import numpy as np
from math import cos, sin

# ================= 配置参数 (与验证数据保持一致) =================
CALIB_MODE = "eye-in-hand"
CHESSBOARD_SIZE = (8, 5)  # 这里的数值必须和你验证时用的一致
SQUARE_SIZE = 5  # 单位mm

# 相机内参
CAM_MATRIX = np.array(
    [[1.07683662e+04, 0.00000000e+00, 2.64541284e+03],
     [0.00000000e+00, 1.07684932e+04, 1.50745276e+03],
     [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]], dtype=np.float64)

DIST_COEFFS = np.array([
    [1.00539228e-05, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00]
], dtype=np.float64)

# 标定板3D点生成
OBJ_POINTS = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
OBJ_POINTS[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2) * SQUARE_SIZE

current_dir = os.path.dirname(os.path.abspath(__file__))


def RPY2R_robot(x, y, z):
    """ JAKA Standard: Fixed ZYX (RPY) """
    Rx = np.array([[1, 0, 0], [0, cos(x), -sin(x)], [0, sin(x), cos(x)]])
    Ry = np.array([[cos(y), 0, sin(y)], [0, 1, 0], [-sin(y), 0, cos(y)]])
    Rz = np.array([[cos(z), -sin(z), 0], [sin(z), cos(z), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def get_camera_pose(img):
    if img is None: return None, None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    ret, corners = cv2.findChessboardCorners(
        gray, CHESSBOARD_SIZE,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
    )

    if ret:
        # 亚像素角点优化
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # PnP解算
        _, rvec, tvec = cv2.solvePnP(OBJ_POINTS, corners, CAM_MATRIX, DIST_COEFFS)
        R_target, _ = cv2.Rodrigues(rvec)
        return R_target, tvec

    return None, None


def perform_calibration(robot_poses, cam_Rs, cam_ts):
    R_gripper, t_gripper = [], []
    R_target, t_target = [], []

    # 准备 OpenCV 格式数据
    for i in range(len(robot_poses)):
        # 1. 机械臂位姿 -> 旋转矩阵
        x, y, z, rx, ry, rz = robot_poses[i]
        R_mat = RPY2R_robot(rx, ry, rz)
        t_vec = np.array([x, y, z], dtype=np.float64)

        if CALIB_MODE == "eye-in-hand":
            R_gripper.append(R_mat)
            t_gripper.append(t_vec)
        else:
            # Eye-to-Hand 需取逆
            T_inv = np.linalg.inv(np.vstack([np.c_[R_mat, t_vec], [0, 0, 0, 1]]))
            R_gripper.append(T_inv[:3, :3])
            t_gripper.append(T_inv[:3, 3])

        # 2. 相机位姿
        R_target.append(cam_Rs[i])
        t_target.append(cam_ts[i])

    # 执行标定 (使用 TSAI 方法，也可以尝试 cv2.CALIB_HAND_EYE_PARK)
    R_cam2end, t_cam2end = cv2.calibrateHandEye(
        R_gripper2base=R_gripper,
        t_gripper2base=t_gripper,
        R_target2cam=R_target,
        t_target2cam=t_target,
        method=cv2.CALIB_HAND_EYE_TSAI
    )

    T = np.eye(4)
    T[:3, :3] = R_cam2end
    T[:3, 3] = t_cam2end.flatten()
    return T


if __name__ == "__main__":
    # 路径设置
    json_fp = os.path.join(current_dir, "calibration_data.json")
    img_dir = os.path.join(current_dir, "calib_imgs")

    if not os.path.exists(json_fp):
        print(f"错误：找不到数据文件 {json_fp}")
        exit(1)

    with open(json_fp, "r") as f:
        pose_data = json.load(f)

    valid_robot_poses = []
    valid_cam_Rs = []
    valid_cam_ts = []

    print(f"加载数据: {len(pose_data['robot_poses'])} 组...")

    # 重新计算视觉位姿，确保一致性
    for i, robot_pose in enumerate(pose_data['robot_poses']):
        img_fp = os.path.join(img_dir, f"pose_{i}.png")
        if not os.path.exists(img_fp):
            print(f"跳过: 图像缺失 {img_fp}")
            continue

        img = cv2.imread(img_fp)
        R_cam, t_cam = get_camera_pose(img)

        if R_cam is not None:
            valid_robot_poses.append(robot_pose)
            valid_cam_Rs.append(R_cam)
            valid_cam_ts.append(t_cam)
        else:
            print(f"跳过: 第 {i} 张图像未检测到角点")

    if len(valid_robot_poses) < 3:
        print("有效数据不足，无法标定。")
        exit(1)

    print(f"有效数据: {len(valid_robot_poses)} 组，开始计算...")

    # 计算手眼矩阵
    T_result = perform_calibration(valid_robot_poses, valid_cam_Rs, valid_cam_ts)

    print("\n" + "=" * 30)
    print("手眼标定结果 (T_cam_to_end):")
    print("=" * 30)
    # 设置打印格式，方便直接复制
    np.set_printoptions(precision=6, suppress=True)
    print(T_result)
    print("=" * 30)