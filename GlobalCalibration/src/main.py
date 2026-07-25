import os
import sys
import numpy as np
import pandas as pd
from sko.GA import GA
from pathlib import Path
from loguru import logger
from scipy.optimize import least_squares, differential_evolution
from scipy.spatial.transform import Rotation as R

np.set_printoptions(precision=4, suppress=True, linewidth=120)
BASE_DIR = Path(__file__).resolve().parent.parent


def to_matrix(rot_vec, trans_vec):
    """将旋转向量和平移向量转为4x4齐次变换矩阵"""
    mat = np.eye(4)
    mat[:3, :3] = R.from_rotvec(rot_vec).as_matrix()
    mat[:3, 3] = trans_vec
    return mat


def get_mat(pose_list):
    """将机械臂位姿(X,Y,Z,Rx,Ry,Rz)转为4x4矩阵"""
    t = pose_list[:3]
    rpy = pose_list[3:]
    mat = np.eye(4)
    mat[:3, :3] = R.from_euler('xyz', rpy, degrees=True).as_matrix()
    mat[:3, 3] = t
    return mat


def error_function_standard(params, pcam_list, psphere_list, pc_list):
    """标准误差函数"""
    T_he = to_matrix(params[0:3], params[3:6])
    T_ba = to_matrix(params[6:9], params[9:12])
    p_tcp_h = np.append(params[12:15], 1.0)

    res = []
    for i in range(len(pcam_list)):
        p_vision = (T_ba @ pcam_list[i] @ T_he @ np.append(pc_list[i], 1.0))[:3]
        p_robot = (psphere_list[i] @ p_tcp_h)[:3]
        res.extend(p_vision - p_robot)
    return np.array(res)


def error_function_z_weighted(params, pcam_list, psphere_list, pc_list):
    """Z轴降权的误差函数"""
    T_he = to_matrix(params[0:3], params[3:6])
    T_ba = to_matrix(params[6:9], params[9:12])
    p_tcp_h = np.append(params[12:15], 1.0)

    res = []
    for i in range(len(pcam_list)):
        p_vision = (T_ba @ pcam_list[i] @ T_he @ np.append(pc_list[i], 1.0))[:3]
        p_robot = (psphere_list[i] @ p_tcp_h)[:3]
        diff = p_vision - p_robot
        diff[2] *= 0.2
        res.extend(diff)
    return np.array(res)


def scalar_cost_function_standard(params, pcam_list, psphere_list, pc_list):
    """标量成本函数：返回残差平方和，用于DE和GA算法"""
    err = error_function_standard(params, pcam_list, psphere_list, pc_list)
    return np.sum(err ** 2)


def compute_physical_errors(params, pcam_list, psphere_list, pc_list):
    """计算每组数据的真实欧氏距离误差"""
    T_he = to_matrix(params[0:3], params[3:6])
    T_ba = to_matrix(params[6:9], params[9:12])
    p_tcp_h = np.append(params[12:15], 1.0)

    errors = []
    for i in range(len(pcam_list)):
        p_vision = (T_ba @ pcam_list[i] @ T_he @ np.append(pc_list[i], 1.0))[:3]
        p_robot = (psphere_list[i] @ p_tcp_h)[:3]
        dist = np.linalg.norm(p_vision - p_robot)
        errors.append(dist)
    return np.array(errors)


def print_result_block(title, params, pcam_list, psphere_list, pc_list):
    """评估参数并打印当前的物理RMS"""
    errors = compute_physical_errors(params, pcam_list, psphere_list, pc_list)
    true_rms = np.sqrt(np.mean(errors ** 2))
    logger.info(f"{title:<20} | Samples: {len(pcam_list):<3} | RMS: {true_rms:.5f} mm")
    return true_rms


# =========================================================================
# 新增: 专家方案 - SVD 点集配准与分步线性估计
# =========================================================================
def compute_rigid_transform_svd(A, B):
    """
    SVD求解3D点集配准 (Orthogonal Procrustes)
    寻找齐次变换矩阵 T，使得 T * A 尽量逼近 B
    A, B: 形状为 (N, 3) 的 numpy 数组
    返回: 4x4 的齐次变换矩阵
    """
    assert A.shape == B.shape
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    AA = A - centroid_A
    BB = B - centroid_B

    H = AA.T @ BB
    U, S, Vt = np.linalg.svd(H)
    R_mat = Vt.T @ U.T

    # 反射修正 (防止出现镜像翻转)
    if np.linalg.det(R_mat) < 0:
        Vt[2, :] *= -1
        R_mat = Vt.T @ U.T

    t_vec = centroid_B - R_mat @ centroid_A

    T = np.eye(4)
    T[:3, :3] = R_mat
    T[:3, 3] = t_vec
    return T


def run_svd_alternating_optimization(pcam_list, psphere_list, pc_list, init_params, max_iters=15, optimize_tcp=True):
    """
    专家方法：分步线性估计 (基于SVD的交替点集配准)
    解析求解，鲁棒性极强，用于在非线性优化前锁定极高质量的初始值。
    """
    T_he = to_matrix(init_params[0:3], init_params[3:6])
    T_ba = to_matrix(init_params[6:9], init_params[9:12])
    P_tcp_h = np.append(init_params[12:15], 1.0)

    N = len(pcam_list)
    prev_rms = float('inf')

    for iteration in range(max_iters):
        # 步骤A: 固定 T_ba 和 P_tcp，估计 T_he
        P_source_he = np.zeros((N, 3))
        P_target_he = np.zeros((N, 3))
        for i in range(N):
            P_source_he[i] = pc_list[i][:3]
            p_robot_base = psphere_list[i] @ P_tcp_h
            T_ba_cam = T_ba @ pcam_list[i]
            p_target = np.linalg.inv(T_ba_cam) @ p_robot_base
            P_target_he[i] = p_target[:3]
        T_he = compute_rigid_transform_svd(P_source_he, P_target_he)

        # 步骤B: 固定 T_he 和 P_tcp，估计 T_ba
        P_source_ba = np.zeros((N, 3))
        P_target_ba = np.zeros((N, 3))
        for i in range(N):
            P_source_ba[i] = (pcam_list[i] @ T_he @ np.append(pc_list[i][:3], 1.0))[:3]
            P_target_ba[i] = (psphere_list[i] @ P_tcp_h)[:3]
        T_ba = compute_rigid_transform_svd(P_source_ba, P_target_ba)

        # 步骤C: 固定 T_he 和 T_ba，线性求解 P_tcp
        if optimize_tcp:
            A_mat = np.zeros((N * 3, 3))
            B_mat = np.zeros(N * 3)
            for i in range(N):
                p_vision = (T_ba @ pcam_list[i] @ T_he @ np.append(pc_list[i][:3], 1.0))[:3]
                R_robot = psphere_list[i][:3, :3]
                t_robot = psphere_list[i][:3, 3]

                A_mat[i * 3: i * 3 + 3, :] = R_robot
                B_mat[i * 3: i * 3 + 3] = p_vision - t_robot

            # 最小二乘求超定方程组解析解
            P_tcp_3d = np.linalg.lstsq(A_mat, B_mat, rcond=None)[0]
            P_tcp_h = np.append(P_tcp_3d, 1.0)

        # 检查收敛性
        errors = []
        for i in range(N):
            p_vision = (T_ba @ pcam_list[i] @ T_he @ np.append(pc_list[i][:3], 1.0))[:3]
            p_robot = (psphere_list[i] @ P_tcp_h)[:3]
            errors.append(np.linalg.norm(p_vision - p_robot))
        current_rms = np.sqrt(np.mean(np.array(errors) ** 2))

        if abs(prev_rms - current_rms) < 1e-7:
            break
        prev_rms = current_rms

    # 转回 15 维向量
    res_params = np.zeros(15)
    res_params[0:3] = R.from_matrix(T_he[:3, :3]).as_rotvec()
    res_params[3:6] = T_he[:3, 3]
    res_params[6:9] = R.from_matrix(T_ba[:3, :3]).as_rotvec()
    res_params[9:12] = T_ba[:3, 3]
    res_params[12:15] = P_tcp_h[:3]
    return res_params


# =========================================================================


def run_alternating_block_optimization(pcam_list, psphere_list, pc_list, init_params, max_iters=20):
    """原有方案：交替块优化 (基于LM算法的非线性搜索)"""
    current_The = init_params[0:6].copy()
    current_Tb2b = init_params[6:12].copy()
    current_Ptcp = init_params[12:15].copy()

    def err_The(p):
        return error_function_standard(np.concatenate([p, current_Tb2b, current_Ptcp]), pcam_list, psphere_list,
                                       pc_list)

    def err_Tb2b(p):
        return error_function_standard(np.concatenate([current_The, p, current_Ptcp]), pcam_list, psphere_list, pc_list)

    def err_Ptcp(p):
        return error_function_standard(np.concatenate([current_The, current_Tb2b, p]), pcam_list, psphere_list, pc_list)

    prev_rms = float('inf')
    for _ in range(1, max_iters + 1):
        current_The = least_squares(err_The, current_The, method='lm').x
        current_Tb2b = least_squares(err_Tb2b, current_Tb2b, method='lm').x
        current_Ptcp = least_squares(err_Ptcp, current_Ptcp, method='lm').x

        full_params = np.concatenate([current_The, current_Tb2b, current_Ptcp])
        current_rms = np.sqrt(np.mean(error_function_standard(full_params, pcam_list, psphere_list, pc_list) ** 2))

        if abs(prev_rms - current_rms) < 1e-6:
            break
        prev_rms = current_rms

    return full_params


def do_calibration(csv_path, outlier_std_multiplier=1.5, max_rejection_rounds=3):
    """标定主流程"""
    df = pd.read_csv(csv_path)

    current_ids = df['ID'].values.tolist()
    current_pcam = [get_mat(row[['C_X', 'C_Y', 'C_Z', 'C_Rx', 'C_Ry', 'C_Rz']].values) for _, row in df.iterrows()]
    current_psphere = [get_mat(row[['S_X', 'S_Y', 'S_Z', 'S_Rx', 'S_Ry', 'S_Rz']].values) for _, row in df.iterrows()]
    current_pc = [row[['Cam_X', 'Cam_Y', 'Cam_Z']].values for _, row in df.iterrows()]

    total_samples = len(current_ids)
    x0 = np.zeros(15)
    x0[14] = 80.0
    summary_records = {}

    # 1. 基础标定 (Base LM)
    res_base = least_squares(error_function_standard, x0, args=(current_pcam, current_psphere, current_pc), method='lm')
    current_params = res_base.x
    summary_records["Base_LM"] = print_result_block("Base LM", current_params, current_pcam, current_psphere,
                                                    current_pc)

    # 2. 多轮离群点剔除
    for r in range(1, max_rejection_rounds + 1):
        errors = compute_physical_errors(current_params, current_pcam, current_psphere, current_pc)
        threshold = np.mean(errors) + outlier_std_multiplier * np.std(errors)
        good_mask = [err <= threshold for err in errors]

        if all(good_mask):
            break

        current_ids = [current_ids[i] for i, m in enumerate(good_mask) if m]
        current_pcam = [current_pcam[i] for i, m in enumerate(good_mask) if m]
        current_psphere = [current_psphere[i] for i, m in enumerate(good_mask) if m]
        current_pc = [current_pc[i] for i, m in enumerate(good_mask) if m]

        current_params = least_squares(error_function_standard, current_params,
                                       args=(current_pcam, current_psphere, current_pc), method='lm').x
        summary_records[f"Rejection_Round_{r}"] = print_result_block(f"Rejection Round {r}", current_params,
                                                                     current_pcam, current_psphere, current_pc)

    valid_samples = len(current_ids)

    # 3. Z轴降权验证
    res_z = least_squares(error_function_z_weighted, current_params, args=(current_pcam, current_psphere, current_pc),
                          method='lm')
    summary_records["Z_Weighted_LM"] = print_result_block("Z-Weighted LM", res_z.x, current_pcam, current_psphere,
                                                          current_pc)

    # 4. 交替线性估计
    current_params = run_svd_alternating_optimization(
        current_pcam, current_psphere, current_pc, current_params, optimize_tcp=True
    )
    summary_records["SVD_Alternating"] = print_result_block("SVD Alternating", current_params,
                                                            current_pcam, current_psphere, current_pc)

    # 5. LM 交替块优化
    best_params_block = run_alternating_block_optimization(current_pcam, current_psphere, current_pc, current_params)
    summary_records["Block_Optimization"] = print_result_block("Block Optimization", best_params_block, current_pcam,
                                                               current_psphere, current_pc)

    # 6. DE 全局优化
    bounds = [(p - 0.2, p + 0.2) if i in [0, 1, 2, 6, 7, 8] else (p - 50.0, p + 50.0) for i, p in
              enumerate(best_params_block)]
    de_res = differential_evolution(
        scalar_cost_function_standard, bounds,
        args=(current_pcam, current_psphere, current_pc),
        strategy='best1bin', maxiter=2000, popsize=30, tol=1e-12, mutation=(0.5, 1.5), recombination=0.9, disp=False
    )
    res_de_polish = least_squares(error_function_standard, de_res.x, args=(current_pcam, current_psphere, current_pc),
                                  method='lm')
    summary_records["DE_Optimization"] = print_result_block("DE Optimization", res_de_polish.x, current_pcam,
                                                            current_psphere, current_pc)

    # 7. GA 全局优化
    lb, ub = [b[0] for b in bounds], [b[1] for b in bounds]
    ga = GA(
        func=lambda x: scalar_cost_function_standard(x, current_pcam, current_psphere, current_pc),
        n_dim=15, size_pop=50, max_iter=1000, prob_mut=0.3, lb=lb, ub=ub, precision=1e-12
    )
    best_x, _ = ga.run()
    res_ga_polish = least_squares(error_function_standard, best_x, args=(current_pcam, current_psphere, current_pc),
                                  method='lm')
    summary_records["GA_Optimization"] = print_result_block("GA Optimization", res_ga_polish.x, current_pcam,
                                                            current_psphere, current_pc)

    # 选出全场最佳
    best_params = best_params_block
    best_rms = summary_records["Block_Optimization"]
    for key in ["SVD_Alternating", "DE_Optimization", "GA_Optimization"]:
        if summary_records[key] < best_rms:
            best_rms = summary_records[key]
            if key == "SVD_Alternating":
                best_params = current_params
            elif key == "DE_Optimization":
                best_params = res_de_polish.x
            else:
                best_params = res_ga_polish.x

    T_he = to_matrix(best_params[0:3], best_params[3:6])
    T_ba = to_matrix(best_params[6:9], best_params[9:12])
    p_tcp = best_params[12:15]

    logger.info("\n" + "=" * 40)
    logger.info(f"Total: {total_samples} | Valid: {valid_samples}")
    logger.info(f"Final Best RMS: {best_rms:.5f} mm")
    logger.info(f"T_HandEye:\n{T_he}")
    logger.info(f"T_Base2Base:\n{T_ba}")
    logger.info(f"P_TCP:\n{p_tcp}")
    logger.info("=" * 40 + "\n")


if __name__ == "__main__":
    latest_csv = os.path.join(BASE_DIR, "calib_data_20260403_151008/calibration_log_high_precision.csv")
    if os.path.exists(latest_csv):
        do_calibration(latest_csv, outlier_std_multiplier=1.5, max_rejection_rounds=3)
    else:
        logger.error(f"FileNotFound: {latest_csv}")