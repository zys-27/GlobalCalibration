import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

np.set_printoptions(precision=4, suppress=True, linewidth=120)
BASE_DIR = Path(__file__).resolve().parent.parent


# ==================== 工具函数 ====================

def to_matrix(rot_vec, trans_vec):
    mat = np.eye(4)
    mat[:3, :3] = R.from_rotvec(rot_vec).as_matrix()
    mat[:3, 3] = trans_vec
    return mat


def get_robot_mat(pose_list):
    t = np.array(pose_list[:3])
    rpy = np.array(pose_list[3:])
    mat = np.eye(4)
    mat[:3, :3] = R.from_euler('xyz', rpy, degrees=True).as_matrix()
    mat[:3, 3] = t
    return mat


# ==================== 核心误差函数 ====================

def error_function(params, robot_mats, ball_in_cam_list, tcp_list):
    """
    4点法误差函数（TCP已知）
    
    参数:
    - params[0:3]: T_cam_to_base 旋转向量
    - params[3:6]: T_cam_to_base 平移向量
    
    已知:
    - robot_mats[i]: T_base_to_end
    - ball_in_cam_list[i]: P_ball_in_cam
    - tcp_list[i]: P_ball_in_end (4点法计算得到，每组可能略有不同)
    
    约束:
    T_cam_to_base * P_cam = T_robot * TCP
    """
    T_cam_to_base = to_matrix(params[0:3], params[3:6])
    
    res = []
    for i in range(len(robot_mats)):
        P_from_cam = (T_cam_to_base @ np.append(ball_in_cam_list[i], 1.0))[:3]
        P_from_robot = (robot_mats[i] @ np.append(tcp_list[i], 1.0))[:3]
        res.extend(P_from_cam - P_from_robot)
    
    return np.array(res)


def compute_physical_errors(params, robot_mats, ball_in_cam_list, tcp_list):
    T_cam_to_base = to_matrix(params[0:3], params[3:6])
    errors = []
    for i in range(len(robot_mats)):
        P_from_cam = (T_cam_to_base @ np.append(ball_in_cam_list[i], 1.0))[:3]
        P_from_robot = (robot_mats[i] @ np.append(tcp_list[i], 1.0))[:3]
        errors.append(np.linalg.norm(P_from_cam - P_from_robot))
    return np.array(errors)


def print_result_block(title, params, robot_mats, ball_in_cam_list, tcp_list):
    errors = compute_physical_errors(params, robot_mats, ball_in_cam_list, tcp_list)
    rms = np.sqrt(np.mean(errors ** 2))
    logger.info(f"{title:<20} | Samples: {len(robot_mats):<3} | RMS: {rms:.4f} mm | Max: {np.max(errors):.4f} mm")
    return rms


# ==================== 主标定流程 ====================

def do_calibration_4point(csv_path, outlier_std_multiplier=2.0, max_rejection_rounds=3):
    """
    4点法标定求解器
    
    输入CSV列: ID, Robot_X~Rz, Ball_X~Z, TCP_X~Z
    输出: T_cam_to_base
    """
    logger.info("=" * 60)
    logger.info("4点法双工位标定求解器")
    logger.info("=" * 60)
    
    # ==================== 1. 加载数据 ====================
    df = pd.read_csv(csv_path)
    logger.info(f"加载数据: {csv_path}, 共{len(df)}组")
    
    robot_mats = []
    ball_in_cam_list = []
    tcp_list = []
    
    for _, row in df.iterrows():
        pose = [row['Robot_X'], row['Robot_Y'], row['Robot_Z'],
                row['Robot_Rx'], row['Robot_Ry'], row['Robot_Rz']]
        robot_mats.append(get_robot_mat(pose))
        ball_in_cam_list.append(np.array([row['Ball_X'], row['Ball_Y'], row['Ball_Z']]))
        tcp_list.append(np.array([row['TCP_X'], row['TCP_Y'], row['TCP_Z']]))
    
    total_samples = len(robot_mats)
    cur_robot = robot_mats.copy()
    cur_ball = ball_in_cam_list.copy()
    cur_tcp = tcp_list.copy()
    
    # ==================== 2. 初始值估计 ====================
    x0 = np.zeros(6)  # 只优化T_cam_to_base（6个参数）
    # 粗略估计平移
    P_cam = cur_ball[0]
    P_robot = (cur_robot[0] @ np.append(cur_tcp[0], 1.0))[:3]
    x0[3:6] = P_robot - P_cam
    
    logger.info(f"初始平移估计: {x0[3:6]}")
    
    summary = {}
    
    # ==================== 3. LM优化 ====================
    logger.info("\n--- LM优化 ---")
    res = least_squares(error_function, x0, args=(cur_robot, cur_ball, cur_tcp), method='lm')
    params = res.x
    summary["LM"] = print_result_block("LM Opt", params, cur_robot, cur_ball, cur_tcp)
    
    # ==================== 4. 离群点剔除 ====================
    logger.info("\n--- 离群点剔除 ---")
    for r in range(1, max_rejection_rounds + 1):
        errors = compute_physical_errors(params, cur_robot, cur_ball, cur_tcp)
        threshold = np.mean(errors) + outlier_std_multiplier * np.std(errors)
        logger.info(f"  第{r}轮: mean={np.mean(errors):.4f}, std={np.std(errors):.4f}, thresh={threshold:.4f}")
        
        good = [e <= threshold for e in errors]
        if all(good):
            logger.info("  无离群点")
            break
        
        logger.info(f"  剔除 {sum(not g for g in good)} 个")
        cur_robot = [cur_robot[i] for i, m in enumerate(good) if m]
        cur_ball = [cur_ball[i] for i, m in enumerate(good) if m]
        cur_tcp = [cur_tcp[i] for i, m in enumerate(good) if m]
        
        res = least_squares(error_function, params, args=(cur_robot, cur_ball, cur_tcp), method='lm')
        params = res.x
        summary[f"Rej{r}"] = print_result_block(f"After Rej {r}", params, cur_robot, cur_ball, cur_tcp)
    
    # ==================== 5. 最终精修 ====================
    logger.info("\n--- 最终精修 ---")
    res = least_squares(error_function, params, args=(cur_robot, cur_ball, cur_tcp),
                        method='lm', xtol=1e-12, ftol=1e-12)
    best = res.x
    summary["Final"] = print_result_block("Final", best, cur_robot, cur_ball, cur_tcp)
    
    # ==================== 6. 输出 ====================
    T_cam_to_base = to_matrix(best[0:3], best[3:6])
    final_errors = compute_physical_errors(best, cur_robot, cur_ball, cur_tcp)
    final_rms = np.sqrt(np.mean(final_errors ** 2))
    
    logger.info("\n" + "=" * 60)
    logger.info("标定结果")
    logger.info("=" * 60)
    logger.info(f"总数据: {total_samples} | 有效: {len(cur_robot)}")
    logger.info(f"T_cam_to_base:\n{T_cam_to_base}")
    logger.info(f"RMS: {final_rms:.4f}mm | Max: {np.max(final_errors):.4f}mm | Mean: {np.mean(final_errors):.4f}mm")
    
    for i, e in enumerate(final_errors):
        logger.info(f"  组{i+1}: {e:.4f} mm{' ⚠' if e > final_rms*2 else ''}")
    
    logger.info("=" * 60)
    
    return {
        'T_cam_to_base': T_cam_to_base,
        'RMS_error': final_rms,
        'Max_error': np.max(final_errors),
        'total_samples': total_samples,
        'valid_samples': len(cur_robot)
    }


def find_latest_csv():
    base_dir = Path(__file__).resolve().parent
    for d in sorted(base_dir.glob("calib_data_*"), reverse=True):
        csv_path = d / "calibration_log.csv"
        if csv_path.exists():
            return str(csv_path)
    return None


if __name__ == "__main__":
    csv_path = find_latest_csv()
    if csv_path is None:
        csv_path = os.path.join(BASE_DIR, "calib_data_20260403_151008/calibration_log.csv")
    
    if not os.path.exists(csv_path):
        logger.error(f"文件不存在: {csv_path}")
        sys.exit(1)
    
    result = do_calibration_4point(csv_path)
    
    result_dir = Path(csv_path).parent
    with open(str(result_dir / "calibration_result.json"), 'w') as f:
        json.dump({
            'T_cam_to_base': result['T_cam_to_base'].tolist(),
            'RMS_error': float(result['RMS_error']),
            'Max_error': float(result['Max_error']),
        }, f, indent=2)
    
    logger.info(f"结果已保存: {result_dir / 'calibration_result.json'}")