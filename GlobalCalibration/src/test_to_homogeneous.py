import numpy as np
from scipy.spatial.transform import Rotation as R

def quat_to_transform(pose_7d):
    """
    将7维位姿 [tx, ty, tz, qx, qy, qz, qw] 转换为4x4变换矩阵
    输入: pose_7d - 7个参数的数组 [tx, ty, tz, qx, qy, qz, qw]
    输出: 4x4齐次变换矩阵 (单位: mm)
    """
    # 提取平移 (米)
    t_m = pose_7d[0:3]
    t_mm = t_m * 1000.0
    
    # 提取四元数
    q = pose_7d[3:7]
    
    # 四元数转旋转矩阵
    rotation = R.from_quat(q)
    R_matrix = rotation.as_matrix()
    
    # 构建变换矩阵
    T = np.eye(4)
    T[0:3, 0:3] = R_matrix
    T[0:3, 3] = t_mm
    
    return T

def axis_angle_to_transform(axis, angle_deg, t_m):
    """
    将轴角+平移转换为4x4变换矩阵
    """
    # 归一化轴
    axis = axis / np.linalg.norm(axis)
    kx, ky, kz = axis
    theta = np.radians(angle_deg)
    t_mm = t_m * 1000.0
    
    # 罗德里格斯公式
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    K = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    I = np.eye(3)
    R = I + sin_t * K + (1 - cos_t) * np.dot(K, K)
    
    T = np.eye(4)
    T[0:3, 0:3] = R
    T[0:3, 3] = t_mm
    return T

# ================= 主程序 =================
print("="*70)
print("相机坐标系 → 机器人坐标系 变换矩阵生成器")
print("="*70)

print("\n请选择输入方式:")
print("1. 使用7维位姿值 [tx, ty, tz, qx, qy, qz, qw]")
print("2. 使用轴角+平移 [axis_x, axis_y, axis_z, angle_deg, tx, ty, tz]")

choice = input("请输入选择 (1 或 2): ")

if choice == '1':
    # 方式1: 使用7维位姿
    print("\n请输入7维位姿值 (用逗号分隔):")
    print("格式: tx, ty, tz, qx, qy, qz, qw")
    pose_input = input("例如: -0.753609, -0.089147, 1.108803, 0.012887, -0.697473, 0.715959, 0.027712\n")
    
    pose = np.array([float(x) for x in pose_input.split(',')])
    
    if len(pose) != 7:
        print(f"错误: 需要7个值，但收到了{len(pose)}个")
        exit()
    
    print(f"\n输入的位姿值:")
    print(f"  平移 (m): {pose[0:3]}")
    print(f"  四元数: {pose[3:7]}")
    
    # 计算变换矩阵
    T = quat_to_transform(pose)
    
elif choice == '2':
    # 方式2: 使用轴角+平移
    print("\n请输入轴角+平移 (用逗号分隔):")
    print("格式: axis_x, axis_y, axis_z, angle_deg, tx, ty, tz")
    axis_input = input("例如: -0.697531, 0.716019, 0.0277142, 178.523, -0.753609, -0.0891467, 1.1088\n")
    
    values = np.array([float(x) for x in axis_input.split(',')])
    
    if len(values) != 7:
        print(f"错误: 需要7个值，但收到了{len(values)}个")
        exit()
    
    axis = values[0:3]
    angle_deg = values[3]
    t_m = values[4:7]
    
    print(f"\n输入的数据:")
    print(f"  旋转轴: {axis}")
    print(f"  旋转角: {angle_deg}°")
    print(f"  平移 (m): {t_m}")
    
    # 计算变换矩阵
    T = axis_angle_to_transform(axis, angle_deg, t_m)

else:
    print("无效选择")
    exit()

# ================= 输出结果 =================
print("\n" + "="*70)
print("变换矩阵 T_cam_to_robot (单位: mm)")
print("="*70)
np.set_printoptions(suppress=True, precision=6)
print("[")
for i in range(4):
    row = T[i]
    row_str = "[" + ", ".join([f"{val:.6f}" for val in row]) + "]"
    if i < 3:
        print(f"  {row_str},")
    else:
        print(f"  {row_str}")
print("]")

# ================= 验证 =================
print("\n" + "="*70)
print("验证")
print("="*70)

R_mat = T[0:3, 0:3]
print(f"R^T @ R (单位矩阵):\n{np.dot(R_mat.T, R_mat)}")
print(f"行列式 det(R): {np.linalg.det(R_mat):.10f}")

# 提取轴角
trace_R = np.trace(R_mat)
theta = np.arccos(np.clip((trace_R - 1) / 2, -1, 1))
theta_deg = np.degrees(theta)
if np.sin(theta) > 1e-6:
    axis = np.array([R_mat[2,1] - R_mat[1,2],
                     R_mat[0,2] - R_mat[2,0],
                     R_mat[1,0] - R_mat[0,1]]) / (2 * np.sin(theta))
else:
    axis = np.array([1, 0, 0])

print(f"\n提取的轴角表示:")
print(f"  旋转轴: [{axis[0]:.6f}, {axis[1]:.6f}, {axis[2]:.6f}]")
print(f"  旋转角: {theta_deg:.6f}°")
print(f"  平移 (mm): [{T[0,3]:.6f}, {T[1,3]:.6f}, {T[2,3]:.6f}]")