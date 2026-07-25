import numpy as np

# ================= 1. 原始数据输入 =================
# 旋转轴 (需要确保是单位向量)
axis = np.array([float(x) for x in input("请输入旋转轴 (单位: m): ").split(', ')])
# 旋转角 (角度值，需要转换为弧度)
angle_deg = float(input("请输入旋转角 (单位: 度): "))

# 平移向量 (单位: m)
t_m = np.array([float(x) for x in input("请输入平移向量 (单位: m): ").split(', ')])

# ================= 2. 参数预处理 =================
# 归一化旋转轴
axis = axis / np.linalg.norm(axis)
kx, ky, kz = axis
# 角度转弧度
theta = np.radians(angle_deg)
# 平移单位转换: m -> mm
t_mm = t_m * 1000.0
# ================= 3. 罗德里格斯公式计算 R =================
cos_t = np.cos(theta)
sin_t = np.sin(theta)
# 构建反对称矩阵 K
K = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
# R = I + sin(theta)*K + (1 - cos(theta))*K^2
I = np.eye(3)
R = I + sin_t * K + (1 - cos_t) * np.dot(K, K)
# ================= 4. 构建 4x4 齐次变换矩阵 =================
T = np.eye(4)
T[0:3, 0:3] = R
T[0:3, 3] = t_mm
# ================= 5. 输出结果 =================
np.set_printoptions(suppress=True, precision=6)
print("转换后的 4x4 变换矩阵 (单位: mm):")
# print(T)
print("[")
for i in range(4):
    row = T[i]
    row_str = "[" + ", ".join([f"{val:.6f}" for val in row]) + "]"
    if i < 3:
        print(f"  {row_str},")
    else:
        print(f"  {row_str}")
print("]")

# 位姿解析： 旋转轴：(-0.697531, 0.716019, 0.0277142) 。旋转角：178.523。
# 平移：(-0.753609, -0.0891467, 1.1088) 。
