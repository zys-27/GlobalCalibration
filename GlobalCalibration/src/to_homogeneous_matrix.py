import numpy as np

# ================= 1. 原始数据输入 =================

# 旋转轴：方向向量，无单位
axis = np.array(
    [
        float(x.strip())
        for x in input("请输入旋转轴 (无单位，例如 1, 0, 0): ").split(",")
    ]
)

# 检查旋转轴维度
if axis.shape != (3,):
    raise ValueError("旋转轴必须输入 3 个数，例如：1, 0, 0")

# 旋转角
angle_deg = float(input("请输入旋转角 (单位: 度): "))

# 平移向量，单位：m
t_m = np.array(
    [float(x.strip()) for x in input("请输入平移向量 (单位: m): ").split(",")]
)

# 检查平移向量维度
if t_m.shape != (3,):
    raise ValueError("平移向量必须输入 3 个数，例如：1, 2, 3")


# ================= 2. 参数预处理 =================

# 归一化旋转轴
axis_norm = np.linalg.norm(axis)

if axis_norm == 0:
    raise ValueError("旋转轴不能是零向量")

axis = axis / axis_norm

kx, ky, kz = axis

# 角度：度 -> 弧度
theta = np.radians(angle_deg)

# 平移：m -> mm
t_mm = t_m * 1000.0


# ================= 3. 罗德里格斯公式计算旋转矩阵 R =================

cos_t = np.cos(theta)
sin_t = np.sin(theta)

# 反对称矩阵 K
K = np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])

# 单位矩阵
I = np.eye(3)

# Rodrigues 公式
R = I + sin_t * K + (1 - cos_t) * (K @ K)


# ================= 4. 构建 4x4 齐次变换矩阵 =================

T = np.eye(4)

T[0:3, 0:3] = R
T[0:3, 3] = t_mm


# ================= 5. 输出结果 =================

np.set_printoptions(suppress=True, precision=6)

print("\n转换后的 4x4 变换矩阵 (平移单位: mm):")
print("[")

for i in range(4):
    row = T[i]

    row_str = "[" + ", ".join(f"{val:.6f}" for val in row) + "]"

    if i < 3:
        print(f"  {row_str},")
    else:
        print(f"  {row_str}")

print("]")


print("\n旋转矩阵 R:")
print(R)

print("\nR^T @ R:")
print(R.T @ R)

print("\ndet(R):")
print(np.linalg.det(R))