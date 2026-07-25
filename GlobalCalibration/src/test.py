import numpy as np


def calculate_spatial_error(p1, p2):
    """
    计算两个三维点之间的空间距离（欧式距离）
    p1, p2: [x, y, z] 列表或 numpy 数组
    return: 空间距离 (mm)
    """
    p1 = np.array(p1)
    p2 = np.array(p2)

    diff = p1 - p2
    dist = np.linalg.norm(diff)

    return dist


if __name__ == "__main__":
    p_real = (-1.2059, -3.7523, 182.4341)
    p_target = [0, 0, 180]
    error = calculate_spatial_error(p_real, p_target)
    print(f"当前空间综合误差: {error:.4f} mm")
