import numpy as np
import pandas as pd
import open3d as o3d
from loguru import logger
from scipy.optimize import least_squares


def fit_sphere_algebraic(points):
    """
    (初值用) 快速代数最小二乘法拟合球面
    虽然在半球视角上有偏差，但非常适合作为非线性优化的良好初值。
    """
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    A = np.c_[2 * x, 2 * y, 2 * z, np.ones(len(points))]
    b = x ** 2 + y ** 2 + z ** 2
    C, residuals, rank, singular_values = np.linalg.lstsq(A, b, rcond=None)

    xc, yc, zc = C[0], C[1], C[2]
    radius = np.sqrt(C[3] + xc ** 2 + yc ** 2 + zc ** 2)

    return np.array([xc, yc, zc]), radius


def geometric_error_floating_radius(params, points):
    """ 误差函数: 浮动半径的真实几何距离 """
    xc, yc, zc, r = params
    distances = np.linalg.norm(points - np.array([xc, yc, zc]), axis=1)
    return distances - r


def geometric_error_fixed_radius(params, points, fixed_r):
    """ 误差函数: 锁定理论半径的真实几何距离 """
    xc, yc, zc = params
    distances = np.linalg.norm(points - np.array([xc, yc, zc]), axis=1)
    return distances - fixed_r


def fit_sphere_ultimate(points, known_radius=None):
    """
    [终极精度] 带有鲁棒损失函数的非线性几何拟合

    :param points: 必须是未经降采样的全量原始有效点云
    :param known_radius: [强推] 如果知道标定球的精确物理半径，传入它(mm)
    """
    init_center, init_radius = fit_sphere_algebraic(points)
    if known_radius is None:
        logger.warning("未提供精确球体半径，将同时优化坐标与半径。建议提供真实半径以获得最高精度。")
        init_params = np.array([init_center[0], init_center[1], init_center[2], init_radius])
        res = least_squares(
            geometric_error_floating_radius,
            init_params,
            args=(points,),
            loss='huber',
            f_scale=0.05,
            method='trf'
        )
        return res.x[:3], res.x[3]
    else:
        logger.info(f"已锁定物理真值半径: {known_radius:.4f} mm")
        init_params = init_center
        res = least_squares(
            geometric_error_fixed_radius,
            init_params,
            args=(points, known_radius),
            loss='huber',
            f_scale=0.05,
            method='trf'
        )
        return res.x, known_radius


def extract_main_sphere_high_precision(pcd, sphere_radius=None):
    """
    高精度球体点云提取
    """
    logger.info(f"原始稠密点云数量: {len(pcd.points)}")
    downpcd = pcd.voxel_down_sample(voxel_size=1.0)

    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        labels = np.array(downpcd.cluster_dbscan(eps=2.5, min_points=10, print_progress=False))

    if labels.max() < 0:
        raise ValueError("未发现有效聚类！")

    max_cluster_idx = np.argmax(np.bincount(labels[labels >= 0]))
    sparse_main_cluster = downpcd.select_by_index(np.where(labels == max_cluster_idx)[0])

    dists = np.asarray(pcd.compute_point_cloud_distance(sparse_main_cluster))
    dense_main_indices = np.where(dists <= 2.0)[0]
    dense_sphere = pcd.select_by_index(dense_main_indices)

    dense_sphere, ind = dense_sphere.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.5)

    points = np.asarray(dense_sphere.points)
    c, r = fit_sphere_algebraic(points)
    target_r = sphere_radius if sphere_radius else r

    dists_to_center = np.linalg.norm(points - c, axis=1)
    valid_mask = np.abs(dists_to_center - target_r) < 1.5

    final_clean_sphere = dense_sphere.select_by_index(np.where(valid_mask)[0])
    logger.info(f"清洗完毕，最终用于极限拟合的极高质量点数: {len(final_clean_sphere.points)}")

    return final_clean_sphere


def main():
    ply_path = r"C:\Users\97434\Desktop\GlobalCalibration\calib_data_20260403_151008\1.ply"
    pcd = o3d.io.read_point_cloud(ply_path)

    if pcd.is_empty():
        logger.info(f"读取点云失败，请检查文件路径: {ply_path}")
        return

    logger.info("开始处理...")

    TRUE_PHYSICAL_RADIUS = None

    clean_pcd = extract_main_sphere_high_precision(pcd, sphere_radius=TRUE_PHYSICAL_RADIUS)

    points = np.asarray(clean_pcd.points)

    center, radius = fit_sphere_ultimate(points, known_radius=TRUE_PHYSICAL_RADIUS)

    logger.info("-" * 40)
    logger.info("高精拟合结果 (相机坐标系):")
    logger.info(f"球心坐标 (X, Y, Z): ({center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f})")
    logger.info(f"球体半径 R: {radius:.4f}")
    logger.info("-" * 40)

    clean_pcd.paint_uniform_color([0.0, 0.8, 0.0])
    sphere_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere_mesh.translate(center)
    sphere_mesh.compute_vertex_normals()
    sphere_wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(sphere_mesh)
    sphere_wireframe.paint_uniform_color([1.0, 0.0, 0.0])
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=radius * 0.5, origin=[0, 0, 0])

    o3d.visualization.draw_geometries(
        [clean_pcd, sphere_wireframe, coord_frame],
        window_name="Ultimate Sphere Fitting",
        width=1000,
        height=800
    )


if __name__ == "__main__":
    main()
