import os
import sys
import time
import traceback

import cv2
import numpy as np
import pandas as pd
import open3d as o3d
import tkinter as tk
from pathlib import Path
from loguru import logger
from tkinter import ttk, messagebox

import megaphase

BASE_DIR = Path(__file__).resolve().parent.parent
LIBS_DIR = os.path.join(BASE_DIR, "libs")
sys.path.append(str(LIBS_DIR))

try:
    import robot.jaka as jaka
    import robot.fanuc as fanuc
    import robot.flexiv as flexiv
    from sphere_fit import fit_sphere_least_squares
except ImportError as e:
    logger.error(f"Import private package error: {traceback.format_exc()}")
    sys.exit(-1)


def cluster_and_extract_largest(pcd, eps=0.1, min_points=16, voxel_size=0.04):
    """点云聚类，提取最大的聚类"""
    downpcd = pcd.voxel_down_sample(voxel_size=voxel_size)

    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        labels = np.array(downpcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))

    max_label = labels.max()
    logger.info(f"稀疏点云聚类数量: {max_label + 1}")

    if max_label < 0:
        logger.info("未发现任何有效聚类")
        return pcd
    
    valid_labels = labels[labels >= 0]
    counts = np.bincount(valid_labels)
    max_cluster_idx = np.argmax(counts)

    sparse_max_indices = np.where(labels == max_cluster_idx)[0]
    sparse_main_cluster = downpcd.select_by_index(sparse_max_indices)

    dists = pcd.compute_point_cloud_distance(sparse_main_cluster)
    dists = np.asarray(dists)
    distance_threshold = voxel_size * 1.5
    dense_main_indices = np.where(dists <= distance_threshold)[0]

    dense_main_cluster = pcd.select_by_index(dense_main_indices)
    return dense_main_cluster


def fit_sphere_center_from_4_points(points_in_base, ball_radius):
    """
    已知球半径，从表面接触点求球心位置
    
    Args:
        points_in_base: [N, 3] 表面接触点在基坐标系下的坐标，N>=4
        ball_radius: 标定球半径(mm)
    
    Returns:
        center: 球心在基坐标系下位置 [3,]
    """
    points = np.array(points_in_base)
    N = len(points)
    
    if N < 4:
        raise ValueError(f"至少需要4个接触点，当前只有{N}个")
    
    # 构建线性方程组: A @ center = b
    # 利用 ||P_i - C||^2 = R^2
    # P_0^2 - P_i^2 = 2(P_0 - P_i)·C
    P0 = points[0]
    d0 = np.dot(P0, P0)
    
    A = np.zeros((N - 1, 3))
    b = np.zeros(N - 1)
    
    for i in range(1, N):
        Pi = points[i]
        A[i-1] = 2 * (P0 - Pi)
        b[i-1] = d0 - np.dot(Pi, Pi)
    
    # 最小二乘求解
    center, residuals, rank, singular = np.linalg.lstsq(A, b, rcond=None)
    
    # 验证
    distances = np.linalg.norm(points - center, axis=1)
    radius_error = np.std(distances)
    logger.info(f"球心拟合: center={np.round(center, 2)}, "
                f"实际半径均值={np.mean(distances):.2f}mm, 标准差={radius_error:.3f}mm")
    
    if radius_error > 1.0:
        logger.warning(f"球心拟合误差较大(标准差={radius_error:.3f}mm)，建议重新采集")
    
    return center


class CalibApp:
    """
    双工位标定数据采集工具 (4点尖针法)
    
    场景:
    - 工位1: 固定3D相机，拍摄标定球 → 得到球心在相机下位置
    - 工位2: 机械臂末端尖针触碰标定球表面4个不同位置 → 拟合球心 → 计算TCP
    
    采集数据:
    - 工位1: 标定球在相机坐标系下的位置 (Ball_X, Ball_Y, Ball_Z)
    - 工位2: 机械臂末端位姿 (Robot_X~Robot_Rz) + 球心在末端下位置 (TCP_X, TCP_Y, TCP_Z)
    """
    
    def __init__(self, _root):
        self.root = _root
        self.root.title("双工位标定工具 (4点尖针法)")
        self.root.geometry("1050x850")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.base_dir = os.path.join(os.path.dirname(__file__), "calib_data_" + time.strftime("%Y%m%d_%H%M%S"))
        self.csv_path = os.path.join(self.base_dir, "calibration_log.csv")

        # ===== 标定参数 =====
        self.ball_radius = 15.0          # 标定球半径(mm)
        self.tip_tcp = np.array([0.0, 0.0, -100.0])  # 针尖在末端坐标系下位置
        
        # ===== 数据列 =====
        self.columns = [
            "ID",
            "Robot_X", "Robot_Y", "Robot_Z", "Robot_Rx", "Robot_Ry", "Robot_Rz",
            "Ball_X", "Ball_Y", "Ball_Z",
            "TCP_X", "TCP_Y", "TCP_Z"
        ]
        self.df = pd.DataFrame(columns=self.columns)

        # 设备
        self.camera = None
        self.robot = None

        # 工位1临时数据
        self.temp_pcd = None
        self.temp_ball_center = None

        # 工位2临时数据 (4点触碰)
        self.touch_points_in_base = []   # 触碰点在基座下坐标
        self.touch_poses = []            # 触碰时的末端位姿
        self.temp_robot_pose = None      # 最后一次触碰的末端位姿
        self.temp_tcp = None             # 球心在末端下位置(TCP)

        self._setup_gui()
        os.makedirs(self.base_dir, exist_ok=True)
        logger.info(f"数据保存目录: {self.base_dir}")
        logger.info(f"标定球半径: {self.ball_radius}mm, 针尖TCP: {self.tip_tcp}")

    def _setup_gui(self):
        """构建图形界面"""
        # ========== 参数设置区 ==========
        param_frame = tk.LabelFrame(self.root, text="标定参数", padx=10, pady=10)
        param_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(param_frame, text="球半径(mm):").grid(row=0, column=0, padx=5, pady=5, sticky=tk.E)
        self.entry_ball_r = tk.Entry(param_frame, width=8)
        self.entry_ball_r.insert(0, str(self.ball_radius))
        self.entry_ball_r.grid(row=0, column=1, padx=5, pady=5)

        tk.Label(param_frame, text="针尖TCP:").grid(row=0, column=2, padx=5, pady=5, sticky=tk.E)
        self.entry_tx = tk.Entry(param_frame, width=7)
        self.entry_tx.insert(0, str(self.tip_tcp[0]))
        self.entry_tx.grid(row=0, column=3, padx=2)
        self.entry_ty = tk.Entry(param_frame, width=7)
        self.entry_ty.insert(0, str(self.tip_tcp[1]))
        self.entry_ty.grid(row=0, column=4, padx=2)
        self.entry_tz = tk.Entry(param_frame, width=7)
        self.entry_tz.insert(0, str(self.tip_tcp[2]))
        self.entry_tz.grid(row=0, column=5, padx=2)

        self.btn_apply_param = tk.Button(
            param_frame, text="应用", command=self.apply_parameters, width=8, bg="#fff2cc"
        )
        self.btn_apply_param.grid(row=0, column=6, padx=15)

        # ========== 设备连接区 ==========
        config_frame = tk.LabelFrame(self.root, text="设备连接", padx=10, pady=10)
        config_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(config_frame, text="相机(工位1):").grid(row=0, column=0, padx=5, pady=5, sticky=tk.E)
        self.btn_connect_cam = tk.Button(
            config_frame, text="连接相机", command=self.connect_camera, width=12, bg="#d9ead3"
        )
        self.btn_connect_cam.grid(row=0, column=1, padx=5, pady=5)

        tk.Label(config_frame, text="机械臂(工位2):").grid(row=1, column=0, padx=5, pady=5, sticky=tk.E)
        self.robot_type = ttk.Combobox(
            config_frame, values=["Jaka", "Fanuc", "Flexiv"], width=10, state="readonly"
        )
        self.robot_type.set("Jaka")
        self.robot_type.grid(row=1, column=1, padx=5, pady=5)

        tk.Label(config_frame, text="IP:").grid(row=1, column=2, padx=5, pady=5)
        self.robot_ip = tk.Entry(config_frame, width=15)
        self.robot_ip.insert(0, "192.168.1.111")
        self.robot_ip.grid(row=1, column=3, padx=5, pady=5)

        self.btn_connect_robot = tk.Button(
            config_frame, text="连接机械臂", command=self.connect_robot, width=12, bg="#d9ead3"
        )
        self.btn_connect_robot.grid(row=1, column=4, padx=10, pady=5)

        tk.Label(
            config_frame,
            text="※ 工位1: 相机拍球心 | 工位2: 尖针4点触碰球面 → 拟合球心+TCP",
            fg="blue", font=("Arial", 9)
        ).grid(row=2, column=0, columnspan=5, pady=5)

        # ========== 操作按钮区 ==========
        ctrl_frame = tk.Frame(self.root)
        ctrl_frame.pack(pady=10, fill=tk.X)

        # 工位1
        s1_frame = tk.LabelFrame(ctrl_frame, text="工位1 (相机)", padx=5, pady=5)
        s1_frame.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

        self.btn_test_cam = tk.Button(
            s1_frame, text="测试相机", command=self.test_camera,
            height=1, width=15, bg="#fff2cc", state=tk.DISABLED
        )
        self.btn_test_cam.pack(pady=3)

        self.btn_station1 = tk.Button(
            s1_frame, text="拍摄标定球\n(工位1)", command=self.capture_station1,
            height=2, width=18, bg="#cfe2f3", state=tk.DISABLED
        )
        self.btn_station1.pack(pady=5)

        # 工位2
        s2_frame = tk.LabelFrame(ctrl_frame, text="工位2 (4点尖针触碰)", padx=5, pady=5)
        s2_frame.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

        self.touch_status = tk.Label(s2_frame, text="触碰: 0/4", fg="gray")
        self.touch_status.pack(pady=3)

        self.btn_record = tk.Button(
            s2_frame, text="记录触碰点", command=self.record_touch_point,
            height=1, width=18, bg="#d9ead3", state=tk.DISABLED
        )
        self.btn_record.pack(pady=2)

        self.btn_compute = tk.Button(
            s2_frame, text="计算球心+TCP", command=self.compute_ball_center,
            height=2, width=18, bg="#e8d5b7", state=tk.DISABLED
        )
        self.btn_compute.pack(pady=3)

        self.btn_reset = tk.Button(
            s2_frame, text="重置", command=self.reset_touch_points,
            height=1, width=10, bg="#f4cccc"
        )
        self.btn_reset.pack(pady=2)

        # 保存 & 删除
        btn_frame = tk.Frame(ctrl_frame)
        btn_frame.pack(side=tk.LEFT, padx=15)

        self.btn_save = tk.Button(
            btn_frame, text="保存\n配对数据", command=self.save_paired_data,
            height=2, width=12, bg="#6d9eeb", state=tk.DISABLED, font=("Arial", 10, "bold")
        )
        self.btn_save.pack(pady=5)

        self.btn_delete = tk.Button(
            btn_frame, text="删除\n最后一组", command=self.delete_last_data,
            height=2, width=12, bg="#f4cccc"
        )
        self.btn_delete.pack(pady=5)

        # 状态
        info_frame = tk.LabelFrame(ctrl_frame, text="状态", padx=5, pady=5)
        info_frame.pack(side=tk.RIGHT, padx=10, fill=tk.BOTH)

        self.status_label = tk.Label(info_frame, text="等待连接设备...", font=("Arial", 11))
        self.status_label.pack(pady=5)

        self.s1_status = tk.Label(info_frame, text="工位1: 未采集", fg="gray")
        self.s1_status.pack(pady=2)

        self.s2_status = tk.Label(info_frame, text="工位2: 未采集", fg="gray")
        self.s2_status.pack(pady=2)

        self.count_label = tk.Label(info_frame, text="进度: 0 / 15", font=("Arial", 11, "bold"), fg="blue")
        self.count_label.pack(pady=5)

        # ========== 数据表格 ==========
        table_frame = tk.Frame(self.root)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.tree = ttk.Treeview(table_frame, columns=self.columns, show='headings', height=10)
        col_w = {"ID": 30,
                 "Robot_X": 60, "Robot_Y": 60, "Robot_Z": 60,
                 "Robot_Rx": 60, "Robot_Ry": 60, "Robot_Rz": 60,
                 "Ball_X": 60, "Ball_Y": 60, "Ball_Z": 60,
                 "TCP_X": 55, "TCP_Y": 55, "TCP_Z": 55}
        for col in self.columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=col_w.get(col, 60), anchor=tk.CENTER)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)

        # ========== 操作提示 ==========
        tips_frame = tk.LabelFrame(self.root, text="操作流程 (4点尖针法)", padx=10, pady=5)
        tips_frame.pack(fill=tk.X, padx=10, pady=5)

        tips_text = (
            "【参数】确认球半径和针尖TCP参数\n"
            "【工位1】标定球放工位1 → 点击【拍摄标定球】\n"
            "【工位2】尖针触碰球面4个位置(前/后/左/右尽量分散):\n"
            "         移到位置1 → 【记录触碰点】→ 位置2 → 【记录】→ 位置3 → 【记录】→ 位置4 → 【记录】\n"
            "         4点记录完后 → 点击【计算球心+TCP】\n"
            "【保存】工位1和工位2都采集完成后 → 点击【保存配对数据】\n"
            "【重复】改变机械臂整体姿态，重复以上步骤，采集12-18组"
        )
        tk.Label(tips_frame, text=tips_text, justify=tk.LEFT, fg="gray", font=("Arial", 9)).pack(anchor=tk.W)

    # ==================== 参数 ====================

    def apply_parameters(self):
        """应用标定参数"""
        try:
            self.ball_radius = float(self.entry_ball_r.get())
            self.tip_tcp = np.array([
                float(self.entry_tx.get()),
                float(self.entry_ty.get()),
                float(self.entry_tz.get())
            ])
            self.status_label.config(
                text=f"参数已应用: R={self.ball_radius}mm, TCP={self.tip_tcp}", fg="green"
            )
            logger.info(f"参数更新: R={self.ball_radius}, TCP={self.tip_tcp}")
        except ValueError:
            messagebox.showerror("错误", "请输入有效数值")

    # ==================== 设备连接 ====================

    def instantiate_robot(self, r_type, ip):
        if r_type == "Jaka":
            return jaka.JakaRobot(ip)
        elif r_type == "Fanuc":
            return fanuc.FanucRobot(ip)
        elif r_type == "Flexiv":
            return flexiv.FlexivRobot(ip)
        else:
            raise ValueError(f"未知的机器人类型: {r_type}")

    def connect_robot(self):
        try:
            self.status_label.config(text="正在连接机械臂...")
            self.root.update()
            r_type = self.robot_type.get()
            r_ip = self.robot_ip.get().strip()
            if not r_ip:
                messagebox.showerror("错误", "请输入IP")
                return
            self.robot = self.instantiate_robot(r_type, r_ip)
            pose = self.robot.get_cartesian_position()
            logger.info(f"机械臂连接成功: {np.round(pose, 2)}")
            self.btn_connect_robot.config(bg="#93c47d", text="✓ 已连接")
            messagebox.showinfo("成功", "机械臂连接成功！")
            self.check_ready_state()
        except Exception as e:
            logger.error(f"机械臂连接失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"连接失败:\n{e}")
            self.status_label.config(text="机械臂连接失败", fg="red")

    def connect_camera(self):
        try:
            self.status_label.config(text="正在连接相机...")
            self.root.update()
            devices = megaphase.CameraWrapper.list_devices()
            if not devices:
                raise Exception("未找到相机设备")
            self.camera = megaphase.CameraWrapper()
            if not self.camera.open(devices[0]['serial_number'], 5000):
                raise Exception("无法连接到相机")
            settings_path = os.path.join(BASE_DIR, "config", "SizectorS_Settings.mpset")
            if os.path.exists(settings_path):
                self.camera.load_settings_from_file(settings_path)
            self.btn_connect_cam.config(bg="#93c47d", text="✓ 已连接")
            messagebox.showinfo("成功", "相机连接成功！")
            self.status_label.config(text="相机已连接", fg="black")
            self.btn_connect_cam.config(state=tk.DISABLED)
            self.btn_test_cam.config(state=tk.NORMAL)
            self.check_ready_state()
        except Exception as e:
            logger.error(f"相机连接失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"连接失败:\n{e}")
            self.status_label.config(text="相机连接失败", fg="red")

    def check_ready_state(self):
        if self.robot and self.camera:
            self.btn_station1.config(state=tk.NORMAL)
            self.btn_record.config(state=tk.NORMAL)
            self.reset_touch_points()
            self.status_label.config(text="✓ 设备就绪", fg="green")

    # ==================== 4点触碰 ====================

    def reset_touch_points(self):
        self.touch_points_in_base = []
        self.touch_poses = []
        self.temp_robot_pose = None
        self.temp_tcp = None
        self.touch_status.config(text="触碰: 0/4", fg="gray")
        self.btn_compute.config(state=tk.DISABLED)
        self.s2_status.config(text="工位2: 未采集", fg="gray")
        logger.info("触碰点已重置")

    def record_touch_point(self):
        """记录针尖触碰球面的一个点"""
        try:
            from scipy.spatial.transform import Rotation as R
            
            pose = self.robot.get_cartesian_position()
            t = pose[:3]
            rpy = pose[3:]
            R_mat = R.from_euler('xyz', rpy, degrees=True).as_matrix()
            
            # 针尖在基座下位置
            tip_in_base = t + R_mat @ self.tip_tcp
            
            self.touch_points_in_base.append(tip_in_base)
            self.touch_poses.append(pose)
            
            n = len(self.touch_points_in_base)
            color = "blue" if n < 4 else "green"
            self.touch_status.config(text=f"触碰: {n}/4", fg=color)
            
            logger.info(f"触碰点{n}: tip={np.round(tip_in_base, 2)}")
            self.status_label.config(text=f"已记录 {n}/4", fg="black")
            
            if n >= 4:
                self.btn_compute.config(state=tk.NORMAL, bg="#e8d5b7")
                self.status_label.config(text="已记录4点，可以计算球心", fg="green")
                
        except Exception as e:
            logger.error(f"记录触碰点失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"记录失败:\n{e}")

    def compute_ball_center(self):
        """从4个触碰点拟合球心，计算TCP"""
        if len(self.touch_points_in_base) < 4:
            messagebox.showwarning("警告", "至少需要4个触碰点")
            return
        
        try:
            from scipy.spatial.transform import Rotation as R
            
            # 1. 拟合球心在基座下
            center_in_base = fit_sphere_center_from_4_points(
                self.touch_points_in_base, self.ball_radius
            )
            
            # 2. 用最后一次触碰位姿，计算球心在末端下(TCP)
            last_pose = self.touch_poses[-1]
            t = last_pose[:3]
            rpy = last_pose[3:]
            R_mat = R.from_euler('xyz', rpy, degrees=True).as_matrix()
            tcp = R_mat.T @ (center_in_base - t)
            
            self.temp_tcp = tcp
            self.temp_robot_pose = last_pose
            
            # 3. 验证
            distances = np.linalg.norm(np.array(self.touch_points_in_base) - center_in_base, axis=1)
            
            msg = (f"球心基座: [{center_in_base[0]:.2f}, {center_in_base[1]:.2f}, {center_in_base[2]:.2f}]\n"
                   f"TCP(末端): [{tcp[0]:.2f}, {tcp[1]:.2f}, {tcp[2]:.2f}]\n"
                   f"触碰距离: {np.mean(distances):.2f}±{np.std(distances):.2f}mm")
            
            self.s2_status.config(
                text=f"工位2: ✓ TCP=({tcp[0]:.1f},{tcp[1]:.1f},{tcp[2]:.1f})", fg="green"
            )
            self.status_label.config(text="球心拟合完成", fg="green")
            
            logger.info(f"球心拟合: base={np.round(center_in_base,2)}, tcp={np.round(tcp,2)}")
            messagebox.showinfo("拟合完成", msg)
            
            if self.temp_ball_center is not None:
                self.btn_save.config(state=tk.NORMAL, bg="#6d9eeb")
                
        except Exception as e:
            logger.error(f"球心拟合失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"拟合失败:\n{e}")

    # ==================== 工位1 ====================

    def test_camera(self):
        try:
            self.status_label.config(text="测试相机...")
            self.root.update()
            center, radius, pcd = self._detect_ball()
            if center is None:
                self.status_label.config(text="未检测到标定球", fg="orange")
                return
            self.status_label.config(
                text=f"球心: [{center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}]", fg="green"
            )
            self._visualize(pcd, center, "测试")
        except Exception as e:
            logger.error(f"测试失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"{e}")

    def capture_station1(self):
        try:
            self.status_label.config(text="工位1: 拍摄中...")
            self.root.update()
            center, radius, pcd = self._detect_ball()
            if center is None:
                self.status_label.config(text="未检测到标定球", fg="orange")
                return
            self.temp_ball_center = center
            self.temp_pcd = pcd
            self._visualize(pcd, center, f"工位1 [{center[0]:.1f},{center[1]:.1f},{center[2]:.1f}]")
            self.s1_status.config(
                text=f"工位1: ✓ ({center[0]:.1f},{center[1]:.1f},{center[2]:.1f})", fg="blue"
            )
            self.status_label.config(text="工位1已采集", fg="black")
            if self.temp_tcp is not None:
                self.btn_save.config(state=tk.NORMAL, bg="#6d9eeb")
        except Exception as e:
            logger.error(f"工位1失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"{e}")

    # ==================== 球体检测 ====================

    def _detect_ball(self):
        pcl_np, gray = self.camera.fire_trigger_with_result()
        logger.info(f"点云形状: {pcl_np.shape}")
        if pcl_np is None or pcl_np.size == 0:
            return None, None, None
        valid_mask = ~np.isnan(pcl_np[..., 0])
        valid_points = pcl_np[valid_mask]
        if len(valid_points) < 100:
            logger.warning(f"点云过少: {len(valid_points)}")
            return None, None, None
        valid_colors = gray[valid_mask]
        valid_colors_rgb = np.repeat(valid_colors[:, np.newaxis], 3, axis=1) / 255.0
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(valid_points)
        pcd.colors = o3d.utility.Vector3dVector(valid_colors_rgb)
        pcd = pcd.voxel_down_sample(voxel_size=0.005)
        _, ind = pcd.remove_radius_outlier(nb_points=16, radius=0.2)
        pcd = pcd.select_by_index(ind)
        pcd = cluster_and_extract_largest(pcd)
        points = np.asarray(pcd.points)
        if len(points) < 50:
            return None, None, None
        center, radius = fit_sphere_least_squares(points)
        return center, radius, pcd

    def _visualize(self, pcd, center, title=""):
        pcd.paint_uniform_color([0, 0.8, 0])
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=5)
        sphere.translate(center)
        sphere.paint_uniform_color([1, 0, 0])
        ctr = o3d.geometry.TriangleMesh.create_sphere(radius=2)
        ctr.translate(center)
        ctr.paint_uniform_color([1, 1, 0])
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
        o3d.visualization.draw_geometries(
            [pcd, sphere, ctr, coord], window_name=f"拟合 - {title}", width=800, height=600
        )

    # ==================== 保存 ====================

    def save_paired_data(self):
        if self.temp_ball_center is None:
            messagebox.showwarning("警告", "请先采集工位1")
            return
        if self.temp_tcp is None:
            messagebox.showwarning("警告", "请先采集工位2(4点+计算)")
            return

        idx = len(self.df) + 1
        new_row = [idx, *self.temp_robot_pose, *self.temp_ball_center, *self.temp_tcp]
        self.df.loc[len(self.df)] = new_row
        self.df.to_csv(self.csv_path, index=False)

        if self.temp_pcd is not None:
            o3d.io.write_point_cloud(
                str(Path(self.base_dir) / f"station1_{idx}.ply"), self.temp_pcd, write_ascii=True
            )

        formatted = [f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v) for v in new_row]
        self.tree.insert("", tk.END, values=formatted)
        self.tree.yview_moveto(1)

        # 重置
        self.temp_ball_center = None
        self.temp_pcd = None
        self.reset_touch_points()
        self.s1_status.config(text="工位1: 未采集", fg="gray")
        self.btn_save.config(state=tk.DISABLED)

        count = len(self.df)
        self.count_label.config(text=f"进度: {count} / 15")
        self.status_label.config(text=f"✓ 已保存第{idx}组", fg="green")

        if count >= 15:
            messagebox.showinfo("完成", f"已采集15组！\n数据: {self.csv_path}")

    # ==================== 删除 ====================

    def delete_last_data(self):
        if len(self.df) == 0:
            messagebox.showwarning("警告", "无数据")
            return
        last = len(self.df)
        if messagebox.askyesno("确认", f"删除第{last}组？"):
            self.df = self.df.iloc[:-1]
            self.df.to_csv(self.csv_path, index=False)
            children = self.tree.get_children()
            if children:
                self.tree.delete(children[-1])
            pp = Path(self.base_dir) / f"station1_{last}.ply"
            if pp.exists():
                pp.unlink()
            self.count_label.config(text=f"进度: {len(self.df)} / 15")
            self.status_label.config(text=f"已删除，剩余{len(self.df)}组", fg="orange")

    def on_closing(self):
        if self.camera is not None:
            try:
                self.camera.close()
                del self.camera
            except:
                pass
        if hasattr(self, 'robot') and self.robot is not None:
            try:
                if hasattr(self.robot, 'disconnect'):
                    self.robot.disconnect()
            except:
                pass
        self.root.destroy()


if __name__ == "__main__":
    logger.add(
        f"calib_4point_{time.strftime('%Y%m%d_%H%M%S')}.log",
        rotation="10 MB", retention="7 days", level="INFO"
    )
    logger.info("=" * 50)
    logger.info("双工位标定工具 (4点尖针法)")
    logger.info("=" * 50)
    root = tk.Tk()
    app = CalibApp(root)
    root.mainloop()