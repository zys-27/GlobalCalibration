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


class CalibApp:
    def __init__(self, _root):
        self.root = _root
        self.root.title("全局统一标定工具")
        self.root.geometry("1000x800")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.base_dir = os.path.join(os.path.dirname(__file__), "calib_data_" + time.strftime("%Y%m%d_%H%M%S"))
        self.csv_path = os.path.join(self.base_dir, "calibration_log.csv")

        self.columns = [
            "ID",
            "S_X", "S_Y", "S_Z", "S_Rx", "S_Ry", "S_Rz",
            "C_X", "C_Y", "C_Z", "C_Rx", "C_Ry", "C_Rz",
            "Cam_X", "Cam_Y", "Cam_Z"
        ]
        self.df = pd.DataFrame(columns=self.columns)

        self.camera = None
        self.sphere_robot = None
        self.camera_robot = None

        self.temp_pcd = None
        self.temp_center = None
        self.temp_sphere_pose = None
        self.temp_camera_pose = None

        self._setup_gui()
        os.makedirs(self.base_dir, exist_ok=True)

    def _setup_gui(self):
        config_frame = tk.LabelFrame(self.root, text="设备连接配置", padx=10, pady=10)
        config_frame.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(config_frame, text="标定球机械臂:").grid(row=0, column=0, padx=5, pady=5)
        self.sphere_arm_type = ttk.Combobox(config_frame, values=["Jaka", "Fanuc", "Flexiv"], width=10,
                                            state="readonly")
        self.sphere_arm_type.set("Jaka")
        self.sphere_arm_type.grid(row=0, column=1, padx=5, pady=5)

        tk.Label(config_frame, text="IP:").grid(row=0, column=2, padx=5, pady=5)
        self.sphere_arm_ip = tk.Entry(config_frame, width=15)
        self.sphere_arm_ip.insert(0, "192.168.1.111")
        self.sphere_arm_ip.grid(row=0, column=3, padx=5, pady=5)

        tk.Label(config_frame, text="3D相机机械臂:").grid(row=1, column=0, padx=5, pady=5)
        self.camera_arm_type = ttk.Combobox(config_frame, values=["Jaka", "Fanuc", "Flexiv"], width=10,
                                            state="readonly")
        self.camera_arm_type.set("Fanuc")
        self.camera_arm_type.grid(row=1, column=1, padx=5, pady=5)

        tk.Label(config_frame, text="IP:").grid(row=1, column=2, padx=5, pady=5)
        self.camera_arm_ip = tk.Entry(config_frame, width=15)
        self.camera_arm_ip.insert(0, "192.168.1.100")
        self.camera_arm_ip.grid(row=1, column=3, padx=5, pady=5)

        self.btn_connect_robots = tk.Button(config_frame, text="连接机械臂", command=self.connect_robots, width=15)
        self.btn_connect_robots.grid(row=0, column=4, rowspan=2, padx=20, pady=5)

        self.btn_connect_cam = tk.Button(config_frame, text="连接3D相机", command=self.connect_camera, width=15)
        self.btn_connect_cam.grid(row=0, column=5, rowspan=2, padx=5, pady=5)

        ctrl_frame = tk.Frame(self.root)
        ctrl_frame.pack(pady=10, fill=tk.X)

        self.btn_capture = tk.Button(ctrl_frame, text="触发相机并获取坐标(标定)", command=self.capture_process, height=2,
                                     width=25, bg="#e1e1e1", state=tk.DISABLED)
        self.btn_capture.pack(side=tk.LEFT, padx=10)

        self.btn_test_cam = tk.Button(ctrl_frame, text="仅触发相机(测试拟合)", command=self.test_camera_process, height=2,
                                      width=20, bg="#e1e1e1", state=tk.DISABLED)
        self.btn_test_cam.pack(side=tk.LEFT, padx=10)

        self.status_label = tk.Label(ctrl_frame, text="等待连接设备...", font=("Arial", 12))
        self.status_label.pack(side=tk.LEFT, padx=10)

        self.count_label = tk.Label(ctrl_frame, text="进度: 0 / 35", font=("Arial", 12), fg="blue")
        self.count_label.pack(side=tk.RIGHT, padx=20)

        table_frame = tk.Frame(self.root)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.tree = ttk.Treeview(table_frame, columns=self.columns, show='headings')
        for col in self.columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=55, anchor=tk.CENTER)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

    def instantiate_robot(self, r_type, ip):
        if r_type == "Jaka":
            return jaka.JakaRobot(ip)
        elif r_type == "Fanuc":
            return fanuc.FanucRobot(ip)
        elif r_type == "Flexiv":
            return flexiv.FlexivRobot(ip)
        else:
            raise ValueError("未知的机器人类型")

    def connect_robots(self):
        try:
            self.status_label.config(text="正在连接机械臂...")
            self.root.update()

            s_type = self.sphere_arm_type.get()
            s_ip = self.sphere_arm_ip.get().strip()
            self.sphere_robot = self.instantiate_robot(s_type, s_ip)

            c_type = self.camera_arm_type.get()
            c_ip = self.camera_arm_ip.get().strip()
            self.camera_robot = self.instantiate_robot(c_type, c_ip)

            messagebox.showinfo("成功", "机械臂连接成功")
            self.check_ready_state()
        except Exception as e:
            logger.error(f"机械臂连接失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"机械臂连接失败: {e}")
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
                raise Exception("无法连接到指定相机")

            self.camera.load_settings_from_file(os.path.join(BASE_DIR, "config", "SizectorS_Settings.mpset"))

            messagebox.showinfo("成功", "相机连接并初始化成功")
            self.status_label.config(text="相机已连接...", fg="black")
            self.btn_connect_cam.config(state=tk.DISABLED)
            self.btn_test_cam.config(state=tk.NORMAL)
            self.check_ready_state()
        except Exception as e:
            logger.error(f"相机连接失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"相机连接失败: {e}")
            self.status_label.config(text="相机连接失败", fg="red")

    def check_ready_state(self):
        if self.sphere_robot and self.camera_robot and self.camera:
            self.btn_capture.config(state=tk.NORMAL)
            self.status_label.config(text="设备就绪，可以开始采集", fg="black")

    def test_camera_process(self):
        try:
            self.status_label.config(text="正在触发相机采图并拟合...", fg="black")
            self.root.update()

            center, radius, pcd = self._trigger_camera_logic()
            if center is None or pcd is None:
                self.status_label.config(text="测试失败：无法拟合球体或有效点云数量过少", fg="orange")
                return

            self.status_label.config(text=f"测试成功 拟合半径: {radius:.4f}", fg="green")
            self._visualize_result(pcd, center)

        except Exception as e:
            logger.error(f"相机测试触发失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"测试流程中断: {e}")
            self.status_label.config(text="相机测试失败", fg="red")

    def capture_process(self):
        try:
            self.status_label.config(text="正在读取机器人位姿...", fg="black")
            self.root.update()

            self.temp_sphere_pose = self.sphere_robot.get_cartesian_position()
            self.temp_camera_pose = self.camera_robot.get_cartesian_position()

            self.status_label.config(text="正在采集点云并拟合球心...")
            self.root.update()

            center, radius, pcd = self._trigger_camera_logic()
            if center is None or pcd is None:
                self.status_label.config(text="无法拟合球体或点云数量过少", fg="orange")
                return

            self.temp_center = center
            self.temp_pcd = pcd
            self._visualize_result(pcd, center)

            if messagebox.askyesno("确认数据", f"拟合半径: {radius:.4f}\n拟合球心: {center}\n是否保留该组数据?"):
                self.save_current_data()
            else:
                self.status_label.config(text="数据已舍弃", fg="orange")

        except Exception as e:
            logger.error(f"采集失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"采集流程中断: {e}")
            self.status_label.config(text="采集失败", fg="red")

    def _trigger_camera_logic(self):
        pcl_np, gray = self.camera.fire_trigger_with_result()
        logger.info(f"Receive PointCloud with shape: {pcl_np.shape}")
        logger.info(f"Receive 2D Image with shape: {gray.shape}")

        if pcl_np is None:
            return None, None, None

        if pcl_np.size > 0:
            valid_mask = ~np.isnan(pcl_np[..., 0])
            valid_points = pcl_np[valid_mask]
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
        else:
            return None, None, None

        center, radius = fit_sphere_least_squares(points)
        return center, radius, pcd

    def _visualize_result(self, pcd, center):
        pcd.paint_uniform_color([0, 0.8, 0])
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=5)
        sphere.translate(center)
        sphere.paint_uniform_color([1, 0, 0])
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
        o3d.visualization.draw_geometries([pcd, sphere, coord], window_name="请检查拟合效果并关闭窗口", width=800,
                                          height=600)

    def save_current_data(self):
        idx = len(self.df) + 1
        new_row = [
            idx,
            *self.temp_sphere_pose,
            *self.temp_camera_pose,
            *self.temp_center
        ]

        self.df.loc[len(self.df)] = new_row
        self.df.to_csv(self.csv_path, index=False)

        ply_name = f"{idx}.ply"
        o3d.io.write_point_cloud(str(Path(self.base_dir) / ply_name), self.temp_pcd, write_ascii=True)

        self.tree.insert("", tk.END, values=new_row)
        self.tree.yview_moveto(1)

        count = len(self.df)
        self.count_label.config(text=f"进度: {count} / 35")
        self.status_label.config(text=f"已保存第 {idx} 组数据", fg="green")

        if count >= 35:
            messagebox.showinfo("完成", "已完成所有数据采集！")

    def on_closing(self):
        if self.camera is not None:
            try:
                self.camera.close()
                del self.camera
            except Exception as e:
                logger.error(f"释放相机资源失败: {e}")

        if hasattr(self, 'camera_robot') and hasattr(self.camera_robot, 'disconnect'):
            try:
                self.camera_robot.disconnect()
            except:
                pass

        if hasattr(self, 'sphere_robot') and hasattr(self.sphere_robot, 'disconnect'):
            try:
                self.sphere_robot.disconnect()
            except:
                pass

        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = CalibApp(root)
    root.mainloop()
