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
    # 【不改】这个函数完全不变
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
        # ===== 改动1: 修改窗口标题 =====
        self.root.title("眼在手外标定工具 (Eye-to-Hand)")  # 原: "全局统一标定工具"
        self.root.geometry("1000x800")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.base_dir = os.path.join(os.path.dirname(__file__), "calib_data_" + time.strftime("%Y%m%d_%H%M%S"))
        self.csv_path = os.path.join(self.base_dir, "calibration_log.csv")

        # ===== 改动2: 简化数据列定义 =====
        # 原代码有15列 (ID + S_X~S_Rz + C_X~C_Rz + Cam_X~Cam_Z)
        # 现改为10列 (ID + Robot_X~Robot_Rz + Ball_X~Ball_Z)
        self.columns = [
            "ID",
            "Robot_X", "Robot_Y", "Robot_Z", "Robot_Rx", "Robot_Ry", "Robot_Rz",  # 机械臂位姿
            "Ball_X", "Ball_Y", "Ball_Z"  # 标定球在相机坐标系下的位置
        ]
        self.df = pd.DataFrame(columns=self.columns)

        # ===== 改动3: 简化设备实例变量 =====
        # 原: self.camera, self.sphere_robot, self.camera_robot
        # 现: self.camera, self.robot
        self.camera = None      # 固定3D相机
        self.robot = None       # 携带标定球的机械臂

        # ===== 改动4: 简化临时存储变量 =====
        # 原: self.temp_pcd, self.temp_center, self.temp_sphere_pose, self.temp_camera_pose
        # 现: self.temp_pcd, self.temp_ball_center, self.temp_robot_pose
        self.temp_pcd = None
        self.temp_ball_center = None    # 原: self.temp_center
        self.temp_robot_pose = None     # 原: self.temp_sphere_pose 和 self.temp_camera_pose

        self._setup_gui()
        os.makedirs(self.base_dir, exist_ok=True)

    def _setup_gui(self):
        config_frame = tk.LabelFrame(self.root, text="设备连接配置", padx=10, pady=10)
        config_frame.pack(fill=tk.X, padx=10, pady=5)

        # ===== 改动5: 简化为单个机械臂配置 =====
        # 原代码有两个机械臂的配置行（标定球机械臂 + 相机机械臂）
        # 现改为单个机械臂配置行
        
        # --- 机械臂配置行 ---
        tk.Label(config_frame, text="机械臂类型:").grid(row=0, column=0, padx=5, pady=5)
        # 原: self.sphere_arm_type 和 self.camera_arm_type
        self.robot_type = ttk.Combobox(config_frame, values=["Jaka", "Fanuc", "Flexiv"], width=10,
                                       state="readonly")
        self.robot_type.set("Jaka")
        self.robot_type.grid(row=0, column=1, padx=5, pady=5)

        tk.Label(config_frame, text="IP:").grid(row=0, column=2, padx=5, pady=5)
        # 原: self.sphere_arm_ip 和 self.camera_arm_ip
        self.robot_ip = tk.Entry(config_frame, width=15)
        self.robot_ip.insert(0, "192.168.1.111")  # 原: sphere_arm_ip
        self.robot_ip.grid(row=0, column=3, padx=5, pady=5)

        # 原: self.btn_connect_robots (连接两个机械臂)
        self.btn_connect_robot = tk.Button(config_frame, text="连接机械臂", command=self.connect_robot, width=15)
        self.btn_connect_robot.grid(row=0, column=4, padx=20, pady=5)

        self.btn_connect_cam = tk.Button(config_frame, text="连接3D相机", command=self.connect_camera, width=15)
        self.btn_connect_cam.grid(row=0, column=5, padx=5, pady=5)

        # ===== 改动6: 新增配置说明标签 =====
        # 原代码没有这个提示
        tk.Label(config_frame, 
                text="※ 相机固定在外，机械臂末端携带标定球运动到不同位置", 
                fg="blue").grid(row=1, column=0, columnspan=6, pady=5)

        ctrl_frame = tk.Frame(self.root)
        ctrl_frame.pack(pady=10, fill=tk.X)

        self.btn_capture = tk.Button(ctrl_frame, text="采集标定数据", command=self.capture_process, height=2,
                                     width=25, bg="#e1e1e1", state=tk.DISABLED)
        self.btn_capture.pack(side=tk.LEFT, padx=10)

        self.btn_test_cam = tk.Button(ctrl_frame, text="仅测试相机", command=self.test_camera_process, height=2,
                                      width=20, bg="#e1e1e1", state=tk.DISABLED)
        self.btn_test_cam.pack(side=tk.LEFT, padx=10)

        # ===== 改动7: 新增删除按钮 =====
        # 原代码没有这个按钮
        self.btn_delete_last = tk.Button(ctrl_frame, text="删除最后一组", command=self.delete_last_data, height=2,
                                         width=15, bg="#ffcccc")
        self.btn_delete_last.pack(side=tk.LEFT, padx=10)

        self.status_label = tk.Label(ctrl_frame, text="等待连接设备...", font=("Arial", 12))
        self.status_label.pack(side=tk.LEFT, padx=10)

        # ===== 改动8: 修改目标采集数量 =====
        # 原: "进度: 0 / 35"
        self.count_label = tk.Label(ctrl_frame, text="进度: 0 / 20", font=("Arial", 12), fg="blue")
        self.count_label.pack(side=tk.RIGHT, padx=20)

        table_frame = tk.Frame(self.root)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.tree = ttk.Treeview(table_frame, columns=self.columns, show='headings')
        for col in self.columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=80, anchor=tk.CENTER)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        # ===== 改动9: 新增操作提示面板 =====
        # 原代码没有这个面板
        tips_frame = tk.LabelFrame(self.root, text="操作提示", padx=10, pady=5)
        tips_frame.pack(fill=tk.X, padx=10, pady=5)
        
        tips_text = (
            "1. 将标定球固定在机械臂末端\n"
            "2. 移动机械臂，使标定球出现在相机视野的不同位置\n"
            "3. 每次移动到新位置后，点击'采集标定数据'\n"
            "4. 建议采集15-25组数据，位置分布尽量均匀\n"
            "5. 确保标定球在各个位置都能被相机清晰拍摄"
        )
        tk.Label(tips_frame, text=tips_text, justify=tk.LEFT, fg="gray").pack(anchor=tk.W)

    def instantiate_robot(self, r_type, ip):
        # 【不改】这个函数完全不变
        if r_type == "Jaka":
            return jaka.JakaRobot(ip)
        elif r_type == "Fanuc":
            return fanuc.FanucRobot(ip)
        elif r_type == "Flexiv":
            return flexiv.FlexivRobot(ip)
        else:
            raise ValueError("未知的机器人类型")

    # ===== 改动10: connect_robots() 改为 connect_robot() =====
    # 原: def connect_robots(self): 连接两个机械臂
    # 现: def connect_robot(self):  只连接一个机械臂
    def connect_robot(self):
        try:
            self.status_label.config(text="正在连接机械臂...")
            self.root.update()

            # 原: s_type = self.sphere_arm_type.get(); s_ip = self.sphere_arm_ip.get().strip()
            # 原: c_type = self.camera_arm_type.get(); c_ip = self.camera_arm_ip.get().strip()
            r_type = self.robot_type.get()
            r_ip = self.robot_ip.get().strip()
            
            # 原: self.sphere_robot = self.instantiate_robot(s_type, s_ip)
            # 原: self.camera_robot = self.instantiate_robot(c_type, c_ip)
            self.robot = self.instantiate_robot(r_type, r_ip)

            messagebox.showinfo("成功", "机械臂连接成功")
            self.check_ready_state()
        except Exception as e:
            logger.error(f"机械臂连接失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"机械臂连接失败: {e}")
            self.status_label.config(text="机械臂连接失败", fg="red")

    def connect_camera(self):
        # 【不改】这个函数完全不变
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

    # ===== 改动11: check_ready_state() 简化检查条件 =====
    # 原: if self.sphere_robot and self.camera_robot and self.camera:
    # 现: if self.robot and self.camera:
    def check_ready_state(self):
        if self.robot and self.camera:  # 只检查一个机械臂
            self.btn_capture.config(state=tk.NORMAL)
            self.status_label.config(text="设备就绪，可以开始采集", fg="black")

    def test_camera_process(self):
        # 【不改】这个函数完全不变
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

    # ===== 改动12: capture_process() 简化采集流程 =====
    # 原: 读取两个机械臂位姿 (self.temp_sphere_pose, self.temp_camera_pose)
    # 现: 只读取一个机械臂位姿 (self.temp_robot_pose)
    def capture_process(self):
        try:
            self.status_label.config(text="正在读取机器人位姿...", fg="black")
            self.root.update()

            # 原: self.temp_sphere_pose = self.sphere_robot.get_cartesian_position()
            # 原: self.temp_camera_pose = self.camera_robot.get_cartesian_position()
            self.temp_robot_pose = self.robot.get_cartesian_position()  # 只读取一个位姿

            self.status_label.config(text="正在采集点云并拟合球心...")
            self.root.update()

            center, radius, pcd = self._trigger_camera_logic()
            if center is None or pcd is None:
                self.status_label.config(text="无法拟合球体或点云数量过少", fg="orange")
                return

            # 原: self.temp_center = center
            self.temp_ball_center = center  # 改名
            self.temp_pcd = pcd
            self._visualize_result(pcd, center)

            # ===== 改动13: 简化确认信息 =====
            # 原: 显示两个机械臂的位姿信息
            # 现: 只显示一个机械臂位姿
            if messagebox.askyesno("确认数据", 
                f"拟合半径: {radius:.4f}\n"
                f"球心坐标: [{center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}]\n"
                f"机器人位姿: [{self.temp_robot_pose[0]:.1f}, {self.temp_robot_pose[1]:.1f}, {self.temp_robot_pose[2]:.1f}]\n\n"
                f"是否保留该组数据?"):
                self.save_current_data()
            else:
                self.status_label.config(text="数据已舍弃", fg="orange")

        except Exception as e:
            logger.error(f"采集失败: {traceback.format_exc()}")
            messagebox.showerror("错误", f"采集流程中断: {e}")
            self.status_label.config(text="采集失败", fg="red")

    def _trigger_camera_logic(self):
        # 【不改】这个函数完全不变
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
        # 【不改】这个函数完全不变
        pcd.paint_uniform_color([0, 0.8, 0])
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=5)
        sphere.translate(center)
        sphere.paint_uniform_color([1, 0, 0])
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)
        o3d.visualization.draw_geometries([pcd, sphere, coord], window_name="请检查拟合效果并关闭窗口", width=800,
                                          height=600)

    # ===== 改动14: save_current_data() 简化保存内容 =====
    # 原: 保存15个数据值 (ID + 6个球臂位姿 + 6个相机臂位姿 + 3个球心)
    # 现: 保存9个数据值  (ID + 6个机器人位姿 + 3个球心)
    def save_current_data(self):
        idx = len(self.df) + 1
        new_row = [
            idx,
            *self.temp_robot_pose,      # 原: *self.temp_sphere_pose, *self.temp_camera_pose
            *self.temp_ball_center       # 原: *self.temp_center
        ]

        self.df.loc[len(self.df)] = new_row
        self.df.to_csv(self.csv_path, index=False)

        ply_name = f"{idx}.ply"
        o3d.io.write_point_cloud(str(Path(self.base_dir) / ply_name), self.temp_pcd, write_ascii=True)

        self.tree.insert("", tk.END, values=new_row)
        self.tree.yview_moveto(1)

        count = len(self.df)
        # ===== 改动15: 目标数量从35改为20 =====
        self.count_label.config(text=f"进度: {count} / 20")  # 原: / 35
        self.status_label.config(text=f"已保存第 {idx} 组数据", fg="green")

        if count >= 20:  # 原: >= 35
            messagebox.showinfo("完成", "已完成所有数据采集！")

    # ===== 改动16: 新增 delete_last_data() 方法 =====
    # 原代码没有这个方法
    def delete_last_data(self):
        """删除最后一组数据"""
        if len(self.df) == 0:
            messagebox.showwarning("警告", "没有数据可删除")
            return
            
        if messagebox.askyesno("确认删除", f"确定要删除第 {len(self.df)} 组数据吗？"):
            # 从DataFrame删除最后一行
            self.df = self.df.iloc[:-1]
            self.df.to_csv(self.csv_path, index=False)
            
            # 从TreeView删除最后一行
            last_item = self.tree.get_children()[-1]
            self.tree.delete(last_item)
            
            # 删除对应的点云文件
            ply_path = Path(self.base_dir) / f"pose_{len(self.df)+1}.ply"
            if ply_path.exists():
                ply_path.unlink()
            
            # 更新进度
            count = len(self.df)
            self.count_label.config(text=f"进度: {count} / 20")
            self.status_label.config(text=f"已删除，剩余 {count} 组数据", fg="orange")

    # ===== 改动17: on_closing() 简化断开连接 =====
    # 原: 断开 camera, camera_robot, sphere_robot 三个设备
    # 现: 断开 camera, robot 两个设备
    def on_closing(self):
        if self.camera is not None:
            try:
                self.camera.close()
                del self.camera
            except Exception as e:
                logger.error(f"释放相机资源失败: {e}")

        # 原: hasattr(self, 'camera_robot') and hasattr(self.camera_robot, 'disconnect')
        # 原: hasattr(self, 'sphere_robot') and hasattr(self.sphere_robot, 'disconnect')
        if hasattr(self, 'robot') and hasattr(self.robot, 'disconnect'):
            try:
                self.robot.disconnect()  # 只断开一个机械臂
            except:
                pass

        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = CalibApp(root)
    root.mainloop()