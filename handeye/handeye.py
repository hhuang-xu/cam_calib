import numpy as np
import cv2
import os
from scipy.spatial.transform import Rotation

class HandEye:
    def __init__(self):
        
        self.pattern_size: tuple = (6, 9)                   # 棋盘格的尺寸（格子数）
        self.cell_length: float = 0.02                      # 棋盘格格子的尺寸（单位：米）
        self.intrinsic_matrix: np.ndarray = np.array([      
            [609.761169, 0.0, 646.058777],
            [0.0, 609.81366, 351.486389],
            [0.0, 0.0, 1.0]
        ])                                                # 相机内参矩阵        
        self.dist_coeffs: np.ndarray = np.array([-0.033117, 0.037191, -0.012926, 0.000642, -0.000062])        # 相机畸变系数
        self.img_folder: str = os.path.join(os.path.dirname(__file__), "handeye_data/images")
        self.arm_pose_path: str = os.path.join(os.path.dirname(__file__), "handeye_data/output.txt")
        self.mode:str = "eye_to_hand"       # eye_to_hand or hand_to_eye

        ###############################
        # NOTE: 
        # 1. 图片文件夹中的图片名称需与arm_pose_path中的顺序一一对应， 建议使用 000001.jpg, 000002.jpg, ...
        # 2. arm_pose_path中的姿态为机械臂末端相对于机械臂底座的姿态，格式为 `x, y, z, roll, pitch, yaw`，单位为米, 逗号分隔
        # 3. 可以尝试多个 opencv 中的 calibrateHandEye 方法，可能有些方法不太行
        #    cv2.CALIB_HAND_EYE_TSAI 
        #    cv2.CALIB_HAND_EYE_PARK
        #    cv2.CALIB_HAND_EYE_DANIILIDIS
        #    cv2.CALIB_HAND_EYE_ANDREFF
        #    cv2.CALIB_HAND_EYE_HORAUD
        # 4. 一
        ###############################

    def parse_chessboard(self):
        """
        Parse checkerboard corners to 3D points.
        """
        # 根据棋盘格模板尺寸生成对应点的三维坐标
        corner_size = (self.pattern_size[0]-1, self.pattern_size[1]-1)
        pattern_points = np.zeros((np.prod(corner_size), 3), np.float32)
        pattern_points[:, :2] = np.indices(corner_size).T.reshape(-1, 2)
        pattern_points *= self.cell_length
        return pattern_points

    def parse_single_image(self, image_path: str):
        """
        Parse corner points from a single image. 
        Args:
            image_path (str): Path to the image file.
        Returns:
            np.ndarray: Corner points.
        """
        corner_size = (self.pattern_size[0]-1, self.pattern_size[1]-1)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file {image_path} not found.")

        image = cv2.imread(image_path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        ret, corners = cv2.findChessboardCorners(gray, corner_size, None)

        ture_corners = corners
        if ret: 
            corners_sub = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            if corners_sub is not None:
                ture_corners = corners_sub
            else:
                print("Warning: Sub-pixel corner refinement failed.")
        else:
            print("Chessboard corners not found.")
        return ture_corners
    
    def calculate_reprojection_error(self, obj_points, corner_points, rvec, tvec, intrinsic_matrix, dist_coeffs):
        """
        计算重投影误差
        """
        # 使用cv2.projectPoints将3D点投影到图像平面
        projected_points, _ = cv2.projectPoints(obj_points, rvec, tvec, intrinsic_matrix, dist_coeffs)
        error = np.linalg.norm(projected_points - corner_points, axis=1)  # 计算每个点的误差
        mean_error = np.mean(error)  # 平均重投影误差
        return mean_error, projected_points
    
    def solve_T_board2cam(self, corner_points: np.array):
        """
        Solve the transformation matrix from the board to the camera.
        Args:
            corner_points (np.array): Corner points.
        Returns:
            np.ndarray: Transformation matrix.
        """
        # 生成棋盘格的三维坐标
        obj_points = self.parse_chessboard()
        # 使用cv2.solvePnP来计算图像坐标与世界坐标之间的变换（物理相机坐标系与棋盘格坐标系之间）
        success, rvec, tvec = cv2.solvePnP(obj_points, corner_points, self.intrinsic_matrix, self.dist_coeffs)
        if not success:
            raise ValueError("Failed to solve PnP.")
        mean_error, projected_points = self.calculate_reprojection_error(obj_points, corner_points, rvec, tvec, self.intrinsic_matrix, self.dist_coeffs)
        print("reprojection error per image: ", mean_error, "pixels")
        return rvec, tvec, projected_points

    def parse_arm_pose(self):
        if not os.path.exists(self.arm_pose_path):
            raise FileNotFoundError(f"Pose file {self.arm_pose_path} not found.")
        with open(self.arm_pose_path, 'r') as file:
            lines = file.readlines()
        # 每一行存储机械臂末端姿态，格式为：x y z roll pitch yaw
        poses = []
        for line in lines:
            # 1.849,1.25,0.45,-0.646,0.064,0.357
            values = line.strip().replace(',', ' ').split()
            if len(values) == 6:
                x, y, z, roll, pitch, yaw = map(float, values)
                pose = [x, y, z, roll, pitch, yaw]
                poses.append(pose)
        
        # 将机械臂末端姿态转换为旋转矩阵和平移向量
        R_gripper2bases = []
        t_gripper2bases = []
        for pose in poses:
            x, y, z, roll, pitch, yaw = pose
            R = Rotation.from_euler('xyz', [roll, pitch, yaw], degrees=False).as_matrix()
            t = np.array([x, y, z])

            if self.mode not in ["eye_to_hand", "eye_in_hand"]:
                raise ValueError("Invalid mode value. Mode should be either 'eye_to_hand' or 'eye_in_hand'.")
            if self.mode == "eye_to_hand":
                # base2gripper, 求逆
                R = R.T
                t = -np.dot(R, t)
            R_gripper2bases.append(R)
            t_gripper2bases.append(t)
        return R_gripper2bases, t_gripper2bases

    def parse_corner_pose(self):
        if not os.path.exists(self.img_folder):
            raise FileNotFoundError(f"Image folder {self.img_folder} not found.")
        possible_img_format = (".png", ".jpg", ".jpeg")
        image_paths = sorted([os.path.join(self.img_folder, filename) for filename in os.listdir(self.img_folder) if filename.lower().endswith(possible_img_format)])
        if image_paths is None:
            raise FileNotFoundError(f"Image folder {self.img_folder} not found. Or, image format is not supported. Only {possible_img_format} is supported.")

        R_board2cams = []
        t_board2cams = []
        for image_path in image_paths:
            corner_points = self.parse_single_image(image_path)
            rvec, tvec, projected_points = self.solve_T_board2cam(corner_points)
            self.draw_corners(cv2.imread(image_path), corner_points, projected_points)
            R_board2cams.append(rvec)
            t_board2cams.append(tvec)
        return R_board2cams, t_board2cams
        

    def solve_handeye(self):
        R_gripper2bases, t_gripper2bases = self.parse_arm_pose()
        R_board2cams, t_board2cams = self.parse_corner_pose()
        R, t = cv2.calibrateHandEye(R_gripper2base=R_gripper2bases,
                            t_gripper2base=t_gripper2bases,
                            R_target2cam=R_board2cams,
                            t_target2cam=t_board2cams,
                            method=cv2.CALIB_HAND_EYE_TSAI)
        print(R, t)
        handeye_matrix = np.eye(4)
        handeye_matrix[:3, :3] = R  
        handeye_matrix[:3, 3] = t.flatten()
        print("*"*40)
        print(f"{self.mode} matrix:\n" + str(handeye_matrix))
        print("*"*40)
    
    def draw_corners(self, image: str, corners: np.ndarray, projected_corners: np.ndarray):
        image_with_corners = cv2.drawChessboardCorners(image, (corners.shape[1], corners.shape[0]), corners, True)
        if projected_corners is not None:
            # image_with_corners = cv2.drawChessboardCorners(image_with_corners, (projected_corners.shape[1], projected_corners.shape[0]), projected_corners, True)
            for corner in projected_corners:
                # 不用circle ， 用 x 代替
                cv2.circle(image_with_corners, (int(corner[0][0]), int(corner[0][1])), 3, (0, 255, 0), -1)
        cv2.imshow('Chessboard Corners', image_with_corners)
        cv2.waitKey(100)
        cv2.destroyAllWindows()
    
def test():
    handeye = HandEye()
    handeye.solve_handeye()

if __name__ == "__main__":
    test()