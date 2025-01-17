# calibrate

https://github.com/oliver-batchelor/multical

固定内参
multical calibrate --image_path ./dataset --cameras cam1 cam2 --calibration ./dataset/calibration.json --fix_intrinsic True

可视化
multical vis --workspace_file ./dataset/calibration.pkl

标定前测试数据集质量
multical boards --boards ./dataset/boards.yaml --detect ./dataset/cam1/camera_02_0001.png
