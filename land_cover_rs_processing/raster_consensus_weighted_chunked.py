'''==============================================================================
栅格加权一致性融合工具（分块处理版）
功能说明：
1. 对多个同源土地覆盖栅格进行加权一致性分析，生成融合结果栅格
2. 支持自定义每个输入栅格的权重、一致性判定阈值，灵活适配不同场景
3. 分块处理机制，可高效处理大型栅格文件，避免内存溢出
4. 自动验证输入栅格空间一致性（尺寸、投影、地理变换），保证融合准确性
使用说明：
1. 修改下方 config 字典中的 input_files（输入栅格路径列表）和 output_path（输出路径）
2. 按需调整 weights（各栅格权重）、threshold（加权一致性阈值）、target_value（目标输出值）等参数
3. 若内存不足，可减小 block_size（默认 256，建议最小值 64）；内存充足可增大以提升效率
依赖环境：
- rasterio: 栅格数据读写（pip install rasterio）
- numpy: 数组运算与数值计算（pip install numpy）
- tqdm: 处理进度可视化（pip install tqdm）
注意事项：
- 输入栅格需保持空间参数一致（相同尺寸、投影和地理变换），否则会报错
- 权重需为正数，数量需与输入栅格文件数量完全匹配
- threshold 为加权和阈值（浮点数），需根据权重总和合理设置（例：6 个栅格权重和为 5.4 时，阈值可设 3.0）
- 支持栅格格式：TIFF、GeoTIFF 等 rasterio 兼容格式，输出格式与输入保持一致
=============================================================================='''
import os
import rasterio
import numpy as np
from tqdm import tqdm  # 用于进度显示


def create_consensus_raster_chunked(
    input_files,
    output_path,
    weights=None,  # 每个输入栅格的权重
    threshold=4,
    target_value=6,
    detect_value=6,
    block_size=256  # 分块大小（像素），可根据内存调整
):
    """
    分块处理大型栅格，基于多个栅格的加权一致性创建新栅格

    参数:
        input_files: 输入栅格文件路径列表
        output_path: 输出栅格文件路径
        weights: 每个输入栅格的权重列表，若为 None 则默认权重均为 1
        threshold: 判定为目标值所需的最小加权和
        target_value: 满足条件时设置的值
        detect_value: 需要检测的值
        block_size: 分块处理的大小（像素）
    """
    # 检查输入文件数量
    if len(input_files) < 2:
        raise ValueError("至少需要提供两个输入栅格文件")

    # 处理权重参数
    if weights is None:
        # 若未提供权重，默认所有栅格权重为 1
        weights = [1] * len(input_files)
    else:
        # 验证权重数量与输入文件数量一致
        if len(weights) != len(input_files):
            raise ValueError(
                f"权重数量 ({len(weights)}) 与输入文件数量 ({len(input_files)}) 不匹配"
            )
        # 验证权重为正数
        if not all(w > 0 for w in weights):
            raise ValueError("所有权重必须为正数")

    # 检查所有输入文件是否存在
    for file_path in input_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"输入文件不存在: {file_path}")

    # 读取第一个栅格获取元数据
    with rasterio.open(input_files[0]) as src0:
        profile = src0.profile
        width = src0.width
        height = src0.height

    # 验证所有栅格空间参数一致性
    for file_path in input_files[1:]:
        with rasterio.open(file_path) as src:
            if (src.width != width 
                or src.height != height 
                or src.transform != src0.transform 
                or src.crs != src0.crs):
                raise ValueError(f"栅格 {file_path} 空间参数不一致")

    # 检查目标值是否超出输出数据类型范围
    if target_value > 255 and profile['dtype'] == 'uint8':
        profile['dtype'] = 'uint16'

    # 创建输出文件
    with rasterio.open(output_path, 'w', **profile) as dst:
        # 计算总块数用于进度显示
        total_chunks = (height // block_size + 1) * (width // block_size + 1)
        
        # 使用 tqdm 显示进度
        with tqdm(total=total_chunks, desc="Processing") as pbar:
            # 双重循环分块处理（垂直和水平方向）
            for y in range(0, height, block_size):
                y_end = min(y + block_size, height)
                for x in range(0, width, block_size):
                    x_end = min(x + block_size, width)

                    # 初始化当前块的加权和数组，使用 float 类型以避免整数溢出
                    weighted_sum = np.zeros((y_end - y, x_end - x), dtype=np.float32)

                    # 遍历每个输入栅格及其对应的权重
                    for file_path, weight in zip(input_files, weights):
                        with rasterio.open(file_path) as src:
                            # 读取对应块的数据
                            data_chunk = src.read(1, window=((y, y_end), (x, x_end)))
                            # 累加加权值（符合条件的像素乘以权重）
                            weighted_sum += (data_chunk == detect_value).astype(np.float32) * weight

                    # 根据加权和与阈值的比较设置结果
                    chunk_result = np.where(
                        weighted_sum >= threshold,
                        target_value,
                        0
                    ).astype(profile['dtype'])

                    # 写入输出栅格
                    dst.write(chunk_result, 1, window=((y, y_end), (x, x_end)))

                    # 释放内存
                    del weighted_sum, chunk_result

                    # 更新进度条
                    pbar.update(1)

    print(f"输出栅格已保存至: {output_path}")


if __name__ == "__main__":
    config = {
        "input_files": [
            r"路径",
            r"路径",
            r"路径",
            r"路径",
            r"路径",
            r"路径",
        ],
        "weights": [0.6, 0.6, 0.6, 0.6, 1.5, 1.5],  # 为每个输入文件分配的权重
        "output_path": r"路径",
        "threshold": 3.0,  # 权重总和的阈值，注意现在是浮点数
        "target_value": 5,
        "detect_value": 5,
        "block_size": 256  # 若内存不足，可减小至 128 或 64
    }

    create_consensus_raster_chunked(**config)
    print("分块处理完成！")