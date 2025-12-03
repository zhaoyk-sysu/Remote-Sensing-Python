"""==============================================================================
高分栅格约束中分栅格处理工具（GPU 加速版）
功能说明：
1. 基于高分辨率栅格对中分辨率栅格进行约束筛选，保留符合条件的中分辨率像素
2. 支持自定义值映射关系（中分辨率像素值对应需匹配的高分辨率像素值列表）
3. 按阈值筛选：仅保留高分辨率对应区域中目标值占比≥阈值的中分辨率像素
4. GPU 加速计算，分块处理机制，平衡处理效率与内存 / 显存占用
5. 保持中分辨率栅格的地理投影、坐标变换和 uint8 数据类型
使用说明：
1. 修改下方示例中的 medium_path（中分辨率栅格路径）、high_path（高分辨率栅格路径）、output_path（输出路径）
2. 按需配置核心参数：
   - threshold：保留阈值（0-1，默认 0.0001，值越大筛选越严格）
   - value_mapping：值映射字典 {中分辨率像素值: [对应匹配的高分辨率像素值列表]}（避免重复 key）
   - block_size：分块大小（默认 256，显存不足可减小至 128，充足可增大至 512）
   - gpu_id：GPU 设备 ID（默认 0，多 GPU 时可指定其他 ID 如 1）
3. 若无需值映射，可将 value_mapping 设为 None（此时默认匹配高分辨率非 NoData 值）
依赖环境：
- gdal：栅格数据读写与地理信息处理（pip install gdal 或 conda install gdal）
- torch：GPU 加速计算（需安装带 CUDA 的 PyTorch，命令：pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118）
- numpy：数组运算与数据处理（pip install numpy）
- tqdm：处理进度可视化（pip install tqdm）
- warnings：警告过滤（Python 内置库，无需额外安装）
- os：文件路径处理（Python 内置库，无需额外安装）
注意事项：
- 输入栅格推荐为 uint8（无符号 8 位）数据类型，程序会自动校验并给出非该类型警告
- 需确保中高分辨率栅格投影一致，否则会提示投影不一致警告，可能导致空间匹配错位
- value_mapping 中不可有重复 key（如示例中重复的 4，需手动修正），否则后定义的映射会覆盖前序
- 高分辨率栅格需完全覆盖中分辨率栅格研究区域，否则边缘像素可能因无对应高分数据被过滤
- NoData 值固定为 0，即中分辨率栅格值为 0 的像素会被忽略，高分辨率值为 0 的像素不计入有效匹配
- 需提前确认 GPU 可用且 CUDA 配置正确，否则程序无法正常运行
=============================================================================="""
import os
import numpy as np
from osgeo import gdal
from tqdm import tqdm
import torch
import warnings

# 忽略 GDAL 的 FutureWarning 警告
warnings.filterwarnings("ignore", category=FutureWarning)
gdal.UseExceptions()


def process_raster_with_constraint_gpu(
    medium_res_path,
    high_res_path,
    output_path,
    threshold=0.5,
    value_mapping=None,
    block_size=256,
    gpu_id=0
):
    """
    基于高分辨率栅格约束处理中分辨率栅格（GPU 加速+分块处理）
    核心逻辑：筛选中分辨率非 NoData 像素，仅保留其对应高分辨率区域中目标值占比≥阈值的像素

    参数:
        medium_res_path: 中分辨率栅格文件路径（.tif 格式）
        high_res_path: 高分辨率栅格文件路径（.tif 格式）
        output_path: 输出约束后栅格路径（.tif 格式）
        threshold: 保留阈值（0-1 之间的浮点数，默认 0.5）
        value_mapping: 值映射字典 {中分辨率像素值: [匹配的高分辨率像素值列表]}，默认 None
        block_size: 分块大小（像素，默认 256）
        gpu_id: 启用的 GPU 设备 ID（默认 0，多 GPU 环境可指定其他 ID）
    """
    # 初始化 GPU 设备
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请确认 GPU 支持 CUDA 且 PyTorch 配置正确")
    device = torch.device(f"cuda:{gpu_id}")
    print(f"🔧 启用 GPU 设备: {torch.cuda.get_device_name(device)}")

    # 打开中/高分辨率栅格数据集
    medium_ds = gdal.Open(medium_res_path)
    high_ds = gdal.Open(high_res_path)
    if medium_ds is None:
        raise FileNotFoundError(f"无法打开中分辨率栅格文件: {medium_res_path}")
    if high_ds is None:
        raise FileNotFoundError(f"无法打开高分辨率栅格文件: {high_res_path}")

    # 读取中/高分辨率栅格的第一个波段
    medium_band = medium_ds.GetRasterBand(1)
    high_band = high_ds.GetRasterBand(1)

    # 校验数据类型（推荐 uint8）
    if medium_band.DataType != gdal.GDT_Byte:
        warnings.warn(f"⚠️  中分辨率栅格数据类型非 uint8（当前：{gdal.GetDataTypeName(medium_band.DataType)}）")
    if high_band.DataType != gdal.GDT_Byte:
        warnings.warn(f"⚠️  高分辨率栅格数据类型非 uint8（当前：{gdal.GetDataTypeName(high_band.DataType)}）")

    # 获取栅格地理信息（投影、地理变换）
    medium_geotrans = medium_ds.GetGeoTransform()
    high_geotrans = high_ds.GetGeoTransform()
    medium_proj = medium_ds.GetProjection()
    high_proj = high_ds.GetProjection()

    # 检查投影一致性
    if medium_proj != high_proj:
        warnings.warn("⚠️  中/高分辨率栅格投影不一致，可能导致空间匹配错位！")

    # 获取栅格尺寸（行、列）
    medium_rows, medium_cols = medium_ds.RasterYSize, medium_ds.RasterXSize
    high_rows, high_cols = high_ds.RasterYSize, high_ds.RasterXSize
    print(f"📊 中分辨率栅格尺寸: {medium_cols} × {medium_rows}")
    print(f"📊 高分辨率栅格尺寸: {high_cols} × {high_rows}")

    # 创建输出栅格（继承中分辨率栅格的地理信息和 uint8 类型）
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(
        output_path,
        xsize=medium_cols,
        ysize=medium_rows,
        bands=1,
        eType=gdal.GDT_Byte
    )
    out_ds.SetGeoTransform(medium_geotrans)
    out_ds.SetProjection(medium_proj)
    out_band = out_ds.GetRasterBand(1)
    no_data_value = 0  # 固定 NoData 值为 0
    out_band.SetNoDataValue(no_data_value)

    # 计算分块数量（用于进度条）
    num_row_blocks = (medium_rows + block_size - 1) // block_size
    num_col_blocks = (medium_cols + block_size - 1) // block_size
    total_blocks = num_row_blocks * num_col_blocks
    print(f"🚀 分块配置：{num_row_blocks} 行 × {num_col_blocks} 列，总块数：{total_blocks}")

    # 分块处理栅格
    with tqdm(total=total_blocks, desc="GPU 约束处理进度", unit="block") as pbar:
        for row_block in range(num_row_blocks):
            # 计算当前块的行范围
            row_start = row_block * block_size
            row_end = min(row_start + block_size, medium_rows)
            current_row_size = row_end - row_start

            for col_block in range(num_col_blocks):
                # 计算当前块的列范围
                col_start = col_block * block_size
                col_end = min(col_start + block_size, medium_cols)
                current_col_size = col_end - col_start

                # 读取中分辨率当前块数据
                medium_block = medium_band.ReadAsArray(
                    xoff=col_start,
                    yoff=row_start,
                    xsize=current_col_size,
                    ysize=current_row_size
                )
                if medium_block is None:
                    medium_block = np.full(
                        (current_row_size, current_col_size),
                        no_data_value,
                        dtype=np.uint8
                    )

                # 初始化输出块（默认填充 NoData 值）
                output_block = np.full_like(medium_block, no_data_value, dtype=np.uint8)

                # 筛选中分辨率块中非 NoData 的像素索引
                valid_mask = medium_block != no_data_value
                valid_rows, valid_cols = np.where(valid_mask)
                if len(valid_rows) == 0:
                    # 无有效像素，直接写入空块
                    out_band.WriteArray(output_block, col_start, row_start)
                    pbar.update(1)
                    continue

                # 遍历每个有效像素，匹配高分辨率对应区域
                for idx in range(len(valid_rows)):
                    # 当前有效像素在块内的坐标
                    block_i, block_j = valid_rows[idx], valid_cols[idx]
                    # 当前有效像素在原始栅格的坐标
                    orig_i = row_start + block_i
                    orig_j = col_start + block_j
                    # 当前中分辨率像素值
                    medium_val = medium_block[block_i, block_j]

                    # 计算当前中分辨率像素的地理边界（左上角、右下角）
                    ulx = medium_geotrans[0] + orig_j * medium_geotrans[1] + orig_i * medium_geotrans[2]
                    uly = medium_geotrans[3] + orig_j * medium_geotrans[4] + orig_i * medium_geotrans[5]
                    lrx = ulx + medium_geotrans[1]  # 中分辨率像素宽度
                    lry = uly + medium_geotrans[5]  # 中分辨率像素高度（通常为负值）

                    # 转换地理边界为高分辨率栅格的像素坐标
                    high_start_x = int((ulx - high_geotrans[0]) / high_geotrans[1])
                    high_start_y = int((uly - high_geotrans[3]) / high_geotrans[5])
                    high_end_x = int((lrx - high_geotrans[0]) / high_geotrans[1])
                    high_end_y = int((lry - high_geotrans[3]) / high_geotrans[5])

                    # 高分辨率像素坐标边界校验（避免越界）
                    high_start_x = max(0, high_start_x)
                    high_start_y = max(0, high_start_y)
                    high_end_x = min(high_cols - 1, high_end_x)
                    high_end_y = min(high_rows - 1, high_end_y)

                    # 若高分辨率对应区域无效，跳过该像素
                    if high_start_x > high_end_x or high_start_y > high_end_y:
                        continue

                    # 读取高分辨率对应区域数据
                    high_subset = high_band.ReadAsArray(
                        xoff=high_start_x,
                        yoff=high_start_y,
                        xsize=high_end_x - high_start_x + 1,
                        ysize=high_end_y - high_start_y + 1
                    )
                    if high_subset is None:
                        high_subset = np.full(
                            (high_end_y - high_start_y + 1, high_end_x - high_start_x + 1),
                            no_data_value,
                            dtype=np.uint8
                        )

                    # 转换为 GPU 张量，加速计算
                    high_subset_gpu = torch.from_numpy(high_subset).to(device)

                    # 计算高分辨率区域中目标值的占比
                    if value_mapping and medium_val in value_mapping:
                        # 按自定义值映射匹配目标值
                        target_high_vals = value_mapping[medium_val]
                        if not isinstance(target_high_vals, list):
                            target_high_vals = [target_high_vals]
                        # 统计目标值总数量
                        valid_count = 0
                        for val in target_high_vals:
                            valid_count += torch.sum(high_subset_gpu == val).item()
                    else:
                        # 无映射时，匹配非 NoData 值
                        valid_count = torch.sum(high_subset_gpu != no_data_value).item()

                    # 计算有效占比（避免除数为 0）
                    total_pixels = high_subset_gpu.numel()  # 高分辨率区域总像素数
                    valid_ratio = valid_count / total_pixels if total_pixels > 0 else 0.0

                    # 满足阈值条件则保留该中分辨率像素
                    if valid_ratio >= threshold:
                        output_block[block_i, block_j] = medium_val

                # 写入当前块到输出栅格
                out_band.WriteArray(output_block, col_start, row_start)
                out_band.FlushCache()  # 刷新缓存，确保数据写入
                pbar.update(1)

    # 释放资源
    medium_ds = None
    high_ds = None
    out_ds = None
    torch.cuda.empty_cache()  # 清理 GPU 显存
    print(f"\n✅ 处理完成！约束后栅格保存至：{output_path}")


# 示例运行（主函数入口）
if __name__ == "__main__":
    # 配置参数（根据实际需求修改）
    medium_path = r"路径"  # 中分辨率栅格路径
    high_path = r"路径"     # 高分辨率栅格路径
    output_path = r"路径"     # 输出栅格路径

    # 自定义值映射关系（key：中分辨率像素值，value：匹配的高分辨率像素值列表）
    # 注意：避免重复 key，所有相同中分值的映射需合并为一个列表
    value_mapping = {
        4: [3, 4],  # 中分值 4 匹配高分值 3、4
        # 可根据需求添加更多映射，示例：
        # 5: [5, 6],
        # 6: [7]
    }

    # 执行 GPU 约束处理
    process_raster_with_constraint_gpu(
        medium_res_path=medium_path,
        high_res_path=high_path,
        output_path=output_path,
        threshold=0.0001,  # 筛选阈值（值越小，保留像素越多）
        value_mapping=value_mapping,
        block_size=256,    # 分块大小（根据 GPU 显存调整）
        gpu_id=0           # GPU 设备 ID（多 GPU 可改为 1、2 等）
    )