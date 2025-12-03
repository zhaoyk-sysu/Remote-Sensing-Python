"""==============================================================================
多波段栅格影像分块镶嵌工具
功能说明：
1. 支持批量多波段 TIFF 影像的无缝镶嵌，自动计算输出影像的边界范围和尺寸
2. 提供两种重叠区域处理规则：'last'（后读取影像覆盖先读取影像）、'max'（取重叠区域最大值）
3. 分块处理机制，可高效处理大型影像集，避免内存溢出
4. 支持自定义无效值（NoData），保持输出影像的地理投影和坐标信息
使用说明：
1. 修改下方 input_folder（输入影像文件夹路径）和 output_file（输出镶嵌影像路径）
2. 按需调整参数：
   - no_data_value：输入影像的无效值（默认 0）
   - output_nodata：输出影像的无效值（默认 0）
   - overlap_rule：重叠区域处理规则（'last' 或 'max'，默认 'last'）
   - block_size：分块大小（默认 512，内存不足可减小至 256/128，充足可增大至 1024）
3. 程序会自动读取输入文件夹中所有.tif/.tiff 格式的影像进行镶嵌
依赖环境：
- gdal：栅格数据读写与镶嵌核心（pip install gdal 或通过 conda 安装）
- numpy：数组运算与数据处理（pip install numpy）
- os：文件路径处理（Python 内置库，无需额外安装）
注意事项：
- 输入影像需保持投影、分辨率一致，否则可能导致镶嵌错位
- 输入文件夹中仅放入需镶嵌的影像，避免其他.tif/.tiff 文件干扰
- 输出路径支持相对路径（如 "输出影像/merged.tif"）和绝对路径（如 "D:/output/merged.tif"）
- 若输出目录不存在，需手动创建（如示例中 "输出影像" 文件夹需提前创建）
- 支持影像格式：TIFF、GeoTIFF，输出格式固定为 GeoTIFF（.tif）
=============================================================================="""
import os
import numpy as np
from osgeo import gdal


def print_progress(
    iteration,
    total,
    prefix='',
    suffix='',
    decimals=1,
    length=50,
    fill='█'
):
    """
    显示进度条函数
    参数:
        iteration: 当前迭代次数
        total: 总迭代次数
        prefix: 进度条前缀文本
        suffix: 进度条后缀文本
        decimals: 百分比显示小数位数
        length: 进度条长度（字符数）
        fill: 进度条填充字符
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='\r')
    if iteration == total:
        print()


def mosaic_multiband_rasters(
    input_files,
    output_file,
    no_data_value=0,
    output_nodata=0,
    overlap_rule='last',
    block_size=512
):
    """
    多波段栅格影像分块镶嵌函数
    参数:
        input_files: 输入影像文件路径列表
        output_file: 输出镶嵌影像路径
        no_data_value: 输入影像的无效值（默认 0）
        output_nodata: 输出影像的无效值（默认 0）
        overlap_rule: 重叠区域处理规则（'last' 或 'max'，默认 'last'）
        block_size: 分块大小（像素，默认 512）
    """
    raster_info = []
    min_x = min_y = float('inf')
    max_x = max_y = float('-inf')
    band_count = None

    # 读取所有输入影像的地理信息，计算输出范围
    print("读取影像:", end="")
    for i, file in enumerate(input_files):
        print_progress(i, len(input_files), prefix='', suffix=' 完成 ')
        ds = gdal.Open(file)
        if ds is None:
            continue
        
        gt = ds.GetGeoTransform()
        x_size = ds.RasterXSize
        y_size = ds.RasterYSize
        band_count = ds.RasterCount

        # 计算当前影像的地理边界
        x_min = gt[0]
        y_max = gt[3]
        x_max = x_min + gt[1] * x_size
        y_min = y_max + gt[5] * y_size

        # 存储影像信息
        raster_info.append({
            'ds': ds,
            'gt': gt,
            'x_size': x_size,
            'y_size': y_size,
            'x_min': x_min,
            'x_max': x_max,
            'y_min': y_min,
            'y_max': y_max
        })

        # 更新全局边界范围
        min_x = min(min_x, x_min)
        max_x = max(max_x, x_max)
        min_y = min(min_y, y_min)
        max_y = max(max_y, y_max)
    
    # 完成影像信息读取，更新进度条
    print_progress(len(input_files), len(input_files), prefix='', suffix=' 完成 ')

    # 计算输出影像的分辨率和尺寸
    res_x = raster_info[0]['gt'][1]
    res_y = raster_info[0]['gt'][5]
    out_x_size = int((max_x - min_x) / res_x + 0.5)
    out_y_size = int((max_y - min_y) / (-res_y) + 0.5)

    print(f"输出图像尺寸: {out_x_size} x {out_y_size}, 波段数: {band_count}")
    out_gt = [min_x, res_x, 0, max_y, 0, res_y]

    # 创建输出影像
    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(output_file, out_x_size, out_y_size, band_count, gdal.GDT_Byte)
    out_ds.SetGeoTransform(out_gt)
    out_ds.SetProjection(raster_info[0]['ds'].GetProjection())

    # 设置输出影像的NoData值
    for b in range(1, band_count + 1):
        out_ds.GetRasterBand(b).SetNoDataValue(output_nodata)

    # 计算分块数量
    n_blocks_x = (out_x_size + block_size - 1) // block_size
    n_blocks_y = (out_y_size + block_size - 1) // block_size
    total_blocks = n_blocks_x * n_blocks_y

    print(f"开始分块处理（总块数: {total_blocks}）...")
    processed_blocks = 0

    # 分块处理影像
    for yb in range(n_blocks_y):
        y_off = yb * block_size
        y_size = min(block_size, out_y_size - y_off)

        for xb in range(n_blocks_x):
            x_off = xb * block_size
            x_size = min(block_size, out_x_size - x_off)

            # 初始化当前块数据（填充为输出NoData值）
            block_data = np.full((band_count, y_size, x_size), output_nodata, dtype=np.uint8)

            # 计算当前块的地理边界
            block_x_min = min_x + x_off * res_x
            block_y_max = max_y + y_off * res_y
            block_x_max = min_x + (x_off + x_size) * res_x
            block_y_min = max_y + (y_off + y_size) * res_y

            # 遍历所有输入影像，提取当前块对应的区域
            for info in raster_info:
                # 判断当前影像与当前块是否重叠，无重叠则跳过
                if (info['x_max'] <= block_x_min 
                    or info['x_min'] >= block_x_max 
                    or info['y_min'] >= block_y_max 
                    or info['y_max'] <= block_y_min):
                    continue

                # 计算当前影像在块内的读取偏移量和尺寸
                src_x_off = max(0, int((block_x_min - info['x_min']) / res_x))
                src_y_off = max(0, int((info['y_max'] - block_y_max) / (-res_y)))

                # 计算当前影像数据在块内的目标偏移量
                dst_x = max(0, int((info['x_min'] - block_x_min) / res_x))
                dst_y = max(0, int((block_y_max - info['y_max']) / (-res_y)))

                # 计算实际读取的宽度和高度（避免超出边界）
                read_w = min(info['x_size'] - src_x_off, x_size - dst_x)
                read_h = min(info['y_size'] - src_y_off, y_size - dst_y)
                read_w = min(read_w, block_data.shape[2] - dst_x)
                read_h = min(read_h, block_data.shape[1] - dst_y)

                if read_w <= 0 or read_h <= 0:
                    continue

                # 逐波段读取并处理数据
                for b in range(1, band_count + 1):
                    data = info['ds'].GetRasterBand(b).ReadAsArray(src_x_off, src_y_off, read_w, read_h)
                    if data is None:
                        continue

                    # 生成有效数据掩码（排除输入NoData值）
                    mask = data != no_data_value
                    target = block_data[b - 1, dst_y:dst_y + read_h, dst_x:dst_x + read_w]

                    # 根据重叠规则更新块数据
                    if overlap_rule == 'last':
                        # 后读取影像覆盖先读取影像
                        target[mask] = data[mask]
                    elif overlap_rule == 'max':
                        # 取重叠区域最大值
                        update_mask = mask & (data > target)
                        target[update_mask] = data[update_mask]

            # 写入当前块数据到输出影像
            for b in range(1, band_count + 1):
                out_ds.GetRasterBand(b).WriteArray(block_data[b - 1], x_off, y_off)

            # 更新进度条
            processed_blocks += 1
            print_progress(processed_blocks, total_blocks, prefix=' 进度:', suffix=' 完成 ')

    # 刷新缓存，释放资源
    out_ds.FlushCache()
    for info in raster_info:
        info['ds'] = None
    
    print(f"✅ 镶嵌完成: {output_file}")


if __name__ == "__main__":
    # 配置参数
    input_folder = r"路径"
    output_file = r"路径"

    # 获取输入文件夹中所有TIFF格式影像
    input_files = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if f.endswith(".tif") or f.endswith(".tiff")
    ]

    # 执行镶嵌
    mosaic_multiband_rasters(
        input_files=input_files,
        output_file=output_file,
        no_data_value=0,
        output_nodata=0,
        overlap_rule='last',  # 重叠规则：'last'（覆盖）或 'max'（取最大值）
        block_size=512        # 分块大小，可根据内存调整
    )