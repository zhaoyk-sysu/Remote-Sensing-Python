"""==============================================================================
栅格转矢量点工具（保留类别属性）
功能说明：
1. 提取栅格影像中所有非忽略值（skip_value）的像素，将其中心坐标转换为矢量点（Point）
2. 自动保留每个像素的原始类别值（class 属性），保持输入栅格的地理坐标系（CRS）
3. 支持批量处理，进度条实时显示转换进度，输出标准 ESRI Shapefile 格式
使用说明：
1. 修改下方示例运行中的 input_path（输入栅格路径）和 output_path（输出矢量路径）
2. 按需调整 skip_value 参数：需忽略的像素值（默认 0，即不转换值为 0 的像素）
3. 输出矢量文件自动包含 'class' 字段，存储对应像素的原始类别值
依赖环境：
- rasterio：栅格数据读写与坐标转换（pip install rasterio）
- geopandas：矢量数据创建与写入（pip install geopandas）
- shapely：几何对象（Point）构建（pip install shapely）
- numpy：数组运算与像素位置筛选（pip install numpy）
- tqdm：转换进度可视化（pip install tqdm）
- os：文件路径处理（Python 内置库，无需额外安装）
注意事项：
- 输入栅格格式：支持 TIFF、GeoTIFF 等 rasterio 兼容格式，数据类型不限（自动读取像素值）
- 输出矢量格式：固定为 ESRI Shapefile（.shp），包含.shp/.shx/.dbf/.prj 等完整附属文件
- 坐标偏移：默认以像素中心点作为矢量点坐标（offset='center'），符合地理数据规范
- 大数据量提示：若栅格尺寸较大（如 10000×10000 以上），转换后点数较多，建议预留足够存储空间
- CRS 一致性：输出矢量自动继承输入栅格的坐标系（CRS），无需额外配置投影信息
=============================================================================="""
import os
import rasterio
from shapely.geometry import Point
import geopandas as gpd
import numpy as np
from tqdm import tqdm


def raster_to_points(
    input_tif,
    output_vector,
    skip_value=0
):
    """
    将栅格文件中非 skip_value 的像素转换为矢量点（Shapefile），每个点含 class 属性

    参数:
        input_tif: 输入栅格文件路径（.tif/.geotif 等 rasterio 兼容格式）
        output_vector: 输出 Shapefile 路径（.shp）
        skip_value: 忽略的像素值（默认 0，即不转换该值对应的像素）
    """
    # 读取栅格数据
    with rasterio.open(input_tif) as src:
        band_data = src.read(1)  # 读取第一个波段
        transform = src.transform  # 地理变换信息（用于像素坐标转地理坐标）
        crs = src.crs  # 坐标系信息（将继承到输出矢量）

    # 筛选非忽略值的像素坐标（行、列）
    rows, cols = np.where(band_data != skip_value)
    if len(rows) == 0:
        print(f"⚠️  未找到非 {skip_value} 的像素，无需转换")
        return

    # 构建矢量点几何对象和类别属性列表
    geometries = []
    class_values = []

    # 遍历筛选后的像素，转换为地理坐标点并记录类别
    for row, col in tqdm(
        zip(rows, cols),
        total=len(rows),
        desc="栅格转矢量点进度"
    ):
        # 像素中心点转地理坐标（offset='center' 确保取像素中心）
        x, y = rasterio.transform.xy(transform, row, col, offset='center')
        geometries.append(Point(x, y))  # 添加点几何对象
        class_values.append(int(band_data[row, col]))  # 记录对应像素的类别值

    # 创建 GeoDataFrame 并写入 Shapefile
    gdf = gpd.GeoDataFrame(
        data={'class': class_values},
        geometry=geometries,
        crs=crs
    )
    gdf.to_file(output_vector, driver='ESRI Shapefile')

    print(f"\n✅ 转换完成！")
    print(f"📁 输出路径: {output_vector}")
    print(f"📊 共生成矢量点数量: {len(gdf)}")


# 示例运行（主函数入口）
if __name__ == "__main__":
    # 配置参数（根据实际需求修改）
    input_path = r"路径" # 输入栅格路径
    output_path = r"路径"       # 输出矢量路径
    skip_value = 0  # 需忽略的像素值（默认忽略 0 值像素）

    # 执行栅格转矢量点
    raster_to_points(
        input_tif=input_path,
        output_vector=output_path,
        skip_value=skip_value
    )