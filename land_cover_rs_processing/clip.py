# ==============================================================================
# 栅格矢量精确裁剪工具（GPU加速版）
# 功能说明：
#   1. 基于矢量边界对栅格数据进行精确裁剪，边界外数据置0
#   2. 采用分块处理机制，避免超大栅格导致的显存溢出问题
#   3. GPU加速计算，大幅提升裁剪效率，保持原始栅格地理信息和数据类型
# 使用说明：
#   1. 直接修改下方示例调用中的 input_raster、input_shp、output_raster 路径
#   2. 可根据显存情况调整 block_size（默认256，显存充足可增大，不足则减小）
#   3. 确保矢量文件与栅格文件投影一致，否则可能导致裁剪异常
# 依赖环境：
#   - rasterio: 栅格数据读写（pip install rasterio）
#   - geopandas: 矢量数据处理（pip install geopandas）
#   - torch: GPU加速计算（pip install torch）
#   - numpy: 数组运算（pip install numpy）
#   - tqdm: 进度条显示（pip install tqdm）
# 注意事项：
#   - 支持栅格格式：TIFF、GeoTIFF等rasterio兼容格式
#   - 支持矢量格式：SHP、GeoJSON等geopandas兼容格式
#   - 需确保GPU环境可用（CUDA已配置），无GPU时会自动报错
# ==============================================================================

import rasterio
from rasterio.windows import Window
from rasterio.mask import geometry_mask
import geopandas as gpd
import numpy as np
import torch
from tqdm import tqdm

def clip_raster_with_shp_cuda_exact(input_raster, input_shp, output_raster, block_size=256):
    """
    精确按照矢量边界裁剪栅格，GPU分块处理（核心函数）
    
    参数：
        input_raster (str): 输入栅格文件路径
        input_shp (str): 输入矢量文件路径
        output_raster (str): 输出裁剪后栅格文件路径
        block_size (int): 分块大小（像素×像素），默认256
    """
    # 读取矢量边界，提取有效几何对象
    shp = gpd.read_file(input_shp)
    geometries = [geom for geom in shp.geometry if geom is not None and not geom.is_empty]

    with rasterio.open(input_raster) as src:
        meta = src.meta.copy()
        bands, height, width = src.count, src.height, src.width
        dtype = src.meta['dtype']
        transform = src.transform

        print(f"原栅格尺寸: {width} × {height}, 波段数: {bands}")

        # 生成边界掩码（True=边界内，False=边界外）
        mask_full = geometry_mask(
            geometries,
            invert=True,           # 反转掩码，使几何内部为True
            transform=transform,
            out_shape=(height, width)
        ).astype(np.uint8)

        # 掩码转移至GPU
        mask_gpu = torch.from_numpy(mask_full).to('cuda')

        # 分块读取-处理-写入
        with rasterio.open(output_raster, "w", **meta) as dst:
            for i in tqdm(range(0, height, block_size), desc="Processing rows"):
                row_end = min(i + block_size, height)
                for j in range(0, width, block_size):
                    col_end = min(j + block_size, width)

                    # 读取当前栅格块
                    data_block = src.read(
                        window=Window(j, i, col_end-j, row_end-i)
                    ).astype(np.float32)

                    # 数据转移至GPU并应用掩码
                    data_block_gpu = torch.from_numpy(data_block).to('cuda')
                    mask_block_gpu = mask_gpu[i:row_end, j:col_end].unsqueeze(0)
                    processed_block = data_block_gpu * mask_block_gpu

                    # 写回输出栅格
                    dst.write(processed_block.cpu().numpy().astype(dtype),
                              window=Window(j, i, col_end-j, row_end-i))

                    # 释放GPU显存
                    del data_block_gpu, mask_block_gpu, processed_block
                    torch.cuda.empty_cache()

    print(f"✅ 已保存裁剪结果到: {output_raster}")


# =========================
# 示例调用（修改以下路径即可使用）
# =========================
if __name__ == "__main__":
    input_raster = r"路径"
    input_shp = r"路径"
    output_raster = r"路径"

    clip_raster_with_shp_cuda_exact(input_raster, input_shp, output_raster, block_size=256)