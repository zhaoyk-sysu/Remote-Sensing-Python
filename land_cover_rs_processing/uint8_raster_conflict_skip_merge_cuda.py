"""==============================================================================
uint8 栅格冲突规避合并工具（CUDA 加速版）
功能说明：
1. 批量合并多个 uint8 格式栅格影像，核心特点是 "冲突规避"—— 仅保留同位置唯一非 0 值像素
2. 自动检测冲突像素（多图层同位置均为非 0 值），冲突位置直接置 0 跳过，避免数据叠加错误
3. GPU 加速计算（基于 PyTorch+CUDA），分块处理机制，兼顾处理效率与显存占用
4. 严格保持输入栅格的地理投影、坐标信息和 uint8 数据类型
使用说明：
1. 修改下方示例运行中的 input_folder（输入栅格文件夹路径）和 output_path（输出合并影像路径）
2. 按需调整 block_size 参数：
   - GPU 显存充足（≥4GB）：可增大至 512 提升效率
   - GPU 显存不足（<2GB）：可减小至 128 避免溢出
3. 程序会自动读取输入文件夹中所有.tif 格式的栅格文件进行合并
依赖环境：
- rasterio：栅格数据读写（pip install rasterio）
- numpy：数组运算（pip install numpy）
- torch：CUDA 加速核心（需安装带 CUDA 的 PyTorch，命令：pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118）
- tqdm：处理进度可视化（pip install tqdm）
- os：文件路径处理（Python 内置库，无需额外安装）
注意事项：
- 输入栅格必须为 uint8 数据类型，否则会报错（程序会自动校验）
- 需确保系统 GPU 支持 CUDA 且 PyTorch 已正确配置 CUDA 环境，否则无法运行
- 输入栅格需保持空间参数一致（相同尺寸、投影、地理变换），否则合并会错位
- 输入文件夹中仅放入需合并的.tif 文件，避免其他无关.tif 文件干扰
- 输出路径支持相对路径（如 "./输出影像/merged.tif"）和绝对路径，输出目录需手动创建
- 冲突判定规则：同一像素位置有 2 个及以上输入图层为非 0 值，即判定为冲突
=============================================================================="""
import os
import rasterio
import numpy as np
import torch  # 导入 PyTorch 库
from tqdm import tqdm


def merge_uint8_rasters_skip_conflicts(
    input_folder,
    output_path,
    block_size=256
):
    """
    合并多个 uint8 栅格图像，跳过有冲突（多图层同位置非 0 值）的像素点，使用 PyTorch 和 CUDA 加速

    参数:
        input_folder: 存放所有输入栅格的文件夹路径
        output_path: 合并输出文件路径
        block_size: 分块大小（默认 256，可根据 GPU 内存调整）
    """
    # 检查 CUDA 是否可用
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA 不可用，请确保您的系统有支持 CUDA 的 GPU 并正确安装了 PyTorch"
        )

    # 获取所有输入 TIFF 文件
    input_files = [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if f.endswith('.tif')
    ]
    if not input_files:
        raise ValueError("输入文件夹中未找到.tif 文件")

    num_files = len(input_files)

    # 读取第一个文件获取元数据，并校验数据类型
    with rasterio.open(input_files[0]) as src0:
        profile = src0.profile.copy()
        width = src0.width
        height = src0.height
        dtype = src0.dtypes[0]

        # 强制校验输入数据类型为 uint8
        if dtype != 'uint8':
            raise ValueError(f"输入数据类型不是 uint8，而是: {dtype}")

    # 确保输出数据类型为 uint8
    profile['dtype'] = 'uint8'

    # 创建输出文件并分块处理
    with rasterio.open(output_path, 'w', **profile) as dst:
        # 计算总块数（用于进度条）
        total_chunks = ((height - 1) // block_size + 1) * ((width - 1) // block_size + 1)

        # 外层进度条（整体处理进度）
        with tqdm(total=total_chunks, desc="整体处理进度", position=0) as outer_pbar:
            # 分块遍历（垂直方向）
            for y in range(0, height, block_size):
                y_end = min(y + block_size, height)
                # 分块遍历（水平方向）
                for x in range(0, width, block_size):
                    x_end = min(x + block_size, width)

                    # 计算当前块的尺寸
                    chunk_height = y_end - y
                    chunk_width = x_end - x

                    # 在 GPU 上初始化结果数组和投票栈（存储所有图层的当前块数据）
                    result_chunk = torch.zeros(
                        (chunk_height, chunk_width),
                        dtype=torch.uint8,
                        device='cuda'
                    )
                    vote_stack = torch.zeros(
                        (num_files, chunk_height, chunk_width),
                        dtype=torch.uint8,
                        device='cuda'
                    )

                    # 加载所有图层的当前块数据到 GPU
                    for i, file_path in enumerate(input_files):
                        with rasterio.open(file_path) as src:
                            # 从文件读取当前块数据（CPU 端）
                            data_chunk_cpu = src.read(1, window=((y, y_end), (x, x_end)))
                            # 传输到 GPU 并存入投票栈
                            vote_stack[i] = torch.from_numpy(data_chunk_cpu).to('cuda')

                    # 在 GPU 上执行冲突检测和数据合并
                    # 1. 生成非 0 值掩码（标记每个图层的有效像素）
                    nonzero_mask = vote_stack > 0
                    # 2. 统计每个像素的有效图层数量（用于判定冲突）
                    vote_count = torch.sum(nonzero_mask, dim=0)
                    # 3. 标记无冲突像素（仅单个图层有效）
                    unique_mask = vote_count == 1

                    # 4. 提取无冲突像素的数值（仅保留唯一有效图层的值）
                    for i in range(num_files):
                        # 当前图层的有效且无冲突的掩码
                        layer_mask = nonzero_mask[i] & unique_mask
                        # 赋值到结果数组
                        result_chunk[layer_mask] = vote_stack[i][layer_mask]

                    # 将结果从 GPU 传输回 CPU（转为 numpy 数组）
                    result_chunk_cpu = result_chunk.cpu().numpy()

                    # 写入当前块到输出文件
                    dst.write(result_chunk_cpu, 1, window=((y, y_end), (x, x_end)))

                    # 更新进度条
                    outer_pbar.update(1)

    print(f"\n✅ 合并完成（跳过冲突像素），输出保存于: {output_path}")


# 示例运行（主函数入口）
if __name__ == "__main__":
    merge_uint8_rasters_skip_conflicts(
        input_folder=r"路径"  # 输入栅格文件夹路径
        output_path=r"路径",  # 输出文件路径
        block_size=256  # 分块大小，可根据 GPU 显存调整（256/512/128）
    )