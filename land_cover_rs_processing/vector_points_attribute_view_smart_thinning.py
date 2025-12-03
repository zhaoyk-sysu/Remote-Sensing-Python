"""==============================================================================
矢量点属性查看与智能抽稀工具
功能说明：
1. 支持矢量点数据（Shapefile）的属性信息全景输出，含字段详情、空间范围、类别分布、缺失值统计
2. 提供三种抽稀模式：分层抽样（按指定字段-类别精准控制保留数量）、随机抽样（固定保留点数）、比例抽样（按比例保留）
3. 抽稀过程支持去重逻辑，避免分层抽样时重复选择同一点
4. 支持随机种子设置，确保抽稀结果可复现，自动创建输出目录
使用说明：
1. 选择下方示例配置（config_stratified/config_random/config_random_ratio），取消对应注释即可使用
2. 核心参数配置：
   - input_vector：输入矢量点文件路径（Shapefile 格式，.shp）
   - output_path：输出抽稀后矢量文件路径
   - target_count：目标保留总点数（优先级高于 target_ratio）
   - target_ratio：保留比例（0-1 之间，仅比例抽样时使用）
   - random_seed：随机种子（建议设置，保证结果可复现）
   - stratified_fields：分层抽样配置（{字段名: {类别值：保留数量}}）
3. 程序会先输出输入矢量的属性信息，再执行抽稀操作，最终输出抽稀后的类别分布
依赖环境：
- geopandas：矢量数据读写与处理（pip install geopandas）
- pandas：属性数据统计分析（pip install pandas）
- shapely：几何对象处理（pip install shapely）
- random：随机抽样（Python 内置库，无需额外安装）
- os：文件路径与目录创建（Python 内置库，无需额外安装）
注意事项：
- 输入矢量格式仅支持 ESRI Shapefile（.shp），需确保.shp/.shx/.dbf/.prj 等附属文件完整
- 分层抽样时，指定的字段名和类别值需在输入矢量中存在，否则会提示警告并跳过
- 目标保留点数（target_count）不能超过输入矢量总点数，程序会自动取最小值
- 类别字段自动检测（含 'class' 或 'category' 关键词的字段），无需手动指定
- 输出路径支持相对路径和绝对路径，输出目录不存在时会自动创建
- 抽稀后的矢量文件保持与输入一致的空间参考系统（CRS）和属性字段结构
=============================================================================="""
import geopandas as gpd
import pandas as pd
import random
import os
from shapely.geometry import Point


def print_vector_attributes(input_vector, target_class=3):
    """输出矢量数据的属性信息，并统计指定类别的数量"""
    if not os.path.exists(input_vector):
        raise FileNotFoundError(f"输入文件不存在: {input_vector}")

    # 读取矢量文件
    gdf = gpd.read_file(input_vector)
    total_points = len(gdf)

    if total_points == 0:
        raise ValueError("输入矢量文件中不包含任何点要素。")

    print("\n 矢量数据属性信息:")
    print(f"文件路径: {input_vector}")
    print(f"要素类型: {gdf.geom_type.unique()}")
    print(f"总点数: {total_points}")
    print(f"空间参考系统: {gdf.crs}")

    # 输出字段信息
    print("\n 属性字段:")
    class_fields = []  # 支持多个类别字段检测
    for col in gdf.columns:
        if col != 'geometry':  # 排除几何字段
            dtype = gdf[col].dtype

            # 获取前几个值作为示例
            sample = gdf[col].dropna().head(3).tolist()
            sample_str = ",".join([str(v) for v in sample])
            if len(sample) < 3 and len(gdf[col].dropna()) > 0:
                sample_str += "(仅有的非空值)"

            # 特殊处理分类字段（唯一值较少的字段）
            unique_values = gdf[col].nunique()
            if unique_values < 20 and unique_values > 0:
                unique_list = gdf[col].dropna().unique().tolist()[:10]
                unique_str = ",".join([str(v) for v in unique_list])
                if unique_values > 10:
                    unique_str += ", ..."
                print(f"{col} ({dtype}): {sample_str} [分类值: {unique_str}]")

                # 检测分类字段并记录
                if 'class' in col.lower() or 'category' in col.lower():
                    class_fields.append(col)
            else:
                print(f" {col} ({dtype}): {sample_str}")

    # 输出空间范围
    bounds = gdf.total_bounds
    print("\n 空间范围:")
    print(f"最小 X: {bounds[0]:.6f}")
    print(f"最小 Y: {bounds[1]:.6f}")
    print(f"最大 X: {bounds[2]:.6f}")
    print(f"最大 Y: {bounds[3]:.6f}")

    # 检查是否有缺失值
    missing_values = gdf.isna().sum()
    has_missing = any(missing_values > 0)
    if has_missing:
        print("\n 缺失值统计:")
        for col, count in missing_values.items():
            if count > 0:
                percent = (count / total_points) * 100
                print(f"{col}: {count} 个缺失值 ({percent:.2f}%)")

    # 统计各类别的数量（支持多个类别字段）
    if class_fields:
        print("\n 类别字段检测结果:", class_fields)
        # 优先使用第一个类别字段进行统计
        main_class_field = class_fields[0]
        print(f"使用主要类别字段: {main_class_field}")
        print("类别分布:")
        class_counts = gdf[main_class_field].value_counts().sort_index()
        for class_val, count in class_counts.items():
            percent = (count / total_points) * 100
            print(f"类别 {class_val}: {count} 点 ({percent:.2f}%)")

        # 单独显示目标类别的数量
        target_class_count = len(gdf[gdf[main_class_field] == target_class])
        print(f"\n 目标类别 {target_class} 的点数: {target_class_count}")
    else:
        print(f"\n 警告：未检测到明显的类别字段（如 'class' 或 'category'），无法统计类别分布。")

    print("\n")


def thin_vector_points(
    input_vector,
    output_path,
    target_ratio=None,  # 0~1 之间的保留比例
    target_count=None,  # 保留的总点数（优先级高于 ratio）
    random_seed=None,
    stratified_fields=None  # 分层抽样配置，格式: {字段名: {类别值：保留数量}}
):
    """对矢量点进行抽稀，支持随机抽样或分层抽样，严格控制最终保留点数"""
    # 检查输入文件
    if not os.path.exists(input_vector):
        raise FileNotFoundError(f"输入文件不存在: {input_vector}")

    # 创建输出目录
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"已创建输出目录: {output_dir}")

    # 读取矢量文件
    gdf = gpd.read_file(input_vector)
    total_points = len(gdf)

    if total_points == 0:
        raise ValueError("输入矢量文件中不包含任何点要素。")

    print(f"预处理 - 总点数: {total_points}")

    # 设置随机种子（确保可复现）
    if random_seed is not None:
        random.seed(random_seed)
        print(f"使用随机种子: {random_seed}")

    # 确定总体保留数量
    if target_count is not None:
        overall_keep_count = min(target_count, total_points)
    elif target_ratio is not None:
        if not (0 < target_ratio <= 1):
            raise ValueError("target_ratio 必须在 (0, 1] 范围内")
        overall_keep_count = max(1, int(total_points * target_ratio))
    else:
        raise ValueError("请指定 target_ratio 或 target_count 参数")

    print(f"抽稀设置 - 目标保留点数: {overall_keep_count}")

    # 分层抽样逻辑
    if stratified_fields and isinstance(stratified_fields, dict):
        print("使用分层抽样模式...")

        # 验证分层字段是否存在
        for field in stratified_fields.keys():
            if field not in gdf.columns:
                raise ValueError(f"指定的分层字段 '{field}' 不存在于数据中")

        # 收集所有分层条件的抽样结果（去重）
        selected_indices = set()  # 用集合存储已选中的索引，避免重复

        # 处理每个分层字段
        for field, class_config in stratified_fields.items():
            for class_val, keep_count in class_config.items():
                # 获取该类别所有点
                class_mask = gdf[field] == class_val
                class_points = gdf[class_mask]
                class_indices = class_points.index.tolist()
                class_total = len(class_indices)

                if class_total == 0:
                    print(f"警告：字段 '{field}' 中类别 '{class_val}' 无匹配点，跳过")
                    continue

                # 确保保留点数不超过该类别总点数
                actual_keep = min(keep_count, class_total)
                print(f"字段 '{field}', 类别 '{class_val}': 总点数 {class_total}, 计划保留 {actual_keep} 点")

                # 从该类别中随机选择（排除已选中的点）
                available_indices = [idx for idx in class_indices if idx not in selected_indices]
                available_count = len(available_indices)

                if available_count == 0:
                    print(f"字段 '{field}', 类别 '{class_val}': 所有点已被其他条件选中，无需重复选择")
                    continue

                # 调整实际保留数量（考虑已选情况）
                final_keep = min(actual_keep, available_count)
                if final_keep < actual_keep:
                    print(f"字段 '{field}', 类别 '{class_val}': 可用点不足，实际保留 {final_keep} 点")

                # 随机选择并添加到集合
                sampled = random.sample(available_indices, final_keep)
                selected_indices.update(sampled)

        # 转换为列表并排序
        stratified_indices = sorted(selected_indices)
        stratified_count = len(stratified_indices)
        print(f"分层抽样完成 - 去重后已保留 {stratified_count} 点")

        # 计算还需要从剩余数据中抽取的点数
        remaining_keep = overall_keep_count - stratified_count

        if remaining_keep > 0:
            print(f"需要从剩余数据中补充抽取 {remaining_keep} 点")
            # 剩余点 = 总点 - 已选中的点
            all_indices = set(gdf.index.tolist())
            remaining_indices = list(all_indices - selected_indices)
            remaining_total = len(remaining_indices)

            if remaining_total == 0:
                print("警告：无剩余点可抽取，分层抽样结果即为最终结果")
                final_indices = stratified_indices
            else:
                # 从剩余点中补充抽取
                actual_remaining_keep = min(remaining_keep, remaining_total)
                remaining_sampled = random.sample(remaining_indices, actual_remaining_keep)
                final_indices = stratified_indices + remaining_sampled
                print(f"从剩余 {remaining_total} 点中补充抽取 {actual_remaining_keep} 点")
        else:
            # 分层抽样已满足或超过目标，截断到目标数量
            if stratified_count > overall_keep_count:
                print(f"分层抽样结果 ({stratified_count} 点) 超过目标，随机截断到 {overall_keep_count} 点")
                final_indices = random.sample(stratified_indices, overall_keep_count)
            else:
                final_indices = stratified_indices

        # 构建抽稀结果
        gdf_thinned = gdf.loc[final_indices].copy().reset_index(drop=True)

    else:
        # 传统随机抽样
        print("使用传统随机抽样模式...")
        if total_points <= overall_keep_count:
            print("总点数小于等于目标保留点数，直接保留所有点")
            gdf_thinned = gdf.copy()
        else:
            # 随机抽样
            sampled_indices = random.sample(range(total_points), overall_keep_count)
            gdf_thinned = gdf.iloc[sampled_indices].copy().reset_index(drop=True)

    # 验证最终结果
    final_count = len(gdf_thinned)
    print(f"\n 抽稀结果验证：目标 {overall_keep_count} 点，实际保留 {final_count} 点")

    # 显示抽稀后的类别分布（如果有类别字段）
    class_fields = [
        col for col in gdf.columns
        if col != 'geometry' and ('class' in col.lower() or 'category' in col.lower())
    ]
    if class_fields and final_count > 0:
        print("\n 抽稀后的类别分布:")
        main_class_field = class_fields[0]
        class_counts = gdf_thinned[main_class_field].value_counts().sort_index()
        for class_val, count in class_counts.items():
            percent = (count / final_count) * 100
            print(f"类别 {class_val}: {count} 点 ({percent:.2f}%)")

    # 保存输出文件
    gdf_thinned.to_file(output_path)
    print(f"\n 抽稀后的矢量文件已保存至: {output_path}")


if __name__ == "__main__":
    # 示例 1：使用分层抽样
    config_stratified = {
        "input_vector":r"路径" ,
        "output_path": r"路径" ,
        "target_count": 15000,
        "random_seed": 66,
        "stratified_fields": {
            "class": {1: 2700, 3: 2500, 5: 2000, 7: 1000, 4: 3300, 2: 1800, 6: 650, 8: 1050}
        }
    }

    # 示例 2：使用传统随机抽样，保留 10000 点
    config_random = {
        "input_vector":r"路径" ,
        "output_path": r"路径" ,
        "target_count": 10000,
        "random_seed": 42
    }

    # 示例 3：使用比例抽样，保留 20% 的点
    config_random_ratio = {
        "input_vector": r"路径" ,
        "output_path": r"路径" ,
        "target_ratio": 0.2,
        "random_seed": 42
    }

    # 选择使用的配置
    config = config_stratified
    # config = config_random
    # config = config_random_ratio

    # 输出矢量点属性信息
    print_vector_attributes(config["input_vector"])

    # 进行矢量抽稀
    thin_vector_points(**config)
    print("矢量点抽稀完成！")