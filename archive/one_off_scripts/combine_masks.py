import os
import glob
import SimpleITK as sitk
import numpy as np

def combine_masks_to_multilabel(folder_path, output_filename="combined_masks.nii.gz"):
    # 1. 获取所有 .nii.gz 文件（排除可能的不相关文件）
    mask_files = glob.glob(os.path.join(folder_path, "*.nii.gz"))
    if not mask_files:
        print("❌ 未找到任何 .nii.gz 文件！")
        return

    # 按文件名排序，保证标签分配顺序稳定
    mask_files.sort()

    print(f"🔍 发现 {len(mask_files)} 个 mask 文件：")
    for f in mask_files:
        print(f"   {os.path.basename(f)}")

    # 2. 读取第一个文件作为参考空间
    ref_img = sitk.ReadImage(mask_files[0])
    ref_array = sitk.GetArrayFromImage(ref_img)  # 形状 (z, y, x)
    merged_array = np.zeros_like(ref_array, dtype=np.int32)

    # 3. 逐个处理 mask
    for idx, file_path in enumerate(mask_files, start=1):
        label = idx  # 从 1 开始递增
        img = sitk.ReadImage(file_path)
        arr = sitk.GetArrayFromImage(img)

        # 检查尺寸是否与参考一致（若不匹配则跳过并警告）
        if arr.shape != ref_array.shape:
            print(f"⚠️  跳过 {os.path.basename(file_path)}：尺寸不匹配（{arr.shape} vs {ref_array.shape}）")
            continue

        # 将非零体素赋值为当前标签
        mask_binary = arr > 0
        merged_array[mask_binary] = label
        print(f"✅ 已分配标签 {label:2d} -> {os.path.basename(file_path)}")

    # 4. 保存结果
    result_img = sitk.GetImageFromArray(merged_array)
    result_img.CopyInformation(ref_img)  # 复制空间信息
    output_path = os.path.join(folder_path, output_filename)
    sitk.WriteImage(result_img, output_path)
    print(f"\n🎉 合并完成！结果已保存至：\n{output_path}")

if __name__ == "__main__":
    # 请将这里的路径替换为你的实际文件夹路径
    mask_folder = r"D:\copd-radiomics\demoDICOM\20130826_Anonymous_CT_1.2.840.113619.186.3512539255108.20130826090532582.86427984_masks"
    combine_masks_to_multilabel(mask_folder)