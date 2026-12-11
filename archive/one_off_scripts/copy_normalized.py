import os
import shutil

source_root = r"E:\DICOM\2026-04-nifti"
target_root = r"E:\DICOM\2025-04-nifti-normailized"  # 若目标目录不存在会自动创建

def copy_normalized_files(src, dst):
    for dirpath, dirnames, filenames in os.walk(src):
        # 处理当前目录下的文件
        for fname in filenames:
            if "_normalized" in fname and fname.endswith(".nii.gz"):
                src_file = os.path.join(dirpath, fname)
                # 保留相对路径结构
                rel_path = os.path.relpath(dirpath, src)
                target_dir = os.path.join(dst, rel_path)
                os.makedirs(target_dir, exist_ok=True)
                target_file = os.path.join(target_dir, fname)
                shutil.copy2(src_file, target_file)
                print(f"✅ 已复制: {src_file} -> {target_file}")

if __name__ == "__main__":
    copy_normalized_files(source_root, target_root)
    print("🎉 完成！")