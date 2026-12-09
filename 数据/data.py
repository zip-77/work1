import os

#配置 HF Mirror 镜像站，国内大幅提升下载速度（对应你访问的 hf-mirror.com）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# ==================== 再导入并加载数据集 ====================
from datasets import load_dataset
# 执行这行时会自动下载数据集到上面设置的D盘缓存目录
dataset = load_dataset(
    "NasrinImp/Twitter_AI",
    split="train",
    trust_remote_code=True
)

# 在D盘单独存一份可直接离线读取的副本
dataset.save_to_disk(r"D:\datasets\Twitter_AI")
