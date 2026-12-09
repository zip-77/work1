from datasets import load_from_disk
dataset = load_from_disk(r"D:\datasets\Twitter_AI")
print(f"数据总行数：{len(dataset)}")
print(f"包含列：{dataset.column_names}")

# 查看第一条数据的文案
print("第一条样本的caption：", dataset[0]["caption"])