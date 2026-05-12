import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------- 模块1：加载与数据校验 ----------------------
print("=== 【1/5】加载用户RFM数据 ===")
df = pd.read_csv("user_rfm_data.csv")
print("\n1. 数据前5行预览：")
print(df.head())
print("\n2. 数据基本信息：")
print(df.info())
print("\n3. RFM指标统计详情：")
print(df[["recency", "frequency", "monetary"]].describe())


# ---------------------- 模块2：数据标准化 ----------------------
print("\n=== 【2/5】执行数据标准化 ===")
rfm_raw = df[["recency", "frequency", "monetary"]]
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_raw)
rfm_scaled_df = pd.DataFrame(rfm_scaled, columns=["recency_scaled", "frequency_scaled", "monetary_scaled"])
print("\n标准化后数据前5行：")
print(rfm_scaled_df.head())


# ---------------------- 模块3：确定最优分群数 ----------------------
print("\n=== 【3/5】计算最优分群数 ===")
k_test_range = range(2, 9)
inertia_list = []
silhouette_list = []
for k in k_test_range:
    kmeans_test = KMeans(n_clusters=k, random_state=42)
    kmeans_test.fit(rfm_scaled)
    inertia_list.append(kmeans_test.inertia_)
    current_sil_score = silhouette_score(rfm_scaled, kmeans_test.labels_)
    silhouette_list.append(current_sil_score)
    print(f"分群数k={k}，轮廓系数={current_sil_score:.4f}")
# 绘制肘部法则图
plt.figure(figsize=(10, 5))
plt.plot(k_test_range, inertia_list, marker="o", linewidth=2, color="#1f77b4")
plt.xlabel("分群数 k", fontsize=12)
plt.ylabel("惯性值 Inertia", fontsize=12)
plt.title("肘部法则：最优分群数判定", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.7)
plt.savefig("肘部法则图.png", dpi=300, bbox_inches="tight")
plt.close()
print("\n肘部法则图已保存：肘部法则图.png")
# 绘制轮廓系数图
plt.figure(figsize=(10, 5))
plt.plot(k_test_range, silhouette_list, marker="s", linewidth=2, color="#ff7f0e")
plt.xlabel("分群数 k", fontsize=12)
plt.ylabel("轮廓系数 Silhouette Score", fontsize=12)
plt.title("轮廓系数：分群效果评估", fontsize=14)
plt.grid(True, linestyle="--", alpha=0.7)
# 通用阈值：轮廓系数>0.5，分群效果优秀；>0.7，分群效果极佳
plt.axhline(y=0.5, color="red", linestyle="--", label="优秀分群阈值线")
plt.legend()
plt.savefig("轮廓系数评估图.png", dpi=300, bbox_inches="tight")
print("轮廓系数评估图已保存：轮廓系数评估图.png")


def find_best_k(k_range, silhouette_scores, inertia_scores):
    max_sil_score = max(silhouette_scores)
    best_k_candidates = [k for k, score in zip(k_range, silhouette_scores) if score == max_sil_score]
    if len(best_k_candidates) == 1:
        best_k = best_k_candidates[0]
        print(f"\n自动判定最优分群数：k={best_k}")
        print(f"判定依据：轮廓系数最大，值为{max_sil_score:.4f}")
        return best_k
    else:
        best_k = min(best_k_candidates)
        print(f"\n自动判定最优分群数：k={best_k}")
        print(f"判定依据：有{len(best_k_candidates)}个k的轮廓系数同为最大值{max_sil_score:.4f}，选择最小的k以降低运营成本")
        return best_k


best_k = find_best_k(k_test_range, silhouette_list, inertia_list)
print(f"\n最终科学判定最优分群数：k={best_k}")
# ---------------------- 模块4：训练最终模型+用户分群 ----------------------
print("\n=== 【4/5】训练最终K-Means模型 ===")
kmeans_final = KMeans(n_clusters=best_k, random_state=42)
df["cluster"] = kmeans_final.fit_predict(rfm_scaled)
cluster_rfm_mean = df.groupby("cluster")[["recency", "frequency", "monetary"]].mean().round(2)
print("\n每个分群的RFM指标平均值：")
print(cluster_rfm_mean)
cluster_name_map = {
    0: "高价值核心用户",  # R最小、F最大、M最大
    1: "潜力价值用户",    # R较小、F较大、M中等，有很大的价值提升空间
    2: "一般价值用户",    # R中等、F中等、M较低，普通活跃用户
    3: "低价值新用户",    # R较大、F较小、M极低，刚接触的新用户/低活跃用户
    4: "流失风险用户"     # R最大、F最小、M极低，即将流失/已流失
}
df["cluster_name"] = df["cluster"].map(cluster_name_map)
print("\n最终分群结果前10行预览：")
print(df[["user_id", "cluster", "cluster_name"]].head(10))
df.to_csv("用户分群最终结果.csv", index=False, encoding="utf-8-sig")
print("\n分群完整结果已保存：用户分群最终结果.csv")


# ---------------------- 模块5：生成专业可视化图表 ----------------------
print("\n=== 【5/5】生成专业可视化图表 ===")
plt.figure(figsize=(10, 8))
cluster_count = df["cluster_name"].value_counts()
plt.pie(
    cluster_count,
    labels=cluster_count.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=sns.color_palette("Set2", n_colors=5),
    textprops={"fontsize": 12}
)
plt.title("用户价值分群占比分布", fontsize=16, pad=20)
plt.savefig("用户分群占比饼图.png", dpi=300, bbox_inches="tight")
print("图表1已保存：用户分群占比饼图.png")
cluster_mean_normalized = (cluster_rfm_mean - cluster_rfm_mean.min()) / (cluster_rfm_mean.max() - cluster_rfm_mean.min())
cluster_mean_normalized = cluster_mean_normalized.T
plt.figure(figsize=(12, 8))
categories = ["最近消费间隔(R)", "消费频率(F)", "消费金额(M)"]
category_num = len(categories)
angles = [n / category_num * 2 * 3.14159 for n in range(category_num)]
angles += angles[:1]
ax = plt.subplot(111, polar=True)

for cluster_id in range(len(cluster_mean_normalized.columns)):
    values = cluster_mean_normalized.iloc[:, cluster_id].values.flatten().tolist()
    values += values[:1]
    ax.plot(angles, values, marker="o", linewidth=2, label=cluster_name_map[cluster_id])
    ax.fill(angles, values, alpha=0.2)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12)
ax.set_ylim(0, 1)
plt.title("用户分群RFM特征雷达图", fontsize=16, pad=30)
plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=12)
plt.savefig("用户分群特征雷达图.png", dpi=300, bbox_inches="tight")
print("图表2已保存：用户分群特征雷达图.png")

# 图表3：RFM指标分群箱线图（验证分群效果，展示群体差异）
plt.figure(figsize=(18, 6))
# 子图1：最近消费间隔(R)分布
plt.subplot(1, 3, 1)
sns.boxplot(x="cluster_name", y="recency", data=df, palette="Set2")
plt.title("最近消费间隔(R)分群分布", fontsize=14)
plt.xlabel("")
plt.xticks(rotation=30)
# 子图2：消费频率(F)分布
plt.subplot(1, 3, 2)
sns.boxplot(x="cluster_name", y="frequency", data=df, palette="Set2")
plt.title("消费频率(F)分群分布", fontsize=14)
plt.xlabel("")
plt.xticks(rotation=30)
# 子图3：消费金额(M)分布
plt.subplot(1, 3, 3)
sns.boxplot(x="cluster_name", y="monetary", data=df, palette="Set2")
plt.title("消费金额(M)分群分布", fontsize=14)
plt.xlabel("")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("RFM指标分群箱线图.png", dpi=300, bbox_inches="tight")
print("图表3已保存：RFM指标分群箱线图.png")
