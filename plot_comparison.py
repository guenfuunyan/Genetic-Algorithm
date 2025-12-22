# File: plot_comparison.py
# Đảm bảo file này nằm cùng thư mục với GA_core.py và GAMA_core.py

import matplotlib.pyplot as plt
import numpy as np

# 1. IMPORT TRỰC TIẾP TỪ 2 FILE
import GA_core      # Import thuật toán GA thường
import GAMA_core    # Import thuật toán Memetic (GAMA)

print("--- Đang khởi tạo môi trường ---")

# 2. Lấy giải pháp Baseline (Lấy từ module nào cũng được vì logic vật lý giống nhau)
# Chúng ta lấy từ GA_core làm chuẩn
baseline = GA_core.baseline_solution()
se_baseline = GA_core.avg_se(baseline)
fitness_baseline = baseline.fitness
print(f"Baseline Fitness: {fitness_baseline:.2f}")

# 3. Chạy thuật toán GA Tiêu chuẩn (Standard GA)
print("\n--- Đang chạy Standard GA (GA_core) ---")
# Lưu ý: Hàm genetic_algorithm trả về (best_ind, history)
best_ga, ga_curve = GA_core.genetic_algorithm(
    pop_size=50, 
    generations=150,       # Bạn có thể tăng lên 400 nếu muốn kỹ hơn
    crossover_rate=0.8,
    mutation_rate=0.1
)
se_ga = GA_core.avg_se(best_ga)
print(f"Standard GA Best Fitness: {best_ga.fitness:.2f}")

# 4. Chạy thuật toán Memetic GA (GAMA_core)
print("\n--- Đang chạy Memetic GA (GAMA_core) ---")
best_gama, gama_curve = GAMA_core.genetic_algorithm(
    pop_size=50, 
    generations=150, 
    crossover_rate=0.8,
    mutation_rate=0.1
)
se_gama = GAMA_core.avg_se(best_gama)
print(f"GAMA Best Fitness: {best_gama.fitness:.2f}")

# ==========================================
# VẼ BIỂU ĐỒ 1: SO SÁNH HỘI TỤ (Convergence)
# ==========================================
plt.figure(figsize=(10, 6))

# Vẽ đường GAMA (Màu xanh lá - Tốt nhất)
plt.plot(gama_curve, label="Proposed GAMA (Memetic)", color='green', linewidth=2)

# Vẽ đường GA thường (Màu xanh dương)
plt.plot(ga_curve, label="Standard GA", color='blue', linestyle="-", linewidth=1.5, alpha=0.8)

# Vẽ đường Baseline (Màu đỏ đứt đoạn)
plt.axhline(fitness_baseline, color='red', linestyle="--", label="Baseline (Max-RSRP)", linewidth=2)

plt.xlabel("Generation")
plt.ylabel("Fitness (Sum SE - Penalty)")
plt.title("So sánh tốc độ hội tụ: Standard GA vs Memetic GA")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================================
# VẼ BIỂU ĐỒ 2: SO SÁNH HIỆU NĂNG (Bar Chart)
# ==========================================
plt.figure(figsize=(7, 5))
labels = ['Baseline', 'Standard GA', 'Proposed GAMA']
values = [se_baseline, se_ga, se_gama]
colors = ['gray', 'blue', 'green']

bars = plt.bar(labels, values, color=colors, width=0.6)

# Viết số liệu lên đầu cột
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f'{yval:.3f}', ha='center', va='bottom', fontweight='bold')

plt.ylabel("Average Spectral Efficiency (bit/s/Hz)")
plt.title("Hiệu năng trung bình người dùng (Avg SE)")
plt.ylim(0, max(values) * 1.2)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# ==========================================
# VẼ BIỂU ĐỒ 3: CDF CỦA HIỆU NĂNG PHỔ (Spectral Efficiency)
# ==========================================

# 1. Tính SE chi tiết cho từng người dùng (User) từ các nghiệm tốt nhất
# Baseline
sinr_baseline = GA_core.compute_sinr(baseline)
se_users_baseline = np.log2(1 + sinr_baseline)

# Standard GA
sinr_ga = GA_core.compute_sinr(best_ga)
se_users_ga = np.log2(1 + sinr_ga)

# Proposed GAMA
sinr_gama = GAMA_core.compute_sinr(best_gama)
se_users_gama = np.log2(1 + sinr_gama)

# 2. Hàm hỗ trợ tính CDF
def get_cdf(data):
    sorted_data = np.sort(data)
    yvals = np.arange(1, len(data) + 1) / len(data)
    return sorted_data, yvals

x_base, y_base = get_cdf(se_users_baseline)
x_ga, y_ga = get_cdf(se_users_ga)
x_gama, y_gama = get_cdf(se_users_gama)

# 3. Vẽ biểu đồ
plt.figure(figsize=(10, 6))

plt.plot(x_gama, y_gama, label="Proposed GAMA", color='green', linewidth=2.5)
plt.plot(x_ga, y_ga, label="Standard GA", color='blue', linestyle="-", linewidth=2)
plt.plot(x_base, y_base, label="Baseline", color='red', linestyle="--", linewidth=2)

# Trang trí
plt.xlabel("Spectral Efficiency (bit/s/Hz)")
plt.ylabel("CDF (Cumulative Distribution Function)")
plt.title("Phân phối tích lũy hiệu năng phổ (CDF of SE)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Đánh dấu điểm 95%-likely throughput (tại y=0.05) để báo cáo
# Đây là chỉ số quan trọng cho người dùng ở ranh giới (cell-edge)
plt.axhline(0.05, color='gray', linestyle=':', alpha=0.5)
plt.text(0, 0.06, 'Cell-edge users (5%-tile)', fontsize=9, color='gray')

plt.tight_layout()
plt.show()

# In ra số liệu 95%-likely (người dùng yếu nhất) để đưa vào báo cáo
print(f"\n--- 95%-Likely Spectral Efficiency (5th percentile) ---")
print(f"Baseline: {np.percentile(se_users_baseline, 5):.4f} bit/s/Hz")
print(f"Standard GA: {np.percentile(se_users_ga, 5):.4f} bit/s/Hz")
print(f"Proposed GAMA: {np.percentile(se_users_gama, 5):.4f} bit/s/Hz")