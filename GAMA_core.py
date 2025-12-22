import numpy as np
import random

# =========================
# 1. Tham số hệ thống
# =========================
L = 100            # số AP
K = 40             # số UE
tau_p = 10         # số pilot
N_AP = 5           # số AP tối đa phục vụ mỗi UE (Constraint)

NOISE_POWER = 1.0
LAMBDA_PILOT = 0.5
LAMBDA_CLUSTER = 0.2

def local_search(individual, intensity=5):
    """
    Cố gắng cải thiện cá thể bằng cách thử thay đổi Pilot cho một số User ngẫu nhiên.
    intensity: Số lượng User được chọn để tối ưu cục bộ.
    """
    # Copy fitness hiện tại để so sánh
    current_fitness = individual.fitness 
    if current_fitness is None or current_fitness == -np.inf:
        current_fitness = evaluate_fitness(individual)
    
    # Chọn ngẫu nhiên một vài User để tinh chỉnh
    users_to_optimize = random.sample(range(K), min(K, intensity))
    
    for k in users_to_optimize:
        original_pilot = individual.pilot[k]
        best_pilot_for_k = original_pilot
        
        # Thử tất cả các pilot khác cho user k này
        for p in range(tau_p):
            if p == original_pilot:
                continue
                
            # Gán thử pilot mới
            individual.pilot[k] = p
            
            # Tính nhanh fitness mới (Lưu ý: để tối ưu tốc độ, đúng ra nên tính delta, 
            # nhưng gọi lại evaluate_fitness cho đơn giản code)
            new_fitness = evaluate_fitness(individual)
            
            if new_fitness > current_fitness:
                current_fitness = new_fitness
                best_pilot_for_k = p
            else:
                # Nếu không tốt hơn, hoàn tác
                individual.pilot[k] = original_pilot
                individual.fitness = current_fitness # Restore fitness cũ
        
        # Chốt pilot tốt nhất tìm được cho user k
        individual.pilot[k] = best_pilot_for_k
        individual.fitness = current_fitness

    return individual

# =========================
# 2. Mô hình kênh & Tiện ích
# =========================
def generate_large_scale_fading(L, K):
    return np.random.lognormal(mean=0.0, sigma=1.0, size=(L, K))

# Khởi tạo dữ liệu global một lần
np.random.seed(42) # Cố định seed để tái lập kết quả
BETA = generate_large_scale_fading(L, K)

# =========================
# 3. Cá thể GA
# =========================
class Individual:
    def __init__(self, randomize_cluster=False):
        # Pilot assignment ngẫu nhiên
        self.pilot = np.random.randint(0, tau_p, size=K)
        
        # Clustering:
        self.cluster = np.zeros((L, K), dtype=int)
        
        if randomize_cluster:
            # Khởi tạo ngẫu nhiên có kiểm soát (cho GA tìm tòi)
            for k in range(K):
                # Chọn ngẫu nhiên N_AP trong top 2*N_AP AP mạnh nhất (để không chọn AP quá yếu)
                candidates = np.argsort(BETA[:, k])[-(2*N_AP):] 
                chosen = np.random.choice(candidates, N_AP, replace=False)
                self.cluster[chosen, k] = 1
        else:
            # Khởi tạo heuristic (Strongest APs) - dùng cho Baseline hoặc cá thể đầu
            for k in range(K):
                ap_idx = np.argsort(BETA[:, k])[-N_AP:]
                self.cluster[ap_idx, k] = 1

        self.fitness = -np.inf

# =========================
# 4. SINR và SE (Đã sửa Interference)
# =========================
def compute_sinr(individual):
    sinr = np.zeros(K)
    
    # Pre-compute serving sets để tăng tốc
    serving_sets = [np.where(individual.cluster[:, k] == 1)[0] for k in range(K)]

    for k in range(K):
        serving_APs_k = serving_sets[k]
        if len(serving_APs_k) == 0:
            sinr[k] = 0
            continue
            
        # Signal Power (giả sử MRC/Zero-Forcing đơn giản là tổng Beta)
        # Trong thực tế cần tính theo công thức ước lượng kênh MMSE
        signal = np.sum(BETA[serving_APs_k, k])**2 # Tín hiệu thường bình phương trong công thức SINR

        interference = 0.0
        for i in range(K):
            if i != k:
                # Pilot Contamination: Nếu cùng pilot
                if individual.pilot[i] == individual.pilot[k]:
                    # Nhiễu từ user i lên các AP đang phục vụ k
                    # SỬA: Không dùng intersect, nhiễu tác động lên tập serving của k
                    interference += np.sum(BETA[serving_APs_k, i])**2
                
                # (Optional) Nếu mô phỏng đầy đủ cần cộng thêm nhiễu non-coherent interference
                # nhưng với bài toán Pilot Allocation thì pilot contamination là chính.

        sinr[k] = signal / (interference + NOISE_POWER)

    return sinr

def compute_sum_se(individual):
    sinr = compute_sinr(individual)
    return np.sum(np.log2(1 + sinr))

def avg_se(individual):
    sinr = compute_sinr(individual)
    return np.mean(np.log2(1 + sinr))

# =========================
# 5. Fitness & Penalty
# =========================
def evaluate_fitness(individual):
    se = compute_sum_se(individual)
    
    # Penalty nếu số lượng AP phục vụ > N_AP (Soft constraint)
    # Vì code init/mutation đã ép cứng N_AP nên penalty này có thể thừa, 
    # nhưng giữ lại để an toàn.
    c_pen = 0
    for k in range(K):
        if np.sum(individual.cluster[:, k]) > N_AP:
            c_pen += 1
            
    # Pilot penalty: Tránh pilot trùng nhau cho user gần nhau
    p_pen = 0
    # Logic cũ của bạn O(K^2) hơi chậm, nhưng tạm chấp nhận với K=40.
    
    individual.fitness = se - LAMBDA_CLUSTER * c_pen # Bỏ pilot penalty nếu muốn maximize SE thuần túy
    return individual.fitness

# =========================
# 6. Baseline Solution
# =========================
def baseline_solution():
    ind = Individual(randomize_cluster=False) # Strongest APs
    ind.pilot = np.array([k % tau_p for k in range(K)]) # Round-robin pilots
    evaluate_fitness(ind)
    return ind

# =========================
# 7. GA Operators (Đã sửa Mutation)
# =========================
def mutation(individual, p_mut=0.1):
    # Mutate Pilot
    for k in range(K):
        if random.random() < p_mut:
            individual.pilot[k] = random.randint(0, tau_p - 1)

    # Mutate Cluster (SỬA LỖI LOGIC)
    # Cho phép thay đổi AP phục vụ để tìm cấu hình tốt hơn
    for k in range(K):
        if random.random() < p_mut:
            # Logic: Bỏ 1 AP hiện tại, thêm 1 AP mới từ danh sách tiềm năng
            current_aps = np.where(individual.cluster[:, k] == 1)[0]
            if len(current_aps) > 0:
                # Tắt 1 AP ngẫu nhiên
                remove_idx = random.choice(current_aps)
                individual.cluster[remove_idx, k] = 0
                
                # Bật 1 AP mới (trong top 20 AP mạnh nhất chẳng hạn)
                candidates = np.argsort(BETA[:, k])[-20:]
                # Loại những AP đang bật
                candidates = np.setdiff1d(candidates, current_aps)
                if len(candidates) > 0:
                    add_idx = random.choice(candidates)
                    individual.cluster[add_idx, k] = 1

def crossover(parent1, parent2):
    child = Individual(randomize_cluster=False)
    
    # Uniform crossover cho pilot
    mask_pilot = np.random.rand(K) > 0.5
    child.pilot = np.where(mask_pilot, parent1.pilot, parent2.pilot)

    # Uniform crossover cho cluster (theo từng user)
    mask_cluster = np.random.rand(K) > 0.5
    for k in range(K):
        if mask_cluster[k]:
            child.cluster[:, k] = parent1.cluster[:, k].copy()
        else:
            child.cluster[:, k] = parent2.cluster[:, k].copy()
            
    return child

def tournament_selection(population, size=3):
    candidates = random.sample(population, size)
    return max(candidates, key=lambda ind: ind.fitness)

# =========================
# 8. Main Algorithm
# =========================
# Trong file GA_core.py

def genetic_algorithm(
    pop_size=80,      # Giữ nguyên pop_size của bạn
    generations=400,
    crossover_rate=0.8,
    mutation_rate=0.1
):
    # 1. Khởi tạo
    # 1. Khởi tạo đa dạng (SỬA LẠI ĐOẠN NÀY)
    population = []
    # 20% cá thể khởi tạo theo heuristic (strongest APs) để có nền tảng tốt
    for _ in range(int(pop_size * 0.2)):
        ind = Individual(randomize_cluster=False)
        evaluate_fitness(ind)
        population.append(ind)
    
    # 80% còn lại random cluster để Local Search có không gian khám phá
    for _ in range(pop_size - int(pop_size * 0.2)):
        ind = Individual(randomize_cluster=True) # <--- Quan trọng
        evaluate_fitness(ind)
        population.append(ind)

    # Lưu lại cá thể tốt nhất lịch sử (Best Overall)
    best_overall = max(population, key=lambda ind: ind.fitness)
    best_history = []

    for gen in range(generations):
        new_population = []

        # --- QUAN TRỌNG: ELITISM ---
        # Luôn đưa cá thể tốt nhất hiện tại vào quần thể mới đầu tiên
        # Lưu ý: Phải dùng copy() hoặc tạo mới để tránh tham chiếu bị sửa đổi
        elite = Individual()
        elite.pilot = best_overall.pilot.copy()
        elite.cluster = best_overall.cluster.copy()
        elite.fitness = best_overall.fitness
        new_population.append(elite)
        # ---------------------------

        # Các vị trí còn lại (pop_size - 1) thì lai ghép/đột biến bình thường
        while len(new_population) < pop_size:
            parent1 = tournament_selection(population)
            parent2 = tournament_selection(population)

            if random.random() < crossover_rate:
                child = crossover(parent1, parent2)
            else:
                child = Individual() # hoặc copy parent1
                child.pilot = parent1.pilot.copy()
                child.cluster = parent1.cluster.copy()

            mutation(child, mutation_rate)
            
            # --- ĐÁNH GIÁ SƠ BỘ ---
            evaluate_fitness(child)
            
            # --- BƯỚC CẢI TIẾN: LOCAL SEARCH ---
            # Chỉ áp dụng Local Search cho những cá thể có tiềm năng (fitness khá)
            # hoặc áp dụng ngẫu nhiên để tiết kiệm thời gian tính toán
            if random.random() < 0.3:  # 30% cơ hội được tinh chỉnh sâu
                local_search(child, intensity=5) # Tinh chỉnh 5 user
            
            new_population.append(child)

        # Cập nhật quần thể
        population = new_population
        
        # Tìm cá thể tốt nhất trong quần thể mới để cập nhật best_overall
        current_best = max(population, key=lambda ind: ind.fitness)
        if current_best.fitness > best_overall.fitness:
            best_overall = current_best # Update nếu tìm được cái tốt hơn

        # Lưu lại fitness của best_overall (đường này sẽ luôn đi lên hoặc đi ngang)
        best_history.append(best_overall.fitness)

        if gen % 50 == 0:
            print(f"Gen {gen}, Best Fitness = {best_overall.fitness:.3f}")

    return best_overall, best_history

# =========================
# Interface cho file plot
# =========================
def run_experiment():
    print("Running GA optimization...")
    best_ga, ga_curve = genetic_algorithm()
    baseline = baseline_solution()
    return best_ga, ga_curve, baseline

if __name__ == "__main__":
    run_experiment()