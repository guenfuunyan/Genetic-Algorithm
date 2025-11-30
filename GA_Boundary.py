import numpy as np

# -------------------------------
# Cấu hình độ chính xác (Precision)
# -------------------------------
BITS_PER_VAR = 16  # Số bit cho mỗi biến (càng cao càng chính xác)
CHROMOSOME_LEN = BITS_PER_VAR * 2  # Tổng độ dài: 16 bit cho X + 16 bit cho Y

# -------------------------------
# Fitness function
# -------------------------------
def fitness_function(x, y):
    return 1.0 / (1.0 + x**2 + y**2)

# -------------------------------
# Helper: Decode Binary -> Real
# -------------------------------
def decode_population(pop_binary, x_r, y_r):
    """Chuyển đổi chuỗi nhị phân sang số thực."""
    # Tách phần bit của x và y
    x_bits = pop_binary[:, :BITS_PER_VAR]
    y_bits = pop_binary[:, BITS_PER_VAR:]
    
    # Tạo vector lũy thừa 2: [2^15, 2^14, ..., 2^0]
    powers_of_two = 2 ** np.arange(BITS_PER_VAR)[::-1]
    
    # Chuyển nhị phân sang số nguyên
    x_int = x_bits.dot(powers_of_two)
    y_int = y_bits.dot(powers_of_two)
    
    # Map sang miền giá trị thực: Min + (Val / Max_Int) * Range
    max_int = (2 ** BITS_PER_VAR) - 1
    
    x_real = x_r[0] + (x_int / max_int) * (x_r[1] - x_r[0])
    y_real = y_r[0] + (y_int / max_int) * (y_r[1] - y_r[0])
    
    return x_real, y_real

# -------------------------------
# 1. Initialize (Random 0/1)
# -------------------------------
def initialize_population(pop_size):
    # Tạo ma trận ngẫu nhiên 0 hoặc 1
    return np.random.randint(0, 2, size=(pop_size, CHROMOSOME_LEN))

# -------------------------------
# 2. Selection (Roulette Wheel)
# -------------------------------
def selection(pop_binary, fitness):
    total_fit = fitness.sum()
    probs = fitness / total_fit if total_fit > 0 else np.ones(len(fitness)) / len(fitness)
    
    indices = np.random.choice(len(pop_binary), size=len(pop_binary), p=probs)
    return pop_binary[indices]

# -------------------------------
# 3. Crossover (Single Point)
# -------------------------------
def crossover(parents, crossover_rate):
    offspring = parents.copy()
    n = len(parents)
    
    # Xáo trộn ngẫu nhiên để ghép cặp
    np.random.shuffle(offspring)
    
    for i in range(0, n - 1, 2):
        if np.random.random() < crossover_rate:
            # Chọn điểm cắt ngẫu nhiên (từ 1 đến len-1)
            point = np.random.randint(1, CHROMOSOME_LEN)
            
            # Swap đuôi
            # Cha: AAAAA|BBBB
            # Mẹ:  CCCCC|DDDD
            # Con1: AAAAA|DDDD
            # Con2: CCCCC|BBBB
            mask_tail = slice(point, None)
            
            row1_tail = offspring[i, mask_tail].copy()
            row2_tail = offspring[i+1, mask_tail].copy()
            
            offspring[i, mask_tail] = row2_tail
            offspring[i+1, mask_tail] = row1_tail
            
    return offspring

# -------------------------------
# Mutation (Boundary - Ép về biên)
# -------------------------------
def mutation(population, mutation_rate):
    """
    Thay vì sửa từng bit, hàm này xét từng biến (X và Y).
    Nếu đột biến xảy ra, ép biến đó về biên cực trị (Min hoặc Max).
    """
    pop_size, chrom_len = population.shape
    mid_point = chrom_len // 2  # Điểm phân chia giữa X và Y (16 bit đầu, 16 bit sau)

    for i in range(pop_size):
        # 1. Đột biến cho biến X (nửa đầu)
        if np.random.random() < mutation_rate:
            # Chọn ngẫu nhiên: 0 (toàn bit 0) hoặc 1 (toàn bit 1)
            val = np.random.randint(0, 2)
            population[i, :mid_point] = val # Gán toàn bộ slice

        # 2. Đột biến cho biến Y (nửa sau)
        if np.random.random() < mutation_rate:
            val = np.random.randint(0, 2)
            population[i, mid_point:] = val # Gán toàn bộ slice

    return population

# -------------------------------
# Main Loop
# -------------------------------
def run_canonical_ga():
    # Setup
    pop_size = 300
    generations = 200
    mutation_rate = 0.01  # Thấp hơn bản Real-coded vì đây là per-bit
    crossover_rate = 0.8
    x_r, y_r = (-10.0, 10.0), (-10.0, 10.0)
    
    # Init
    pop = initialize_population(pop_size)
    
    for gen in range(generations):
        # Decode & Evaluate
        x_real, y_real = decode_population(pop, x_r, y_r)
        fitness = fitness_function(x_real, y_real)
        
        # Elitism (Giữ lại cá thể tốt nhất)
        best_idx = np.argmax(fitness)
        elite_chrom = pop[best_idx].copy()
        
        # In kết quả định kỳ
        if gen % 20 == 0:
            print(f"Gen {gen:3d}: Best Fit = {fitness[best_idx]:.6f}")
        
        # Standard GA Steps
        parents = selection(pop, fitness)
        offspring = crossover(parents, crossover_rate)
        offspring = mutation(offspring, mutation_rate)
        
        # Đưa elite trở lại (thay thế thằng đầu tiên)
        offspring[0] = elite_chrom
        pop = offspring

    # Kết quả cuối cùng
    x_final, y_final = decode_population(pop, x_r, y_r)
    fit_final = fitness_function(x_final, y_final)
    best_idx = np.argmax(fit_final)
    
    print(f"\nFinal Result:")
    print(f"x = {x_final[best_idx]:.6f}")
    print(f"y = {y_final[best_idx]:.6f}")
    print(f"Fitness = {fit_final[best_idx]:.6f}")

if __name__ == "__main__":
    run_canonical_ga()