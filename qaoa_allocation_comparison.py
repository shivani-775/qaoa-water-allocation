# # -*- coding: utf-8 -*-
# import random
# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.optimize import minimize
# from typing import List, Dict

# # ================================
# # FARM CLASS
# # ================================
# class Farm:
#     def __init__(self, name: str, water_need: int, value_per_unit: float):
#         self.name = name
#         self.water_need = water_need
#         self.value_per_unit = value_per_unit
#         self.total_value = water_need * value_per_unit

#     def __repr__(self):
#         return f"{self.name}(need={self.water_need}, value/unit={self.value_per_unit})"

# # ================================
# # BASE QAOA CLASS
# # ================================
# class WaterAllocationQAOA:
#     """Original QAOA with fixed beta/gamma"""
#     def __init__(self, farms: List[Farm], total_water: int, penalty: float = 50.0):
#         self.farms = farms
#         self.total_water = total_water
#         self.penalty = penalty
#         self.n = len(farms)
#         self.qubo_matrix = None
#         self.best_solution = None
#         self.best_energy = float('inf')
#         self.convergence_history = []

#     def create_qubo(self) -> np.ndarray:
#         Q = np.zeros((self.n, self.n))
#         for i in range(self.n):
#             Q[i][i] = -self.farms[i].total_value
#         for i in range(self.n):
#             Q[i][i] += self.penalty * (self.farms[i].water_need ** 2)
#             Q[i][i] -= 2 * self.penalty * self.farms[i].water_need * self.total_water
#             for j in range(i+1, self.n):
#                 coupling = 2 * self.penalty * self.farms[i].water_need * self.farms[j].water_need
#                 Q[i][j] += coupling
#                 Q[j][i] += coupling
#         self.qubo_matrix = Q
#         return Q

#     def evaluate_energy(self, x: np.ndarray) -> float:
#         return float(x.T @ self.qubo_matrix @ x)

#     def qaoa_iteration(self, state: np.ndarray, beta: float, gamma: float) -> np.ndarray:
#         new_state = state.copy()
#         for i in range(self.n):
#             phase = sum(self.qubo_matrix[i][j] * state[j] for j in range(self.n))
#             new_state[i] = state[i] * np.cos(gamma * phase) + (1 - state[i]) * np.sin(gamma * phase)
#         for i in range(self.n):
#             old_val = new_state[i]
#             new_state[i] = old_val * np.cos(beta) + (1 - old_val) * np.sin(beta)
#         return new_state

#     def optimize(self, p: int = 2, iterations: int = 20) -> Dict:
#         self.create_qubo()
#         state = np.ones(self.n) * 0.5
#         self.convergence_history = []

#         for iter in range(iterations):
#             beta = (np.pi / 4) * (1 - iter / iterations)
#             gamma = (np.pi / 2) * (iter / iterations)
#             current_state = state.copy()
#             for _ in range(p):
#                 current_state = self.qaoa_iteration(current_state, beta, gamma)
#             measured = (current_state > 0.5).astype(int)
#             energy = self.evaluate_energy(measured)
#             self.convergence_history.append({'iteration': iter+1, 'energy': energy})
#             if energy < self.best_energy:
#                 self.best_energy = energy
#                 self.best_solution = measured.copy()
#         return self.calculate_results()

#     def calculate_results(self) -> Dict:
#         allocations = []
#         total_allocated = 0
#         total_value = 0
#         for i, farm in enumerate(self.farms):
#             allocated = bool(self.best_solution[i])
#             water = farm.water_need if allocated else 0
#             value = farm.total_value if allocated else 0
#             allocations.append({'farm': farm.name, 'allocated': allocated, 'water': water, 'value': value})
#             total_allocated += water
#             total_value += value
#         return {
#             'solution': self.best_solution,
#             'energy': self.best_energy,
#             'allocations': allocations,
#             'total_allocated': total_allocated,
#             'total_value': total_value,
#             'water_available': self.total_water,
#             'constraint_satisfied': abs(total_allocated - self.total_water) <= self.total_water * 0.2
#         }

# # ================================
# # IMPROVED QAOA CLASS
# # ================================
# class WaterAllocationQAOA_Improved(WaterAllocationQAOA):
#     """Improved QAOA with classical optimization of beta/gamma"""
#     def optimize(self, p: int = 2, iterations: int = 20) -> Dict:
#         self.create_qubo()
#         state = np.ones(self.n) * 0.5
#         self.convergence_history = []

#         def qaoa_energy(params):
#             beta, gamma = params
#             current_state = state.copy()
#             for _ in range(p):
#                 current_state = self.qaoa_iteration(current_state, beta, gamma)
#             measured = (current_state > 0.5).astype(int)
#             return self.evaluate_energy(measured)

#         initial_guess = [np.pi/4, np.pi/2]
#         result = minimize(qaoa_energy, initial_guess, method='COBYLA', options={'maxiter': iterations})
#         beta_opt, gamma_opt = result.x

#         final_state = state.copy()
#         for _ in range(p):
#             final_state = self.qaoa_iteration(final_state, beta_opt, gamma_opt)
#         measured = (final_state > 0.5).astype(int)
#         self.best_solution = measured
#         self.best_energy = self.evaluate_energy(measured)

#         self.convergence_history.append({'iteration': 1, 'energy': self.best_energy, 'beta': beta_opt, 'gamma': gamma_opt})
#         return self.calculate_results()

# # ================================
# # HELPER FUNCTIONS
# # ================================
# def print_results(results: Dict, title="QAOA Results"):
#     print("\n" + "="*50)
#     print(title)
#     print("="*50)
#     print(f"Energy: {results['energy']:.2f}")
#     print(f"Water Allocated: {results['total_allocated']} / {results['water_available']}")
#     print(f"Total Value: ${results['total_value']:.2f}")
#     print(f"Constraint Satisfied: {results['constraint_satisfied']}")
#     print(f"Binary Solution: {results['solution']}")
#     print("Allocations per farm:")
#     for alloc in results['allocations']:
#         status = "YES" if alloc['allocated'] else "NO"
#         print(f"  {alloc['farm']}: Allocated={status}, Water={alloc['water']}, Value={alloc['value']:.2f}")
#     print("="*50)

# def plot_convergence(hist1, hist2):
#     plt.figure(figsize=(10,5))
#     plt.plot([h['iteration'] for h in hist1], [h['energy'] for h in hist1], 'r-o', label='Original QAOA')
#     plt.plot([h['iteration'] for h in hist2], [h['energy'] for h in hist2], 'g-o', label='Improved QAOA')
#     plt.xlabel("Iteration")
#     plt.ylabel("QUBO Energy")
#     plt.title("QAOA Convergence Comparison")
#     plt.legend()
#     plt.grid(True)
#     plt.show()

# def plot_allocation_comparison(results_orig, results_impr):
#     farms = [a['farm'] for a in results_orig['allocations']]
#     water_orig = [a['water'] for a in results_orig['allocations']]
#     water_impr = [a['water'] for a in results_impr['allocations']]

#     x = np.arange(len(farms))
#     width = 0.35

#     plt.figure(figsize=(10,6))
#     plt.bar(x - width/2, water_orig, width, color='red', alpha=0.7, label='Original QAOA')
#     plt.bar(x + width/2, water_impr, width, color='green', alpha=0.7, label='Improved QAOA')

#     plt.xticks(x, farms)
#     plt.ylabel("Water Allocated (units)")
#     plt.title("Water Allocation: Original vs Improved QAOA")
#     plt.legend()
#     plt.grid(axis='y', alpha=0.3)
#     plt.show()

# # ================================
# # MAIN EXECUTION
# # ================================
# if __name__ == "__main__":
#     # Reproducible random
#     random.seed(42)
#     np.random.seed(42)

#     # Define farms
#     farms = [
#         Farm("Farm A", water_need=random.randint(15, 40), value_per_unit=round(random.uniform(2.5,4.5),1)),
#         Farm("Farm B", water_need=random.randint(15,
