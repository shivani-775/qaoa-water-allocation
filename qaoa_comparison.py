# -*- coding: utf-8 -*-
"""
QAOA vs Quantum Annealing vs Quantum ML
Water Resource Allocation using QUBO formulation
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict


# ==============================================================
# FARM MODEL
# ==============================================================

class Farm:
    """Represents a farm with water needs and economic value."""
    def __init__(self, name: str, water_need: int, value_per_unit: float):
        self.name = name
        self.water_need = water_need
        self.value_per_unit = value_per_unit
        self.total_value = water_need * value_per_unit

    def __repr__(self):
        return f"{self.name}(need={self.water_need}, value/unit={self.value_per_unit})"


# ==============================================================
# QAOA IMPLEMENTATION
# ==============================================================

class WaterAllocationQAOA:
    """QAOA-based water resource allocation optimizer."""

    def __init__(self, farms: List[Farm], total_water: int, penalty: float = 50.0):
        self.farms = farms
        self.total_water = total_water
        self.penalty = penalty
        self.n = len(farms)
        self.qubo_matrix = None
        self.best_solution = None
        self.best_energy = float('inf')
        self.convergence_history = []

    def create_qubo(self) -> np.ndarray:
        """Create QUBO matrix for water allocation problem."""
        Q = np.zeros((self.n, self.n))

        # Objective: maximize total value (minimize -value)
        for i in range(self.n):
            Q[i][i] = -self.farms[i].total_value

        # Constraint penalty
        for i in range(self.n):
            Q[i][i] += self.penalty * (self.farms[i].water_need ** 2)
            Q[i][i] -= 2 * self.penalty * self.farms[i].water_need * self.total_water
            for j in range(i + 1, self.n):
                coupling = 2 * self.penalty * self.farms[i].water_need * self.farms[j].water_need
                Q[i][j] += coupling
                Q[j][i] += coupling

        self.qubo_matrix = Q
        return Q

    def evaluate_energy(self, x: np.ndarray) -> float:
        return float(x.T @ self.qubo_matrix @ x)

    def qaoa_iteration(self, state: np.ndarray, beta: float, gamma: float) -> np.ndarray:
        """One QAOA layer simulation."""
        new_state = state.copy()
        for i in range(self.n):
            phase = sum(self.qubo_matrix[i][j] * state[j] for j in range(self.n))
            new_state[i] = state[i] * np.cos(gamma * phase) + (1 - state[i]) * np.sin(gamma * phase)
        for i in range(self.n):
            old_val = new_state[i]
            new_state[i] = old_val * np.cos(beta) + (1 - old_val) * np.sin(beta)
        return new_state

    def optimize(self, p: int = 2, iterations: int = 20) -> Dict:
        """Run QAOA optimization loop."""
        self.create_qubo()
        state = np.ones(self.n) * 0.5
        self.convergence_history = []

        for iter in range(iterations):
            beta = (np.pi / 4) * (1 - iter / iterations)
            gamma = (np.pi / 2) * (iter / iterations)

            current_state = state.copy()
            for _ in range(p):
                current_state = self.qaoa_iteration(current_state, beta, gamma)

            measured = (current_state > 0.5).astype(int)
            energy = self.evaluate_energy(measured)
            self.convergence_history.append({'iteration': iter + 1, 'energy': energy})

            if energy < self.best_energy:
                self.best_energy = energy
                self.best_solution = measured.copy()

        return self.calculate_results()

    def calculate_results(self) -> Dict:
        allocations = []
        total_allocated = 0
        total_value = 0

        for i, farm in enumerate(self.farms):
            allocated = bool(self.best_solution[i])
            water = farm.water_need if allocated else 0
            value = farm.total_value if allocated else 0
            allocations.append({'farm': farm.name, 'allocated': allocated, 'water': water, 'value': value})
            total_allocated += water
            total_value += value

        return {
            'solution': self.best_solution,
            'energy': self.best_energy,
            'allocations': allocations,
            'total_allocated': total_allocated,
            'total_value': total_value,
            'water_available': self.total_water
        }


# ==============================================================
# SIMULATED QUANTUM ANNEALING
# ==============================================================

class QuantumAnnealingSimulator:
    """Simulated Quantum Annealing for same QUBO problem."""
    def __init__(self, qubo, iterations=100, temp_start=10, temp_end=0.1):
        self.qubo = qubo
        self.iterations = iterations
        self.temp_start = temp_start
        self.temp_end = temp_end

    def optimize(self):
        n = self.qubo.shape[0]
        x = np.random.randint(0, 2, size=n)
        best_x = x.copy()
        best_energy = float(x.T @ self.qubo @ x)
        energies = [best_energy]

        for t in range(self.iterations):
            T = self.temp_start * ((self.temp_end / self.temp_start) ** (t / self.iterations))
            i = np.random.randint(0, n)
            new_x = x.copy()
            new_x[i] = 1 - new_x[i]
            e_old = float(x.T @ self.qubo @ x)
            e_new = float(new_x.T @ self.qubo @ new_x)
            delta_e = e_new - e_old

            if delta_e < 0 or np.random.rand() < np.exp(-delta_e / T):
                x = new_x.copy()

            e_curr = float(x.T @ self.qubo @ x)
            energies.append(e_curr)

            if e_curr < best_energy:
                best_energy = e_curr
                best_x = x.copy()

        return best_x, best_energy, energies


# ==============================================================
# SIMULATED QUANTUM MACHINE LEARNING
# ==============================================================

class QuantumMachineLearningSimulator:
    """Simulated Quantum ML optimizer using gradient-like updates."""
    def __init__(self, qubo, learning_rate=0.01, iterations=100):
        self.qubo = qubo
        self.learning_rate = learning_rate
        self.iterations = iterations

    def optimize(self):
        n = self.qubo.shape[0]
        weights = np.random.rand(n)
        energies = []

        for _ in range(self.iterations):
            probs = 1 / (1 + np.exp(-weights))
            x = (probs > 0.5).astype(int)
            energy = float(x.T @ self.qubo @ x)
            energies.append(energy)
            grad = self.qubo @ x
            weights -= self.learning_rate * grad

        best_x = (weights > 0.5).astype(int)
        best_energy = float(best_x.T @ self.qubo @ best_x)
        return best_x, best_energy, energies


# ==============================================================
# MAIN COMPARISON
# ==============================================================

if __name__ == "__main__":
    # Create sample farms
    farms = [
        Farm("Farm A", random.randint(15, 40), round(random.uniform(2.5, 4.5), 1)),
        Farm("Farm B", random.randint(15, 40), round(random.uniform(2.5, 4.5), 1)),
        Farm("Farm C", random.randint(15, 40), round(random.uniform(2.5, 4.5), 1)),
        Farm("Farm D", random.randint(15, 40), round(random.uniform(2.5, 4.5), 1)),
    ]

    total_water = 75
    penalty = 50.0

    print("="*60)
    print("QAOA WATER ALLOCATION OPTIMIZATION")
    print("="*60)
    for f in farms:
        print(f"  {f.name}: Need={f.water_need}, Value/unit={f.value_per_unit}, Total={f.total_value:.2f}")
    print(f"Total Water Available: {total_water}\n")

    # --- Run QAOA ---
    qaoa = WaterAllocationQAOA(farms, total_water, penalty)
    results_qaoa = qaoa.optimize(p=2, iterations=20)
    qubo = qaoa.qubo_matrix

    # --- Quantum Annealing ---
    qa = QuantumAnnealingSimulator(qubo, iterations=50)
    qa_sol, qa_energy, qa_conv = qa.optimize()

    # --- Quantum Machine Learning ---
    qml = QuantumMachineLearningSimulator(qubo, iterations=50)
    qml_sol, qml_energy, qml_conv = qml.optimize()

    # --- QAOA Energy history ---
    qaoa_conv = [h['energy'] for h in qaoa.convergence_history]

    # ==============================================================
    # PRINT RESULTS
    # ==============================================================

    print("\nFinal Energies:")
    print(f"QAOA Energy: {results_qaoa['energy']:.2f}")
    print(f"Quantum Annealing Energy: {qa_energy:.2f}")
    print(f"Quantum ML Energy: {qml_energy:.2f}")

    print("\nTotal Value Achieved:")
    print(f"QAOA: {results_qaoa['total_value']:.2f}")
    print(f"Quantum Annealing (approx): {-qa_energy/penalty:.2f}")
    print(f"Quantum ML (approx): {-qml_energy/penalty:.2f}")

    # ==============================================================
    # PLOTS
    # ==============================================================

    # 1. Energy convergence
    plt.figure(figsize=(10,6))
    plt.plot(qaoa_conv, 'b-o', label='QAOA')
    plt.plot(qa_conv, 'r--', label='Quantum Annealing')
    plt.plot(qml_conv, 'g-.', label='Quantum ML')
    plt.xlabel("Iteration")
    plt.ylabel("Energy (Lower = Better)")
    plt.title("Energy Convergence Comparison", fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    # 2. Final energy bar chart
    algorithms = ['QAOA', 'Quantum Annealing', 'Quantum ML']
    energies = [results_qaoa['energy'], qa_energy, qml_energy]
    plt.figure(figsize=(8,6))
    plt.bar(algorithms, energies, color=['blue', 'red', 'green'], alpha=0.7)
    plt.ylabel("Final Energy (Lower = Better)")
    plt.title("Algorithm Performance Comparison", fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

    # 3. Total value comparison
    total_values = [
        results_qaoa['total_value'],
        -qa_energy / penalty,
        -qml_energy / penalty
    ]
    plt.figure(figsize=(8,6))
    plt.bar(algorithms, total_values, color=['blue', 'red', 'green'], alpha=0.7)
    plt.ylabel("Approx. Total Value (Higher = Better)")
    plt.title("Total Value Achieved by Each Algorithm", fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
