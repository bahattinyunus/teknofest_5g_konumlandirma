import sys
import os

# Src klasörünü path'e ekle
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from teknofest_5g.simulation import BaseStation, UserEquipment, Channel
from teknofest_5g.algorithms import calculate_distance_rssi, trilateration
from teknofest_5g.visualization import plot_scenario
import numpy as np

def main():
    print("5G Konumlandırma Simülasyonu Başlatılıyor...")
    
    # 1. Ortam Kurulumu
    # Baz istasyonlarını yerleştir (örneğin bir kare şeklinde)
    base_stations = [
        BaseStation(id=1, x=0, y=0, tx_power=40),
        BaseStation(id=2, x=100, y=0, tx_power=40),
        BaseStation(id=3, x=100, y=100, tx_power=40),
        BaseStation(id=4, x=0, y=100, tx_power=40)
    ]
    
    # Kullanıcıyı rastgele yerleştir
    true_x, true_y = np.random.uniform(20, 80), np.random.uniform(20, 80)
    ue = UserEquipment(id=1, x=true_x, y=true_y)
    
    channel = Channel(path_loss_exponent=2.5, noise_std=1.0)
    
    print(f"Gerçek Konum: ({ue.true_position[0]:.2f}, {ue.true_position[1]:.2f})")
    
    # 2. Ölçüm Alma
    measurements = channel.get_measurements(base_stations, ue)
    
    bs_positions = []
    estimated_distances = []
    
    print("\nÖlçümler:")
    for m in measurements:
        dist = calculate_distance_rssi(m['rssi'], tx_power=40, path_loss_exponent=2.5)
        print(f"BS-{m['bs_id']} -> RSSI: {m['rssi']:.2f} dBm, Tahmini Mesafe: {dist:.2f} m")
        
        bs_positions.append(m['bs_pos'])
        estimated_distances.append(dist)
        
    # 3. Konum Kestirimi (Trilaterasyon)
    estimated_pos = trilateration(bs_positions, estimated_distances)
    print(f"\nKestirilen Konum: ({estimated_pos[0]:.2f}, {estimated_pos[1]:.2f})")
    
    error = np.linalg.norm(ue.true_position - estimated_pos)
    print(f"Hata: {error:.2f} metre")
    
    # 4. Görselleştirme
    plot_scenario(base_stations, ue.true_position, estimated_pos, title="RSS Tabanlı Konumlandırma")

if __name__ == "__main__":
    main()
