import matplotlib.pyplot as plt
import numpy as np

def plot_scenario(base_stations, true_ue_pos, estimated_ue_pos=None, title="5G Konumlandırma Senaryosu"):
    plt.figure(figsize=(10, 8))
    
    # Baz istasyonlarını çiz
    bs_x = [bs.position[0] for bs in base_stations]
    bs_y = [bs.position[1] for bs in base_stations]
    plt.scatter(bs_x, bs_y, c='red', marker='^', s=100, label='Baz İstasyonu (gNodeB)')
    
    for bs in base_stations:
        plt.text(bs.position[0], bs.position[1]+2, f"BS-{bs.id}", ha='center')

    # Gerçek kullanıcı konumu
    plt.scatter(true_ue_pos[0], true_ue_pos[1], c='blue', marker='o', s=80, label='Gerçek Konum (UE)')
    
    # Tahmini konum
    if estimated_ue_pos is not None:
        plt.scatter(estimated_ue_pos[0], estimated_ue_pos[1], c='green', marker='x', s=120, linewidths=2, label='Tahmini Konum')
        
        # Hata çizgisi
        plt.plot([true_ue_pos[0], estimated_ue_pos[0]], [true_ue_pos[1], estimated_ue_pos[1]], 'k--', alpha=0.5, label='Hata')
        
        error = np.linalg.norm(true_ue_pos - estimated_ue_pos)
        plt.title(f"{title}\nKonumlandırma Hatası: {error:.2f}m")
    else:
        plt.title(title)
        
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.xlabel("X Koordinatı (m)")
    plt.ylabel("Y Koordinatı (m)")
    plt.axis('equal')
    plt.show()
