import numpy as np
from typing import List, Dict, Any

class BaseStation:
    """Baz istasyonu nesnesini temsil eder."""
    def __init__(self, id: int, x: float, y: float, tx_power: float = 30.0):
        """
        Args:
            id (int): İstasyon kimliği.
            x (float): X koordinatı.
            y (float): Y koordinatı.
            tx_power (float): İletim gücü (dBm). Varsayılan 30.
        """
        self.id = id
        self.position = np.array([x, y])
        self.tx_power = tx_power 

class UserEquipment:
    """Kullanıcı ekipmanını (UE) temsil eder."""
    def __init__(self, id: int, x: float, y: float):
        """
        Args:
            id (int): Kullanıcı kimliği.
            x (float): X koordinatı.
            y (float): Y koordinatı.
        """
        self.id = id
        self.true_position = np.array([x, y])
        
    def move(self, dx: float, dy: float):
        """Kullanıcıyı hareket ettirir."""
        self.true_position += np.array([dx, dy])

class Channel:
    """Kablosuz kanalı ve ölçüm hatalarını simüle eder."""
    def __init__(self, path_loss_exponent: float = 2.0, noise_std: float = 0.5):
        """
        Args:
            path_loss_exponent (float): Yol kaybı üssü (n).
            noise_std (float): Gölgeleme (Shadowing) standart sapması (dB).
        """
        self.n = path_loss_exponent
        self.noise_std = noise_std
        
    def get_true_distance(self, p1: np.ndarray, p2: np.ndarray) -> float:
        """İki nokta arasındaki Öklid mesafesini hesaplar."""
        return np.linalg.norm(p1 - p2)
    
    def get_received_signal(self, bs: BaseStation, ue: UserEquipment) -> float:
        """
        Simüle edilmiş RSSI değeri ve gürültülü mesafe döndürür.
        
        Log-Normal Shadowing modeli kullanılır.
        """
        d = self.get_true_distance(bs.position, ue.true_position)
        if d <= 0: d = 0.1 # Sıfıra bölme hatasını önle
        
        # RSSI = TxPower - 10 * n * log10(d) + ProcessNoise
        rssi = bs.tx_power - 10 * self.n * np.log10(d)
        
        # Gürültü ekle (Shadowing)
        rssi_noisy = rssi + np.random.normal(0, self.noise_std)
        
        return rssi_noisy
    
    def get_true_angle(self, bs: BaseStation, ue: UserEquipment) -> float:
        """
        Gerçek geliş açısını (AoA) hesaplar.
        
        Returns:
            float: Derece cinsinden açı.
        """
        delta = ue.true_position - bs.position
        angle = np.degrees(np.arctan2(delta[1], delta[0]))
        return angle
        
    def get_measurements(self, base_stations: List[BaseStation], ue: UserEquipment) -> List[Dict[str, Any]]:
        """
        Verilen baz istasyonlarından ve kullanıcıdan ölçümleri (RSSI, AoA) toplar.
        """
        measurements = []
        for bs in base_stations:
            rssi = self.get_received_signal(bs, ue)
            angle = self.get_true_angle(bs, ue) + np.random.normal(0, 2) # 2 derece hata payı
            measurements.append({
                'bs_id': bs.id,
                'bs_pos': bs.position,
                'rssi': rssi,
                'angle': angle
            })
        return measurements
