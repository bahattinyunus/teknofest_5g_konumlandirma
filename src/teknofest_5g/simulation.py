import numpy as np

class BaseStation:
    def __init__(self, id, x, y, tx_power=30):
        self.id = id
        self.position = np.array([x, y])
        self.tx_power = tx_power # dBm

class UserEquipment:
    def __init__(self, id, x, y):
        self.id = id
        self.true_position = np.array([x, y])
        
    def move(self, dx, dy):
        self.true_position += np.array([dx, dy])

class Channel:
    def __init__(self, path_loss_exponent=2.0, noise_std=0.5):
        self.n = path_loss_exponent
        self.noise_std = noise_std
        
    def get_true_distance(self, p1, p2):
        return np.linalg.norm(p1 - p2)
    
    def get_received_signal(self, bs, ue):
        """
        Simüle edilmiş RSSI değeri ve gürültülü mesafe döndürür.
        """
        d = self.get_true_distance(bs.position, ue.true_position)
        if d == 0: d = 0.1 # Sıfıra bölme hatasını önle
        
        # RSSI = TxPower - 10 * n * log10(d) + ProcessNoise
        rssi = bs.tx_power - 10 * self.n * np.log10(d)
        
        # Gürültü ekle (Shadowing)
        rssi_noisy = rssi + np.random.normal(0, self.noise_std)
        
        return rssi_noisy
    
    def get_true_angle(self, bs, ue):
        """
        Gerçek geliş açısını (AoA) hesaplar.
        """
        delta = ue.true_position - bs.position
        angle = np.degrees(np.arctan2(delta[1], delta[0]))
        return angle
        
    def get_measurements(self, base_stations, ue):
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
