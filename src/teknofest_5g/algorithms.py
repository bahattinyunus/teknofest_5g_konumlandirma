import numpy as np
from scipy.optimize import least_squares

def calculate_distance_rssi(rssi, tx_power, path_loss_exponent=2.0):
    """
    RSSI değerine göre mesafe tahmini yapar (Log-Normal Shadowing Model).
    
    Args:
        rssi (float): Alınan sinyal gücü (dBm).
        tx_power (float): İletim gücü (dBm).
        path_loss_exponent (float): Ortam yol kaybı üssü (örn: serbest uzay için 2).
        
    Returns:
        float: Tahmini mesafe (metre).
    """
    # FSPL (Free Space Path Loss) basitleştirilmiş formülü
    # RSSI = TxPower - 10 * n * log10(d)
    # (TxPower - RSSI) / (10 * n) = log10(d)
    # d = 10 ^ ((TxPower - RSSI) / (10 * n))
    
    exponent = (tx_power - rssi) / (10 * path_loss_exponent)
    return 10 ** exponent

def trilateration(positions, distances):
    """
    Time of Arrival (ToA) veya RSSI tabanlı mesafe verilerini kullanarak trilateralizasyon yapar.
    
    Args:
        positions (list): Baz istasyonlarının koordinatları [(x1, y1), (x2, y2), ...].
        distances (list): Kullanıcının her bir baz istasyonuna olan uzaklığı [d1, d2, ...].
        
    Returns:
        np.array: Tahmini (x, y) konumu.
    """
    positions = np.array(positions)
    distances = np.array(distances)
    
    def residuals(x, positions, distances):
        return np.linalg.norm(positions - x, axis=1) - distances
    
    # Başlangıç tahmini olarak istasyonların ortalamasını al
    initial_guess = np.mean(positions, axis=0)
    
    result = least_squares(residuals, initial_guess, args=(positions, distances))
    return result.x

def triangulation_aoa(positions, angles):
    """
    Angle of Arrival (AoA) verilerini kullanarak üçgenleştirme yapar.
    
    Args:
        positions (list): Baz istasyonlarının koordinatları [(x1, y1), ...].
        angles (list): Kullanıcıdan gelen sinyalin baz istasyonuna geliş açısı (derece) [theta1, ...].
                       Açı, x-ekseni ile yapılan pozitif yönlü açıdır.
        
    Returns:
        np.array: Tahmini (x, y) konumu.
    """
    # Doğrusal denklem sistemi: y - y_i = tan(theta_i) * (x - x_i)
    # tan(theta_i) * x - y = tan(theta_i) * x_i - y_i
    # Ax = b formatında çözelim.
    
    A = []
    b = []
    
    for (x_i, y_i), theta in zip(positions, angles):
        rad = np.radians(theta)
        m = np.tan(rad)
        
        # dikey (90 derece) durum kontrolü gerekebilir, basitlik için ihmal ediyoruz
        # ya da cos-sin formülasyonu kullanılabilir: sin(theta)*x - cos(theta)*y = ...
        
        # Kullanılan formül: sin(theta)*x - cos(theta)*y = x_i*sin(theta) - y_i*cos(theta)
        s = np.sin(rad)
        c = np.cos(rad)
        
        A.append([s, -c])
        b.append(x_i * s - y_i * c)
        
    A = np.array(A)
    b = np.array(b)
    
    # En küçük kareler yöntemi ile çözüm
    x, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
    return x
