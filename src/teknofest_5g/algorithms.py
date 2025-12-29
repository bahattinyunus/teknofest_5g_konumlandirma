import numpy as np
from scipy.optimize import least_squares
from typing import List, Tuple, Union

def calculate_distance_rssi(rssi: float, tx_power: float, path_loss_exponent: float = 2.0) -> float:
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
    
    if path_loss_exponent <= 0:
        raise ValueError("Path loss exponent must be positive.")
        
    exponent = (tx_power - rssi) / (10 * path_loss_exponent)
    return 10 ** exponent

def trilateration(positions: List[Tuple[float, float]], distances: List[float]) -> np.ndarray:
    """
    Time of Arrival (ToA) veya RSSI tabanlı mesafe verilerini kullanarak trilateralizasyon yapar.
    
    Args:
        positions (list): Baz istasyonlarının koordinatları [(x1, y1), (x2, y2), ...].
        distances (list): Kullanıcının her bir baz istasyonuna olan uzaklığı [d1, d2, ...].
        
    Returns:
        np.ndarray: Tahmini (x, y) konumu.
        
    Raises:
        ValueError: Girdi boyutları uyuşmazsa veya yetersiz veri varsa.
    """
    positions_arr = np.array(positions)
    distances_arr = np.array(distances)
    
    if len(positions_arr) != len(distances_arr):
        raise ValueError("Positions and distances must have the same length.")
    
    if len(positions_arr) < 3:
        # 3'ten az istasyon varsa tam çözüm zor olabilir ama yine de deneyebiliriz (veya hata fırlatabiliriz)
        # Şimdilik uyarı niteliğinde devam ediyoruz.
        pass

    def residuals(x, positions, distances):
        return np.linalg.norm(positions - x, axis=1) - distances
    
    # Başlangıç tahmini olarak istasyonların ortalamasını al
    if len(positions_arr) > 0:
        initial_guess = np.mean(positions_arr, axis=0)
    else:
        return np.array([0.0, 0.0])
    
    try:
        result = least_squares(residuals, initial_guess, args=(positions_arr, distances_arr))
        return result.x
    except Exception as e:
        print(f"Trilateration optimization failed: {e}")
        return initial_guess

def triangulation_aoa(positions: List[Tuple[float, float]], angles: List[float]) -> np.ndarray:
    """
    Angle of Arrival (AoA) verilerini kullanarak üçgenleştirme yapar.
    
    Args:
        positions (list): Baz istasyonlarının koordinatları [(x1, y1), ...].
        angles (list): Kullanıcıdan gelen sinyalin baz istasyonuna geliş açısı (derece) [theta1, ...].
                       Açı, x-ekseni ile yapılan pozitif yönlü açıdır.
        
    Returns:
        np.ndarray: Tahmini (x, y) konumu.
    """
    if len(positions) != len(angles):
         raise ValueError("Positions and angles must have the same length.")

    # Doğrusal denklem sistemi: y - y_i = tan(theta_i) * (x - x_i)
    # tan(theta_i) * x - y = tan(theta_i) * x_i - y_i
    # Ax = b formatında çözelim.
    
    A = []
    b = []
    
    for (x_i, y_i), theta in zip(positions, angles):
        rad = np.radians(theta)
        
        # dikey (90 derece) durum kontrolü gerekebilir, basitlik için cos-sin formülasyonu:
        # sin(theta)*x - cos(theta)*y = x_i*sin(theta) - y_i*cos(theta)
        s = np.sin(rad)
        c = np.cos(rad)
        
        A.append([s, -c])
        b.append(x_i * s - y_i * c)
        
    A_arr = np.array(A)
    b_arr = np.array(b)
    
    # En küçük kareler yöntemi ile çözüm
    x, residuals, rank, s = np.linalg.lstsq(A_arr, b_arr, rcond=None)
    return x
