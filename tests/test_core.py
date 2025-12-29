
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import unittest
import numpy as np
from teknofest_5g.algorithms import calculate_distance_rssi, trilateration

class TestCoreAlgorithms(unittest.TestCase):
    
    def test_calculate_distance_rssi(self):
        # FSPL formülü testi: RSSI = TxPower - 10 * n * log10(d)
        # d=10, n=2, Tx=30 => RSSI = 30 - 20 * 1 = 10
        rssi = 10
        tx_power = 30
        n = 2
        expected_distance = 10.0
        
        dist = calculate_distance_rssi(rssi, tx_power, n)
        self.assertAlmostEqual(dist, expected_distance, places=5)
        
    def test_trilateration_perfect(self):
        # Mükemmel koşullar altında test (gürültüsüz)
        # (0,0), (10,0), (0,10) istasyonları
        # Kullanıcı (3,4) noktasında olsun. 3-4-5 üçgeni.
        
        stations = [(0,0), (10,0), (0,10)]
        # d1 = sqrt(3^2 + 4^2) = 5
        # d2 = sqrt((3-10)^2 + 4^2) = sqrt(49+16) = sqrt(65) approx 8.062
        # d3 = sqrt(3^2 + (4-10)^2) = sqrt(9+36) = sqrt(45) approx 6.708
        
        true_pos = np.array([3.0, 4.0])
        distances = [np.linalg.norm(np.array(p) - true_pos) for p in stations]
        
        est_pos = trilateration(stations, distances)
        
        np.testing.assert_array_almost_equal(est_pos, true_pos, decimal=5)

if __name__ == '__main__':
    unittest.main()
