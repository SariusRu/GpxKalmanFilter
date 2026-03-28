import numpy as np

class KalmanCV:
    def __init__(self, dt):
        self.dt = dt
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1]
        ], dtype=float)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)
        self.Q = np.eye(4) * 0.01   # process noise
        self.R = np.eye(2) * 5.0    # measurement noise
        self.P = np.eye(4) * 500.0  # initial covariance
        self.x = np.zeros((4, 1), dtype=float)

    def update(self, z):
        z = np.array(z, dtype=float).reshape(2, 1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x