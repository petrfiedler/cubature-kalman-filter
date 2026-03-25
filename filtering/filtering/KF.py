import numpy as np
from .AbstractKF import AbstractKF


class KF(AbstractKF):
    """
    Kalman filter
    """
    def __init__(self,
                 x_init: np.ndarray,
                 P_init: np.ndarray,
                 Q: np.ndarray,
                 R: np.ndarray,
                 F: np.ndarray,
                 H: np.ndarray,
                 G: np.ndarray = None):
        """Initialize the Kalman filter for a linear state-space model:

        * system equation:
            x_k = F x_{k-1} + G u_{k-1} + w_{k-1}
        * measurement equation:
            y_k = H x_k + v_k

        Args:
            x_init (np.ndarray): initial state vector
            P_init (np.ndarray): initial state covariance matrix
            Q (np.ndarray): state noise covariance matrix
            R (np.ndarray): measurement noise covariance matrix
            F (np.ndarray): system matrix
            H (np.ndarray): output matrix
            G (np.ndarray, optional): input matrix. Defaults to I.
        """
        super().__init__(x_init, P_init, Q, R)

        # set model parameters
        self.F: np.ndarray = F
        self.G: np.ndarray = np.eye(self.n_x) if G is None else G
        self.n_u: int = self.G.shape[1]
        self.H: np.ndarray = H
        self.y_plus = np.array([H @ x_init])

        self._validate_dimensions(x_init, P_init, Q, R, F, G, H)

    def _time_update(self, u_k: np.ndarray = None):
        if u_k is None:
            u_k = np.zeros(self.n_u)
        self._validate_vector(u_k, 'u_k', self.n_u)

        # evaluate the a priori state estimate
        x_minus_k = self.F @ self.x_plus[-1] + self.G @ u_k
        self.x_minus = self._append(self.x_minus, x_minus_k)

        # evaluate the a priori covariance
        P_minus_k = self.F @ self.P_plus[-1] @ self.F.T + self.Q
        self.P_minus = self._append(self.P_minus, P_minus_k)

    def _measurement_update(self, y_k: np.ndarray = None):
        if y_k is None:
            self.x_plus = self._append(self.x_plus, self.x_minus[-1])
            self.P_plus = self._append(self.P_plus, self.P_minus[-1])
            self.y_plus = self._append(self.y_plus, self.H @ self.x_minus[-1])

        self._validate_vector(y_k, 'y_k', self.n_y)

        # evaluate the cross-covariance matrix
        P_xy_k = self.P_minus[-1] @ self.H.T

        # evaluate the innovation covariance matrix
        P_y_k = self.H @ self.P_minus[-1] @ self.H.T + self.R

        # evaluate the Kalman gain
        K_k = P_xy_k @ np.linalg.inv(P_y_k)

        # evaluate the measurement estimate
        y_minus_k = self.H @ self.x_minus[-1]

        # evaluate the innovation
        innovation = y_k - y_minus_k

        # evaluate the a posteriori state estimate
        x_plus_k = self.x_minus[-1] + K_k @ innovation
        self.x_plus = self._append(self.x_plus, x_plus_k)

        # evaluate the a posteriori covariance
        P_plus_k = self.P_minus[-1] - K_k @ P_y_k @ K_k.T
        self.P_plus = self._append(self.P_plus, P_plus_k)

        # evaluate the output estimate
        y_plus_k = self.H @ x_plus_k
        self.y_plus = self._append(self.y_plus, y_plus_k)

    def _validate_dimensions(self,
                             x_init: np.ndarray,
                             P_init: np.ndarray,
                             Q: np.ndarray,
                             R: np.ndarray,
                             F: np.ndarray,
                             G: np.ndarray,
                             H: np.ndarray):
        """Validate the dimensions of the input ndarrays

        Args:
            x_init (np.ndarray): initial state vector
            P_init (np.ndarray): initial state covariance matrix
            Q (np.ndarray): state noise covariance matrix
            R (np.ndarray): measurement noise covariance matrix
            F (np.ndarray): system matrix
            G (np.ndarray): input matrix
            H (np.ndarray): measurement matrix
        """
        super()._validate_dimensions(x_init, P_init, Q, R)

        self._validate_shape(F, 'F', (self.n_x, self.n_x))
        self._validate_shape(H, 'H', (self.n_y, self.n_x))
        if G is not None:
            self._validate_shape(G, 'G', (self.n_x, self.n_u))
