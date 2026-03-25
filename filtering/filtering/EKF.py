import numpy as np
from .AbstractKF import AbstractKF


class EKF(AbstractKF):
    """
    Extended Kalman filter
    """
    def __init__(self,
                 x_init: np.ndarray,
                 P_init: np.ndarray,
                 Q: np.ndarray,
                 R: np.ndarray,
                 f: callable,
                 F: callable,
                 h: callable,
                 H: callable,
                 L: callable = None,
                 M: callable = None,
                 n_u: int = None):
        """Initialize the EKF for a nonlinear state-space model:

        * system equation:
            x_k = f(x_{k-1}, u_{k-1}, w_{k-1})
        * measurement equation:
            y_k = h(x_k, v_k)

        Args:
            x_init (np.ndarray): initial state vector
            P_init (np.ndarray): initial state covariance matrix
            Q (np.ndarray): state noise covariance matrix
            R (np.ndarray): measurement noise covariance matrix
            f (callable): state transition function
            F (callable): jacobian of f with respect to x
            h (callable): measurement function
            H (callable): jacobian of h with respect to x
            L (callable): jacobian of f with respect to w. Defaults to I.
            M (callable): jacobian of h with respect to v. Defaults to I.
            n_u (int): size of control input vector. Defaults to n_x.
        """
        super().__init__(x_init, P_init, Q, R)
        self._validate_dimensions(x_init, P_init, Q, R)

        # set model parameters
        self.f: callable = f
        self.F: np.ndarray = F
        self.L: np.ndarray = lambda _, __: np.eye(self.n_x) if L is None else L
        self.h: callable = h
        self.H: np.ndarray = H
        self.M: np.ndarray = lambda _: np.eye(self.n_y) if M is None else M
        self.n_w: int = self.Q.shape[0]
        self.n_v: int = self.R.shape[0]
        self.n_y: int = self.H(x_init).shape[0]
        self.n_u: int = n_u if n_u is not None else self.n_x
        self.y_plus: np.ndarray = np.array([h(x_init)])

    def _time_update(self, u_k: np.ndarray = None):
        if u_k is None:
            u_k = np.zeros(self.n_u)
        self._validate_vector(u_k, 'u_k', self.n_u)

        F = self.F(self.x_plus[-1], u_k)
        L = self.L(self.x_plus[-1], u_k)
        self._validate_shape(F, 'F', (self.n_x, self.n_x))
        self._validate_shape(L, 'L', (self.n_x, self.n_w))

        # evaluate the a priori state estimate
        x_minus_k = self.f(self.x_plus[-1], u_k)
        self.x_minus = self._append(self.x_minus, x_minus_k)

        # evaluate the a priori covariance
        P_minus_k = F @ self.P_plus[-1] @ F.T + L @ self.Q @ L.T
        self.P_minus = self._append(self.P_minus, P_minus_k)

    def _measurement_update(self, y_k: np.ndarray = None):
        if y_k is None:
            self.x_plus = self._append(self.x_plus, self.x_minus[-1])
            self.P_plus = self._append(self.P_plus, self.P_minus[-1])
            self.y_plus = self._append(self.y_plus, self.h(self.x_minus[-1]))

        self._validate_vector(y_k, 'y_k', self.n_y)

        H = self.H(self.x_minus[-1])
        M = self.M(self.x_minus[-1])
        self._validate_shape(H, 'H', (self.n_y, self.n_x))
        self._validate_shape(M, 'M', (self.n_y, self.n_v))

        # evaluate the cross-covariance matrix
        P_xy_k = self.P_minus[-1] @ H.T

        # evaluate the innovation covariance matrix
        P_y_k = H @ self.P_minus[-1] @ H.T + M @ self.R @ M.T

        # evaluate the Kalman gain
        K_k = P_xy_k @ np.linalg.inv(P_y_k)

        # evaluate the measurement estimate
        y_minus_k = self.h(self.x_minus[-1])

        # evaluate the innovation
        innovation = y_k - y_minus_k

        # evaluate the a posteriori state estimate
        x_plus_k = self.x_minus[-1] + K_k @ innovation
        self.x_plus = self._append(self.x_plus, x_plus_k)

        # evaluate the a posteriori covariance
        P_plus_k = self.P_minus[-1] - K_k @ P_y_k @ K_k.T
        self.P_plus = self._append(self.P_plus, P_plus_k)

        # evaluate the output estimate
        y_plus_k = self.h(x_plus_k)
        self.y_plus = self._append(self.y_plus, y_plus_k)
