import numpy as np
from .AbstractKF import AbstractKF
from numpy.linalg import LinAlgError


class UKF(AbstractKF):
    """
    Unscented Kalman filter
    """
    def __init__(self,
                 x_init: np.ndarray,
                 P_init: np.ndarray,
                 Q: np.ndarray,
                 R: np.ndarray,
                 f: callable,
                 h: callable,
                 kappa: int = None,
                 n_u: int = None,
                 epsilon: float = 1e-6):
        """Initialize the UKF for a nonlinear state-space model:

        * system equation:
            x_k = f(x_{k-1}, u_{k-1}) + w_{k-1}
        * measurement equation:
            y_k = h(x_k) + v_k

        Args:
            x_init (np.ndarray): initial state vector
            P_init (np.ndarray): initial state covariance matrix
            Q (np.ndarray): state noise covariance matrix
            R (np.ndarray): measurement noise covariance matrix
            f (callable): state transition function
            h (callable): measurement function
            kappa (int): scaling parameter. Defaults to (n_x - 3).
            n_u (int): size of control input vector. Defaults to n_x.
            epsilon (float, optional): constant to correct numerical errors.
            Defaults to 1e-6.
        """
        super().__init__(x_init, P_init, Q, R)
        self._validate_dimensions(x_init, P_init, Q, R)

        # set model parameters
        self.f: np.ndarray = f
        self.h: np.ndarray = h
        self.n_u: int = n_u if n_u is not None else self.n_x
        self.epsilon: float = epsilon
        self.kappa: int = kappa if kappa is not None else 3 - self.n_x
        self.weights: np.ndarray = self._calculate_weights()
        self.y_plus = np.array([h(x_init)])

    def _time_update(self, u_k: np.ndarray = None):
        if u_k is None:
            u_k = np.zeros(self.n_u)
        self._validate_vector(u_k, 'u_k', self.n_u)

        # calculate sigma points
        xi = self._calculate_sigma_points(self.x_plus[-1], self.P_plus[-1])

        # propagate sigma points through the system function
        x_tilde = np.empty_like(xi)
        for i in range(2 * self.n_x + 1):
            x_tilde[i] = self.f(xi[i], u_k)

        # evaluate the a priori state estimate
        x_minus_k = np.zeros(self.n_x)
        for i in range(2 * self.n_x + 1):
            x_minus_k += self.weights[i] * x_tilde[i]
        self.x_minus = self._append(self.x_minus, x_minus_k)

        # evaluate the a priori covariance
        P_minus_k = np.zeros((self.n_x, self.n_x))
        for i in range(2 * self.n_x + 1):
            P_minus_k += self.weights[i] * np.outer(x_tilde[i], x_tilde[i])
        P_minus_k -= np.outer(x_minus_k, x_minus_k)
        P_minus_k += self.Q
        self.P_minus = self._append(self.P_minus, P_minus_k)

    def _measurement_update(self, y_k: np.ndarray = None):
        if y_k is None:
            self.x_plus = self._append(self.x_plus, self.x_minus[-1])
            self.P_plus = self._append(self.P_plus, self.P_minus[-1])
            self.y_plus = self._append(self.y_plus, self.h(self.x_minus[-1]))

        self._validate_vector(y_k, 'y_k', self.n_y)

        # calculate sigma points
        xi = self._calculate_sigma_points(self.x_minus[-1], self.P_minus[-1])

        # propagate sigma points through the measurement function
        y_tilde = np.empty((2 * self.n_x + 1, self.n_y))
        for i in range(2 * self.n_x + 1):
            y_tilde[i] = self.h(xi[i])

        # evaluate the measurement estimate
        y_minus_k = np.zeros(self.n_y)
        for i in range(2 * self.n_x + 1):
            y_minus_k += self.weights[i] * y_tilde[i]

        # evaluate the cross-covariance matrix
        P_xy_k = np.zeros((self.n_x, self.n_y))
        for i in range(2 * self.n_x + 1):
            P_xy_k += self.weights[i] * np.outer(xi[i], y_tilde[i])
        P_xy_k -= np.outer(self.x_minus[-1], y_minus_k)

        # evaluate the innovation covariance matrix
        P_y_k = np.zeros((self.n_y, self.n_y))
        for i in range(2 * self.n_x + 1):
            P_y_k += self.weights[i] * np.outer(y_tilde[i], y_tilde[i])
        P_y_k -= np.outer(y_minus_k, y_minus_k)
        P_y_k += self.R

        # evaluate the Kalman gain
        K_k = P_xy_k @ np.linalg.inv(P_y_k)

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

    def _matrix_sqrt(self, matrix: np.ndarray) -> np.ndarray:
        """Compute the square root of a matrix

        Args:
            matrix (np.ndarray): symmetric positive definite matrix to
            compute the square root of

        Returns:
            np.ndarray: square root of the matrix
        """
        try:
            root = np.linalg.cholesky(matrix)
        except LinAlgError:
            matrix = self._make_positive_definite(matrix)
            root = np.linalg.cholesky(matrix)
        return root

    def _make_positive_definite(self, matrix: np.ndarray):
        """Make a matrix positive definite and symmetric if these properties
        were lost due to numerical errors

        Args:
            matrix (np.ndarray): matrix to make positive definite

        Returns:
            _type_: _description_
        """
        # symmetrize
        matrix = (matrix + matrix.T) / 2

        # make positive definite
        min_eigval = np.min(np.real(np.linalg.eigvals(matrix)))
        if min_eigval < 0:
            matrix -= min_eigval * np.eye(matrix.shape[0])

        matrix += self.epsilon * np.eye(matrix.shape[0])
        return matrix

    def _calculate_sigma_points(self, mean: np.ndarray,
                                cov: np.ndarray) -> np.ndarray:
        """Calculate sigma points for the UKF based on the current
        state distribution

        Args:
            mean (np.ndarray): mean of the distribution
            cov (np.ndarray): covariance matrix of the distribution

        Returns:
            np.ndarray: sigma points
        """
        root = self._matrix_sqrt((self.n_x + self.kappa) * cov)

        sigma_points = np.vstack((root.T, -root.T))
        sigma_points += mean
        sigma_points = np.vstack((mean, sigma_points))

        return sigma_points

    def _calculate_weights(self):
        """Calculate the weights for the sigma points

        Returns:
            np.ndarray: weights
        """
        weights = np.full(2 * self.n_x + 1, 1 / (2 * (self.n_x + self.kappa)))
        weights[0] = self.kappa / (self.n_x + self.kappa)
        return weights
