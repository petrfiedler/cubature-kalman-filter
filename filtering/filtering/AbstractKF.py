import numpy as np
from abc import ABC, abstractmethod


class AbstractKF(ABC):
    """
    Abstract class for Kalman filter and its variants for nonlinear systems
    """
    def __init__(self,
                 x_init: np.ndarray,
                 P_init: np.ndarray,
                 Q: np.ndarray,
                 R: np.ndarray):
        """Initialize the filter

        Args:
            x_init (np.ndarray): initial state vector
            P_init (np.ndarray): initial state covariance matrix
            Q (np.ndarray): state noise covariance matrix
            R (np.ndarray): measurement noise covariance matrix
        """

        # state dimension
        self.n_x: int = x_init.shape[0]
        self.I_x: np.ndarray = np.eye(self.n_x)

        # measurement dimension
        self.n_y: int = R.shape[0]

        # initialize registers
        self.x_plus: np.ndarray = np.array([x_init])
        self.P_plus: np.ndarray = np.array([P_init])
        self.x_minus: np.ndarray = np.array([])
        self.P_minus: np.ndarray = np.array([])
        self.y_plus: np.ndarray = np.array([])

        # set noise covariances
        self.Q: np.ndarray = Q
        self.R: np.ndarray = R

    @abstractmethod
    def _time_update(self, u: np.ndarray = None):
        """Perform the Kalman time update

        Args:
            u (np.ndarray, optional): control input vector. Defaults to None.
        """
        pass

    @abstractmethod
    def _measurement_update(self, y: np.ndarray = None):
        """Perform the Kalman measurement update

        Args:
            y (np.ndarray, optional): measurement vector. Defaults to None.
        """
        pass

    def step(self, y: np.ndarray = None, u: np.ndarray = None):
        """Perform one time step of the filter

        Args:
            y (np.ndarray, optional): measurement. Defaults to None.
            u (np.ndarray, optional): control input. Defaults to None.
        """
        self._time_update(u)
        self._measurement_update(y)

    def simulate(self, measurements: np.ndarray, controls: np.ndarray = None):
        """Simulate the filter with given measurements and controls

        Args:
            measurements (np.ndarray): array of measurements
            controls (np.ndarray, optional): array of controls.
            Defaults to None.
        """
        if controls is not None and len(measurements) != len(controls):
            raise ValueError(
                "measurements and controls must have the same length"
                )

        for i in range(len(measurements)):
            y_k: np.ndarray = measurements[i]
            u_k: np.ndarray = controls[i] if controls is not None else None
            self.step(y_k, u_k)

    def get_state_estimate(self):
        """Get the current state estimate

        Returns:
            np.ndarray: current state estimate
        """
        return self.x_plus[-1]

    def get_state_estimate_history(self):
        """Get the history of state estimates

        Returns:
            np.ndarray: history of state estimates
        """
        return self.x_plus

    def get_state_covariance(self):
        """Get the current state covariance matrix

        Returns:
            np.ndarray: current state covariance matrix
        """
        return self.P_plus[-1]

    def get_state_covariance_history(self):
        """Get the history of state covariance matrices

        Returns:
            np.ndarray: history of state covariance matrices
        """
        return self.P_plus

    def get_output(self):
        """Get the current output estimate

        Returns:
            np.ndarray: current output estimate
        """
        return self.y_plus[-1]

    def get_output_history(self):
        """Get the history of output estimates

        Returns:
            np.ndarray: history of output estimates
        """
        return self.y_plus

    def _append(self, array: np.ndarray, item: np.ndarray):
        """Append a matrix or a vector to a numpy array

        Args:
            array (np.ndarray): array to append to
            value (np.ndarray): item to append (matrix or vector)

        Returns:
            np.ndarray: new array
        """
        if array.size == 0:
            return np.array([item])
        else:
            return np.append(array, [item], axis=0)

    def _validate_squareness(self, matrix: np.ndarray, name: str):
        """Validate that a matrix is a square matrix

        Args:
            matrix (np.ndarray): matrix to check
            name (str): name of the matrix

        Raises:
            ValueError: if the matrix is not square
        """
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"{name} must be a square matrix")

    def _validate_vector(self, vector: np.ndarray, name: str,
                         length: int = None):
        """Validate that an ndarray is a vector (1D array)

        Args:
            vector (np.ndarray): vector to check
            name (str): name of the vector
            length (int, optional): desired length of the vector

        Raises:
            ValueError: if the vector is not a 1D array
        """
        if vector.ndim != 1:
            raise ValueError(f"{name} must be a 1D array (vector)")

        if length is not None and vector.shape[0] != length:
            raise ValueError(f"{name} must have length {length}")

    def _validate_shape(self, matrix: np.ndarray, name: str, shape: tuple):
        """Validate the shape of a matrix

        Args:
            matrix (np.ndarray): matrix to check
            name (str): name of the matrix
            shape (tuple): desired shape

        Raises:
            ValueError: if the matrix does not have the desired shape
        """
        if matrix.shape != shape:
            raise ValueError(f"{name} must have shape {shape}")

    def _validate_dimensions(self,
                             x_init: np.ndarray,
                             P_init: np.ndarray,
                             Q: np.ndarray,
                             R: np.ndarray):
        """Validate the dimensions of the input ndarrays

        Args:
            x_init (np.ndarray): initial state vector
            P_init (np.ndarray): initial state covariance matrix
            Q (np.ndarray): state noise covariance matrix
            R (np.ndarray): measurement noise covariance matrix
        """
        self._validate_vector(x_init, "x_init")
        self._validate_squareness(R, "R")
        self._validate_shape(P_init, "P_init",
                             (x_init.shape[0], x_init.shape[0]))
        self._validate_shape(Q, "Q", (x_init.shape[0], x_init.shape[0]))
