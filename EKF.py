from GaussianFilter import *
import numpy as np
import conversions


class EKF(GaussianFilter):
    """
    Extended Kalman Filter class. Implements the :class:`GaussianFilter` interface for the particular case of the Extended Kalman Filter.
    """
    def __init__(self, x0, P0, *args):
        """
        Constructor of the EKF class.

        :param x0: initial mean state vector
        :param P0: initial covariance matrix
        :param args: arguments to be passed to the parent class
        """
        super().__init__(x0, P0, *args)  # call parent constructor

    def f(self, xk_1, uk): # motion model
        """
        Motion model of the EKF **to be overwritten by the child class**.

        :param xk_1: previous mean state vector
        :param uk: input vector
        :return xk_bar, Pk_bar: predicted mean state vector and its covariance matrix
        
        """
    
        return xk_1, uk  # return the previous state vector as a default implementation
        

    def Jfx(self, xk_1):
        """
        Jacobian of the motion model with respect to the state vector. **Method to be overwritten by the child class**.

        :param xk_1: Linearization point. By default the linearization point is the previous state vector taken from a class attribute.
        :return: Jacobian matrix
        """
        return self.Jfx # return the identity matrix as a default implementation
        

    def Jfw(self, xk_1):
        """
        Jacobian of the motion model with respect to the noise vector. **Method to be overwritten by the child class**.

        :param xk_1: Linearization point. By default the linearization point is the previous state vector taken from a class attribute.
        :return: Jacobian matrix
        """
        return self.Jfw # return the identity matrix as a default implementation
        
    def WrapInnovation(self, yk):
        """
        Wraps the innovation vector to the correct range. **Method to be overwritten by the child class**.

        :param yk: innovation vector
        :return: wrapped innovation vector
        """
        if getattr(self, 'yaw_available', False):
            yk[0, 0] = conversions.wrap_angle(yk[0, 0])  # Wrap the angle innovation to [-pi, pi]
        return yk  # return the innovation vector as a default implementation

    def h(self, xk):  # observation model
        """
        The observation model of the EKF is given by:

        .. math::
            z_k=h(x_k,v_k)
            :label: eq-EKF-observation-model

        This method computes the mean of this direct observation model. Therefore it does not depend on v_k since it is
        a zero mean Gaussian noise.

        :param xk: mean of the predicted state vector. By default it is taken from the class attribute.
        :return: expected observation vector
        """
        return xk, self.uk # return the predicted state vector as a default implementation
        

    def Prediction(self, uk, Qk, xk_1=None, Pk_1=None):
        """
        Prediction step of the EKF. It calls the motion model and its Jacobians to predict the state vector and its covariance matrix.

        :param uk: input vector
        :param Qk: covariance matrix of the noise vector
        :param xk_1: previous mean state vector. By default it is taken from the class attribute. Otherwise it updates the class attribute.
        :param Pk_1: covariance matrix of the previous state vector. By default it is taken from the class attribute. Otherwise it updates the class attribute.
        :return xk_bar, Pk_bar: predicted mean state vector and its covariance matrix. Also updated in the class attributes.
        """
        # logging for plotting
        self.xk_1 = xk_1 if xk_1 is not None else self.xk_1
        self.Pk_1 = Pk_1 if Pk_1 is not None else self.Pk_1

        self.uk = uk;
        self.Qk = Qk  # store the input and noise covariance for logging

        # KF equations begin here
        # TODO: To be implemented by the student (Done)

        # Predicat the state means using motion model
        xk_bar = self.f(self.xk_1, self.uk)

        # Compute Jacobians model
        F_x = self.Jfx(self.xk_1)
        F_w = self.Jfw (self.xk_1)
        
        # Predict the covariance matrix
        Pk_bar = F_x @ self.Pk_1 @ F_x.T + F_w @ self.Qk @ F_w.T

        self.xk_bar = xk_bar
        self.Pk_bar = Pk_bar
    
        return xk_bar, Pk_bar

    def Update(self, zk, Rk, xk_bar, Pk_bar, Hk, Vk):
        """
        Update step of the EKF. It calls the observation model and its Jacobians to update the state vector and its covariance matrix.

        :param zk: observation vector
        :param Rk: covariance matrix of the noise vector
        :param xk_bar: predicted mean state vector.
        :param Pk_bar: covariance matrix of the predicted state vector.
        :param Hk: Jacobian of the observation model with respect to the state vector.
        :param Vk: Jacobian of the observation model with respect to the noise vector.
        :return xk,Pk: updated mean state vector and its covariance matrix. Also updated in the class attributes.
        """
        # logging for plotting
        self.xk_bar = xk_bar
        self.Pk_bar = Pk_bar
        self.zk = zk;
        self.nz = zk.shape[0];  # store dimensionality of the observation
        self.Rk = Rk  # store the observation and noise covariance for logging

        # KF equations begin here

        # TODO: To be implemented by the student (Done)

        # 1. Innovation (residual) between actual measurement and expected measurement: yk = zk - h(xk_bar)
        yk = self.zk - self.h(self.xk_bar)

        yk = self.WrapInnovation(yk)  # Wrap the innovation vector to the correct range if necessary

        
        # 2. Innovation covariance: Sk = Hk * Pk_bar * Hk^T + Vk * Rk * Vk^T
        Sk = Hk @ self.Pk_bar @ Hk.T + Vk @ self.Rk @ Vk.T
        
        # 3. Kalman Gain: Kk = Pk_bar * Hk^T * inv(Sk)
        Kk = self.Pk_bar @ Hk.T @ np.linalg.inv(Sk)
        
        # 4. Update state mean: xk = xk_bar + Kk * yk
        xk = xk_bar + Kk @ yk
        xk[2, 0] = conversions.wrap_angle(xk[2, 0])  # Wrap the angle state to [-pi, pi]
        # 5. Update covariance matrix: Pk = (I - Kk * Hk) * Pk_bar
        I = np.eye(self.Pk_bar.shape[0])
        Pk = (I - Kk @ Hk) @ Pk_bar

        self.xk = xk
        self.Pk = Pk 

        return self.xk, self.Pk