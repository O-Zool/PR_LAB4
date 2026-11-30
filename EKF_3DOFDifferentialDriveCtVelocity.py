from GFLocalization import *
from EKF import *
from DR_3DOFDifferentialDrive import *
from DifferentialDriveSimulatedRobot import *

class EKF_3DOFDifferentialDriveCtVelocity(GFLocalization, DR_3DOFDifferentialDrive, EKF):

    def __init__(self, kSteps, robot, *args):

        self.x0 = np.zeros((6, 1))  # initial state x0=[x y z psi u v w r]^T
        self.P0 = np.zeros((6, 6))  # initial covariance

        # this is required for plotting
        self.index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 1),
                 IndexStruct("u", 3, 2), IndexStruct("v", 4, 3), IndexStruct("yaw_dot", 5, None)]
        self.t_1 = 0
        self.t = 0
        self.dt = 0.1
        self.yaw_available = False  # Set to True if yaw measurement is available, False otherwise
        super().__init__(self.index, kSteps, robot, self.x0, self.P0, *args)
        # TODO: To be completed by the student

    def f(self, xk_1, uk):
        # TODO: To be completed by the student
        nu = xk_1[3:6]
        pose = Pose3D(xk_1[0:3]).oplus(Pose3D(nu * self.dt))
        xk_bar = np.vstack((pose, nu))
        xk_bar[2,0] = conversions.wrap_angle(xk_bar[2,0])  # Wrap the angle state to [-pi, pi]
        return xk_bar

    def Jfx(self, xk_1):
        nu = xk_1[3:6]
        P = Pose3D(xk_1[0:3])
        J1 = P.J_1oplus(Pose3D(nu * self.dt))
        J2 = P.J_2oplus()
        J = np.block([[J1, J2 * self.dt], [np.zeros((3, 3)), np.eye(3)]])
        return J    

    def Jfw(self, xk_1):
        # TODO: To be completed by the student
        J2 = Pose3D(xk_1[0:3]).J_2oplus()
        J = np.vstack((0.5 * J2 * self.dt**2, self.dt * np.eye(3)))
        return J

    def h(self, xk):  #:hm(self, xk):
        # TODO: To be completed by the student
        h = np.array([[xk[3,0]], [xk[5,0]]])
        if self.yaw_available:
            h = np.vstack(([[xk[2,0]]], h))  # Wrap the angle state to [-pi, pi]
        return h  # return the expected observations

    def GetInput(self):
        """

        :return: uk,Qk:
        """
        # TODO: To be completed by the student
        Qk = self.robot.Qsk
        uk = np.zeros((3, 1))
        return uk, Qk

    def GetMeasurements(self):  # override the observation model
        """

        :return: zk, Rk, Hk, Vk
        """
        # TODO: To be completed by the student
        zn, Rn = self.robot.ReadEncoders()
        c = 2*np.pi*self.robot.wheelRadius/self.robot.pulse_x_wheelTurns
        dt, wb = self.dt, self.robot.wheelBase
        vL, vR = zn[0, 0] * c / dt, zn[1, 0] * c / dt
        z = np.array(([[(vL + vR) / 2], [(vR - vL) / wb]]))
        J = np.array([[c / (2 * dt), c / (2 * dt)], [-c / (wb * dt), c / (wb * dt)]])
        R = J @ Rn @ J.T
        H = np.array([[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1]], dtype=float)
        zc, Rc = self.robot.ReadCompass()
        self.yaw_available = zc is not None
        if self.yaw_available:
            z = np.vstack((zc, z))
            R = scipy.linalg.block_diag(Rc, R)
            H = np.vstack((np.array([[0, 0, 1, 0, 0, 0]], dtype=float), H))
        return z, R, H, np.eye(z.shape[0])


if __name__ == '__main__':

    M = [CartesianFeature(np.array([[-40, 5]]).T),
           CartesianFeature(np.array([[-5, 40]]).T),
           CartesianFeature(np.array([[-5, 25]]).T),
           CartesianFeature(np.array([[-3, 50]]).T),
           CartesianFeature(np.array([[-20, 3]]).T),
           CartesianFeature(np.array([[40,-40]]).T)]  # feature map. Position of 2 point features in the world frame.

    xs0 = np.zeros((6,1))  # initial simulated robot pose

    robot = DifferentialDriveSimulatedRobot(xs0, M)  # instantiate the simulated robot object
    kSteps = 5000

    xs0 = np.zeros((6, 1))  # initial simulated robot pose
    index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 1)]

    x0 = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).T
    P0 = np.diag(np.array([0.0, 0.0, 0.0, 0.5 ** 2, 0 ** 2, 0.05 ** 2]))

    dd_robot = EKF_3DOFDifferentialDriveCtVelocity(kSteps, robot)  # initialize robot and KF
    dd_robot.LocalizationLoop(x0, P0, np.array([[0.5, 0.03]]).T)  # run localization loop

    exit(0)