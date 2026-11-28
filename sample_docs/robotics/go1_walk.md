# Unitree Go1 Open-Loop Walk Controller

The open-loop position-controlled walking script drives each leg joint with a
scripted sinusoidal trajectory rather than closed-loop feedback. Trunk height
must be initialized before stepping begins: the trunk is set to a nominal
standing height and the model settled for a few hundred simulation steps so the
feet make solid ground contact before the gait pattern starts.

A common bug is the position controller (ctrl) fighting an externally applied
generalized force (qfrc_applied); qfrc_applied should be zeroed each step when
using position actuators, otherwise the actuators and the applied force cancel
and the robot collapses.

NumPy version incompatibilities can surface as binary API mismatches between the
compiled MuJoCo bindings and NumPy 2.x; pinning a compatible NumPy version
resolves the import-time error.
