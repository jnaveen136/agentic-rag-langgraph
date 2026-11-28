# Learning a Walking Policy with Reinforcement Learning

In reinforcement learning (RL) for legged robots, the "policy" is a neural network that
maps observations (joint angles, joint velocities, body orientation from the IMU, and
the commanded velocity) to target joint positions. The policy is trained in simulation
with PPO (Proximal Policy Optimization) across thousands of parallel environments.

The reward combines tracking the commanded velocity, keeping the trunk height near its
nominal value, penalising energy use (torque squared) and penalising foot slip.
Domain randomization varies friction, payload mass and motor strength during training
so the policy transfers from simulation to the real robot (sim-to-real).

A policy update is skipped if the KL divergence between the old and new policy exceeds a
threshold of 0.02, which keeps learning stable. The policy runs at 50 Hz on the robot;
a low-level PD controller tracks the target joint positions at 1 kHz.
