#Isaac Lab 3 version of isaac_simulator.py: the same simulator (the same calls as mujoco_simulator.py, so the MPC loop
#doesn't change) on the Isaac Lab 3 data generator's plant (GNS/isaaclab3_drone_backend.py): Newton with the MuJoCo
#Warp solver, the MuJoCo datasets' contact stiffness, elliptic friction cone, the per-pad contact sensor, and the same
#aero, rotor drag, ground/wall effects and motor lag as every dataset. So the MPC flies the physics the Isaac Lab 3
#model was trained on. The inner loop runs every 2 ms (every 4 physics steps).
#Physics step 0.5 ms, like the MuJoCo sim: at Isaac Sim's 2 ms the pad's contact (solref 4 ms = 2 steps) makes the MPC
#bounce off the wall every other 20 ms step while sliding, in MuJoCo too (FA_mj_2ms / FA_il3_05ms sweep).
#Kitless: no Isaac Sim app to start before torch. Run inside the Isaac Lab 3 environment (with HPIPM installed there).

from isaac_simulator import IsaacDroneSim
from isaaclab3_drone_backend import IsaacLab3DronePlant


class IsaacLab3DroneSim(IsaacDroneSim):
    plant_class = IsaacLab3DronePlant

    def __init__(self, *args, physics_dt=0.0005, **kwargs):
        super().__init__(*args, physics_dt=physics_dt, **kwargs)
