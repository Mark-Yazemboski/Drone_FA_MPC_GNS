"""
Finds which part of the MPC's rollout + Jacobians can't be recorded as a CUDA graph. Each test records one piece, in its own
Python process (a failed recording leaves CUDA in a broken state for the rest of that process), and prints OK or the
error. The pieces go from small to the whole thing, so the first one that fails points at the culprit.

Run (from the MPC_Code folder, on a GPU node):
    python debug_cuda_graph.py MPC_Model/20ms_L64_mp32_final.pt
"""

import subprocess
import sys

import numpy as np
import torch

from model import matches_reference

TESTS = ["rollout_step", "perturb", "propagate", "outputs", "state_error", "backward", "vjp", "jacrev_small",
         "jacobians", "jacobians_thread_local", "jacobians_final", "jacobians_analytic", "model_graph_rates",
         "model_graph_rates_compiled", "model_graph_rates_friction_scale", "model_graph_rates_compiled_friction_scale"]


def setup(model_path, N=25):
    from model import Drone_Dynamics
    device = torch.device("cuda")
    wall_normal, wall_center = np.array([-1.0, 0.0, 0.0]), np.array([1.0, 0.0, 1.0])
    model = Drone_Dynamics(device, model_path, wall_normal_vector=wall_normal, wall_center_point=wall_center,
                           wind_vector=np.zeros(3), contact_cutoff_gap=0.001)
    pad = wall_center + wall_normal * (model.cfg.pad_contact_radius + 0.0005)
    state = np.zeros(19)
    state[0:3] = pad - model.pad_offset.cpu().numpy()
    state[6] = 1.0
    state = torch.as_tensor(state, dtype=torch.float32, device=device)
    inputs = model.calculate_hover_inputs().to(device).expand(N, model.num_rotors).contiguous() * 1.01
    states = model.rollout(state, inputs, 1)
    return model, states, inputs


def piece(name, model, all_states, inputs):
    #The function to record for each test (no arguments: everything it needs is captured from here)
    states = all_states[:-1].contiguous()
    N = states.shape[0]
    dx = torch.zeros(N, 18, device=states.device)
    du = torch.zeros(N, model.num_rotors, device=states.device)

    def forward_with_grad(dx, du):
        perturbed = model.perturb(states, dx)
        x_next, R_next, info = model.propagate_multi(perturbed, inputs + du, 1)
        state_diff = model.state_error(x_next, x_next.detach(), R_next, R_next.detach())
        return torch.cat([state_diff, model.outputs(perturbed, info["F_n"])], dim=-1).sum(0)

    def backward():
        dx_grad = dx.clone().requires_grad_(True)
        return torch.autograd.grad(forward_with_grad(dx_grad, du).sum(), dx_grad)

    pieces = dict(
        rollout_step=lambda: model.rollout_step(states[:1], inputs[:1], 1),
        perturb=lambda: model.perturb(states, dx),
        propagate=lambda: model.propagate_multi(states, inputs, 1)[0],
        outputs=lambda: model.outputs(states, torch.zeros(N, device=states.device)),
        state_error=lambda: model.state_error(states[:, :], states[:, :], *[model.propagate_multi(states, inputs, 1)[1]] * 2),
        backward=backward,
        vjp=lambda: torch.func.vjp(forward_with_grad, dx, du)[1](torch.ones(18 + model.output_size, device=states.device)),
        jacrev_small=lambda: torch.func.jacrev(lambda x: model.perturb(states, x).sum(0))(dx),
        jacobians=lambda: model.horizon_jacobians(states, inputs, 1),
        jacobians_thread_local=lambda: model.horizon_jacobians(states, inputs, 1),
        jacobians_final=lambda: model.horizon_jacobians(all_states, inputs, 1, True),
        jacobians_analytic=lambda: model.horizon_jacobians_analytic(all_states, inputs, 1, True),
    )
    return pieces[name]


def run_test(name, model_path):
    model, states, inputs = setup(model_path)
    if name.startswith("model_graph"):
        #Exactly what the MPC does: the rollout through the inner loop and the motor lag, the Jacobians and the inner
        #loop's Jacobians as one graph, recorded by the model and checked against the normal version
        from inner_loop import InnerLoop, InnerLoopConfig
        model.inner_loop = InnerLoop(model.cfg, InnerLoopConfig(max_thrust=model.cfg.k_f * 1000.0 ** 2),
                                     device=states.device)
        end = np.exp(-model.dt / 0.025)
        model.motor_lag = (end, 0.025 / model.dt * (1.0 - end))
        model.enable_cuda_graphs(compile_step="compiled" in name)
        hover = model.calculate_hover_inputs().to(states.device)
        hover_command = torch.as_tensor(model.hover_command(hover.cpu().numpy()), dtype=torch.float32, device=states.device)
        commands = (hover_command * 1.01).expand(len(inputs), model.command_size).contiguous()
        start = states[0].clone()
        if name.endswith("friction_scale"):
            start[[4, 14]] = 0.1     #sliding along the wall at 0.1 m/s, so the friction matters
        call = lambda: model.rollout_and_linearize_rates(start, commands, hover ** 2, 1)
        for _ in range(3):
            call()
        torch.cuda.synchronize()
        if name.endswith("friction_scale"):
            #The friction estimator changes the friction scale between replays: the recorded graph has to use the new
            #value, not the one it was recorded with
            before = [torch.as_tensor(part) for part in call()]
            model.set_friction_scale(1.3)
            replayed = [torch.as_tensor(part) for part in call()]
            model._graph_names.clear()
            reference = [torch.as_tensor(part) for part in call()]
            change = max((a - b).abs().max().item() for a, b in zip(before, reference))
            print(f"friction scale 1 -> 1.3 changes the outputs by up to {change:.2e}")
            if change == 0 or not matches_reference("CUDA graph after a friction scale change", replayed, reference):
                raise RuntimeError("the CUDA graph didn't pick up the new friction scale")
        return
    function = piece(name, model, states, inputs)
    mode = "thread_local" if name.endswith("thread_local") else "global"
    with torch.no_grad() if name in ("rollout_step", "perturb", "propagate", "outputs", "state_error") else torch.enable_grad():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                function()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode=mode):
            function()
        graph.replay()
        torch.cuda.synchronize()


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "--test":
        run_test(sys.argv[3], sys.argv[1])
        print("OK")
        sys.exit(0)

    model_path = sys.argv[1]
    print(f"{'piece':>28s}  result")
    for name in TESTS:
        result = subprocess.run([sys.executable, __file__, model_path, "--test", name], capture_output=True, text=True)
        if result.returncode == 0 and "OK" in result.stdout:
            messages = [line.strip() for line in result.stdout.splitlines()
                        if "CUDA graph" in line or "analytic" in line or "friction scale" in line]
            print(f"{name:>28s}  OK" + "".join(f"\n{'':>30s}{message}" for message in messages))
        else:
            lines = [line for line in result.stderr.strip().splitlines() if "Error" in line or "error" in line]
            print(f"{name:>28s}  FAILED: {(lines[-1] if lines else result.stderr.strip()[-300:])[:200]}")
