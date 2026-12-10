"""For the Phase-1 stream example figures: clean RGB re-renders at selected waypoints.

Same settings as the build pipeline (480x640, hfov 90, agent_height 0.88, tilt 0).
"""
import json, os, sys
import numpy as np

EP_DIR = "/path/to/benchmark/5cdEh9F2hJL_0_7g"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase1_frames")
POSES = [0, 2, 19, 29]  # selected waypoints

os.makedirs(OUT, exist_ok=True)
ei = json.load(open(os.path.join(EP_DIR, "episode_info.json")))
scene_id = ei["scene_id"]
dataset_cfg = ei["scene_dataset_config"]  # adjust if your dataset root differs from the stored path
assert os.path.exists(dataset_cfg), dataset_cfg

# scene_id_in_dataset format: hm3d val may be "hm3d-val-..."; check the format the build script uses.
# observable_objects_along_path.create_sim_with_semantic uses scene_id_in_dataset as-is.
import habitat_sim

sim_cfg = habitat_sim.SimulatorConfiguration()
sim_cfg.enable_physics = False
sim_cfg.scene_dataset_config_file = dataset_cfg
sim_cfg.scene_id = scene_id  # resolved to the short id when the dataset config is loaded
sim_cfg.gpu_device_id = 0

rgb_spec = habitat_sim.CameraSensorSpec()
rgb_spec.uuid = "rgb"
rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
rgb_spec.resolution = [480, 640]
rgb_spec.hfov = 90
rgb_spec.position = [0.0, 0.88, 0.0]

agent_cfg = habitat_sim.agent.AgentConfiguration()
agent_cfg.sensor_specifications = [rgb_spec]

sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))
agent = sim.initialize_agent(0)

from habitat_sim.utils.common import quat_from_coeffs
from PIL import Image

for k in POSES:
    p = ei["path_poses"][k]
    st = habitat_sim.AgentState()
    st.position = np.array(p["position"], dtype=np.float32)
    st.rotation = quat_from_coeffs(np.array(p["rotation"], dtype=np.float32))
    agent.set_state(st)
    obs = sim.get_sensor_observations()
    rgb = obs["rgb"][..., :3]
    Image.fromarray(rgb).save(os.path.join(OUT, f"wp{k:03d}.png"))
    print("saved", k, rgb.shape)

sim.close()
print("done ->", OUT)
