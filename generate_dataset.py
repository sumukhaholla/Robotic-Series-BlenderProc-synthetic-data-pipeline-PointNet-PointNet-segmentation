# blenderproc run generate_dataset.py
import blenderproc as bproc # This must be first line
import os
import numpy as np

ASSETS = os.path.expanduser('~/blenderProc_Projects/bproc_assets')
OUT_DIR = os.path.expanduser('~/blenderProc_Projects/dr_dataset_bproc')
CLASSES = ['scissors', 'scalpel'] # order defines category ids 1, 2, ....
COPIES = 8 # max instances of one class per scene
N_SCENES = 200
VIEWS = 4
W, H = 640, 576 # Must match our Gazebo's camera FOV
HFOV = np.deg2rad(75)
NEAR, FAR = 0.25, 2.21
MIN_POINTS = 100

bproc.init()

# Building the static scene: that is table and lights inside blender
# Lets create table at z=0 and its static("passive") rigid body, so dropped land on it
table = bproc.object.create_primitive('PLANE', scale=[0.6, 0.4, 1])
table.set_cp('category_id', 0)                    # This is custom property attached to an object and 
                                                  # and all pixels related to this table is set to zero as labelling
table.enable_rigidbody(False, collision_shape='BOX', friction=1.0)
table_mat = table.new_material('table_mat')

lights = []
for _ in range(3):
    light = bproc.types.Light()
    light.set_type('POINT')
    lights.append(light)

# Loading pool of objects. Each class is loaded COPIES times, so one scene can contain, say two
# scaples. Each scene then picks a subset from this pool, and rest stay hidden
pool = []
for cid, cls in enumerate(CLASSES, start=1):
    for k in range(COPIES):
        obj = bproc.loader.load_obj(os.path.join(ASSETS, cls, f'{cls}.ply'))[0]
        obj.set_name(f'{cls}_{k}')
        obj.set_cp('category_id', cid)
        mat = obj.new_material(f'{cls}_{k}_mat')   # steel-ish, randomized per scene
        obj.hide(True)
        pool.append((obj, cls))

# Now camera intrensics matching our Gazebo sensor
fx = W / (2 * np.tan(HFOV / 2))
K = np.array([[fx, 0, W / 2],
              [0, fx, H / 2],
              [0,  0,     1]])
bproc.camera.set_intrinsics_from_K_matrix(K, W, H, clip_start=NEAR, clip_end=FAR)

# Per-scene randomization
# Adding these functions decides where an object starts before it drops
# and second randomization is done on how scene looks like. That is randomizing the appearance
def sample_drop_pose(obj):
    obj.set_location(np.random.uniform([-0.25, -0.15, 0.03], [0.25, 0.15, 0.10]))
    obj.set_rotation_euler([np.random.choice([0, np.pi]),     # flip face up/down
                            np.random.uniform(-0.3, 0.3),     # tilt; physics lays it flat
                            np.random.uniform(0, 2 * np.pi)])
def randomize_appearance(active):
    table_mat.set_principled_shader_value(
        'Base Color', [*np.random.uniform(0.1, 0.9, 3), 1])
    for obj, _ in active:
        m = obj.get_materials()[0]
        m.set_principled_shader_value('Metallic', 1.0)
        m.set_principled_shader_value('Roughness', np.random.uniform(0.1, 0.6))
    for light in lights:
        light.set_location(bproc.sampler.shell(center=[0, 0, 0], radius_min=0.6, radius_max=1.5,
                                               elevation_min=20, elevation_max=89))
        light.set_energy(np.random.uniform(20, 300))
        light.set_color(np.random.uniform([0.8, 0.8, 0.8], [1, 1, 1]))

# Finally we can have sampled viewpoints
def add_random_views(active):
    poi = bproc.object.compute_poi([o for o, _ in active])     # centre of the objects
    for _ in range(VIEWS):
        loc = bproc.sampler.shell(center=poi, radius_min=0.4, radius_max=0.8,
                                  elevation_min=35, elevation_max=85)
        rot = bproc.camera.rotation_from_forward_vec(
            poi - loc, inplane_rot=np.random.uniform(-0.5, 0.5))
        bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(loc, rot))

# Set physics setting and rendering
bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.enable_segmentation_output(map_by=['category_id', 'instance', 'name'],
                                          default_values={'category_id': 0})
bproc.renderer.set_max_amount_of_samples(64)    # low = fast; we mainly need depth + masks

# Then inside each scene:
# "sample_poses" repositions objects until none of them overlap, before the drop
# High damping makes the thin tools stop sliding quickly, which keeps the simulation short
# The settle function removes the simulation cache, disables the rigid body components, and 
# sets active objects to thier final simulated poses
# If the PLY import rotated a mesh so it starts standing on its edge, thats fine: it falls over and lands flat anyway
def settle(active):
    for obj, _ in active:
        obj.hide(False)
        obj.enable_rigidbody(True, mass=0.08, friction=1.0,
                             linear_damping=0.99, angular_damping=0.99)
    objs = [o for o, _ in active]
    bproc.object.sample_poses(objs, sample_pose_func=sample_drop_pose,
                              objects_to_check_collisions=objs + [table])
    bproc.object.simulate_physics_and_fix_final_poses(
        min_simulation_time=2, max_simulation_time=10, check_object_interval=1)

# Depth + mask -> one point cloud per object
# BlenderProc also has a built-in pointcloud_from_depth, 
# but it returns: point cloud, shape [H, W, 3] in world coordinates using the camera pose
# How it works:
# The pinhole model maps a camera-frame point to a pixel with u = fx·x/z + cx
# Rearranging gives x = (u − cx)·z / fx, and the same for y
# Blender’s depth output here is distance along the optical axis (z), 
# not along the ray to the pixel. That’s exactly the z this formula needs
# seg == attr['idx'] selects only the pixels the renderer itself assigned to that instance
# Hidden parts aren’t included, touching neighbours stay separate, and the table is excluded
v, u = np.indices((H, W))                       # pixel row (v) / column (u) grids

def save_instances(data, scene):
    for f in range(len(data['depth'])):
        z = data['depth'][f]
        seg = data['instance_segmaps'][f]
        valid = np.isfinite(z) & (z > NEAR) & (z < FAR)

        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        pts = np.stack([x, y, z], axis=-1)       # (H, W, 3), OpenCV/ROS optical frame

        for attr in data['instance_attribute_maps'][f]:
            if attr['category_id'] == 0:         # table / background
                continue
            mask = valid & (seg == attr['idx'])
            if mask.sum() < MIN_POINTS:
                continue
            cls = attr['name'].rsplit('_', 1)[0]  # 'scalpel_2' -> 'scalpel'
            os.makedirs(os.path.join(OUT_DIR, cls), exist_ok=True)
            np.save(os.path.join(OUT_DIR, cls, f'scene{scene:05d}_f{f}_{attr["name"]}.npy'),
                    pts[mask].astype(np.float32))

# save_instances() function contains each crop file (for scissors, and scalples) contains one object, so every point in it has
# same label. A segmentation network trained on that has nothing to learn. Therefore for segmentation needs whole scene with a label per point
# (table, scissors, scalpel). BlenderProc already computes this, so use below save_instances_whole_scene() function
def save_instances_whole_scene(data, scene):
    for f in range(len(data['depth'])):
        z = data['depth'][f]
        rgb = data['colors'][f][..., :3].astype(np.float32) / 255.0 # (H, W, 3) in 0..1
        seg = data['instance_segmaps'][f]
        valid = np.isfinite(z) & (z > NEAR) & (z < FAR)

        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        pts = np.stack([x, y, z], axis=-1)       # (H, W, 3), OpenCV/ROS optical frame

        cat = data['category_id_segmaps'][f]          # per-pixel class: 0 table, 1 scissors, 2 scalpel
        objs = valid & (cat > 0)
        if objs.sum() >= MIN_POINTS:
            # region of interest: box around all objects + padding, like cropping the shelf at test time
            rows, cols = np.where(objs)
            pad = 40
            r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad, H)
            c0, c1 = max(cols.min() - pad, 0), min(cols.max() + pad, W)
            roi = np.zeros_like(valid)
            roi[r0:r1, c0:c1] = True
            keep = valid & roi

            scene_pts = np.hstack([pts[keep], rgb[keep], cat[keep][:, None]])     # (N, 7): x y z r g b label
            os.makedirs(os.path.join(OUT_DIR, 'scenes'), exist_ok=True)
            np.save(os.path.join(OUT_DIR, 'scenes', f'scene{scene:05d}_f{f}.npy'),
                    scene_pts.astype(np.float32))

# Final step is to loop the scenes created above
for scene in range(N_SCENES):
    n = np.random.randint(2, 6)
    idx = np.random.choice(len(pool), size=n, replace=False)
    active = [pool[i] for i in idx]

    settle(active)
    randomize_appearance(active)
    add_random_views(active)

    data = bproc.renderer.render()
    save_instances_whole_scene(data, scene)
    print(f'scene {scene}: rendered {len(data["depth"])} views')

    # reset for next scene
    bproc.utility.reset_keyframes()              # drops this scene's camera poses
    for obj, _ in active:
        if obj.has_rigidbody_enabled():
            obj.disable_rigidbody()
        obj.set_location([5, 5, -5])             # park it far away
        obj.hide(True)