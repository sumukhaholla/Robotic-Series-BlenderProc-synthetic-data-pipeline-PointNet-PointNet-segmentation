# convert_meshes.py  (run with: python3 convert_meshes.py)
import pathlib, trimesh

src = pathlib.Path('/home/administrator/bproc_env/models').expanduser()
dst = pathlib.Path('~/bproc_env/bproc_assets').expanduser()

for cls, folder in {'scissors': 'medical_scissors', 'scalpel': 'medical_scalp'}.items():
    stl = next((src / folder / 'meshes').glob('*.stl'))
    mesh = trimesh.load(stl)
    print(cls, 'extents (m):', mesh.extents)     # should match your earlier log
    (dst / cls).mkdir(parents=True, exist_ok=True)
    mesh.export(dst / cls / f'{cls}.ply')