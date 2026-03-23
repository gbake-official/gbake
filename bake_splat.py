import numpy as np
import os
import torch
from PIL import Image
from plyfile import PlyData
import json

import gsplat


class Scene:

    def __init__(self, name:str='Scene', ply_path:str=None, n_per_axis:int=None, overlap:float=None):

        self.name = name

        if ply_path is None:
            self.gauss_params = {
                k: torch.empty((0, dims[k]), dtype=torch.float32)
                for k, dims in {
                    'means': 3,
                    'scales': 3,
                    'quats': 4,
                    'rgbs': 3,
                    'opacities': 1
                }.items()
            }
        else:
            self.gauss_params = self.load_gaussian_data(ply_path)

        self.probes = list() if n_per_axis is None else self.create_probes(n_per_axis, overlap=overlap)


    def create_probes(self, n_per_axis:int=100, buffer:float=0.1, overlap:float=None) -> list:

        # Get the means from gauss_params
        means = self.gauss_params['means'].cpu().numpy()  # [N, 3]
        
        # Calculate AABB
        min_bounds = np.min(means, axis=0)  # [3]
        max_bounds = np.max(means, axis=0)  # [3]
        
        # Add buffer
        padding = buffer * np.abs(max_bounds - min_bounds)
        min_bounds -= padding
        max_bounds += padding
        
        # Create evenly spaced coordinates along each axis
        x = np.linspace(min_bounds[0], max_bounds[0], n_per_axis)
        y = np.linspace(min_bounds[1], max_bounds[1], n_per_axis)
        z = np.linspace(min_bounds[2], max_bounds[2], n_per_axis)
        
        # Create 3D grid of points
        x, y, z = np.meshgrid(x, y, z, indexing='ij')
        points = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)
        
        # Create probe for each point
        probes = [LightProbe(pt, overlap=overlap) for pt in points]
        return probes


    def load_gaussian_data(self, filepath:str) -> None:
        """
        Load Gaussian data from a .ply file.
        Returns means, scales, quats, rgbs, opacities as tensors.
        """
            
        # Read the PLY file
        plydata = PlyData.read(filepath)
        
        # Extract vertex data
        vertices = plydata['vertex']
        
        # Extract position data (x, y, z)
        means = torch.tensor(np.column_stack([
            vertices.data['x'], 
            vertices.data['y'], 
            vertices.data['z']
        ]), dtype=torch.float32)
        
        # Extract scale data (sx, sy, sz)
        scales = torch.tensor(np.column_stack([
            vertices.data['sx'], 
            vertices.data['sy'], 
            vertices.data['sz']
        ]), dtype=torch.float32)
        
        # Extract quaternion data (qw, qx, qy, qz)
        # Note: Your data has qx, qy, qz, qw but your original code expects rot_0, rot_1, rot_2, rot_3
        quats = torch.tensor(np.column_stack([
            vertices.data['qx'], 
            vertices.data['qy'], 
            vertices.data['qz'], 
            vertices.data['qw']
        ]), dtype=torch.float32)
        
        # For RGB, we need to extract from spherical harmonics since there are no direct RGB fields
        # Using sh0r, sh0g, sh0b as a substitute for RGB values (first spherical harmonic coefficient)
        # Normalizing by adding 1.7724539 (based on your data) and dividing by 2 to get values in [0,1] range
        rgbs = torch.tensor(np.column_stack([
            (vertices.data['sh0r'] + 1.7724539) / 3.5449078,
            (vertices.data['sh0g'] + 1.7724539) / 3.5449078,
            (vertices.data['sh0b'] + 1.7724539) / 3.5449078
        ]), dtype=torch.float32)
        
        # Using density as a substitute for opacity
        opacities = torch.tensor(vertices.data['density'].astype(np.float32), dtype=torch.float32).reshape(-1, 1)
        
        # Package everything into a dictionary
        gauss_params = {
            'means': means,
            'scales': scales,
            'quats': quats,
            'rgbs': rgbs,
            'opacities': opacities
        }
        
        return gauss_params


    def bake(self, folder:str) -> None:

        assert self.gauss_params['means'].shape[0] > 0
        assert len(self.probes) > 0

        probe_data = []
        
        for i, probe in enumerate(self.probes):
            outpath = os.path.join(folder, f'{self.name}_{i}.png')
            probe.to_cubemap(self.gauss_params, outpath)
            
            # Collect data for JSON output
            probe_info = {
                "index": i,
                "position": [float(coord) for coord in probe.center],
                "cubemap": f"Assets/ProbeData/Cubemaps/{self.name}_{i}.png"
            }
            probe_data.append(probe_info)
        
        # Save probe data to JSON
        output_json = {
            "probes": probe_data
        }
        json_path = os.path.join(folder, f'{self.name}_output.json')
        with open(json_path, 'w') as json_file:
            json.dump(output_json, json_file, indent=4)

        print(f'Exported probe data to {json_path}')



class LightProbe:

    res = 800
    bg_color = torch.tensor((0, 0, 0), dtype=torch.float32)
    overlap = 0

    def __init__(self, center:tuple, res:int=None, bg_color:torch.Tensor=None, overlap:float=None):

        self.center = center
        if res is not None:
            assert isinstance(res, int)
            self.res = res
        if bg_color is not None:
            self.bg_color = bg_color
        if overlap is not None:
            assert overlap < 45, "Cannot render a pinhole camera with FOV > 180 degrees"
            self.overlap = overlap

        # Define the 6 camera directions for a proper cubemap
        self.directions = np.array([
            ([0, -1, 0], [0, 0, -1]), # Top     (-Y) with forward vector as -Z
            ([1, 0, 0],  [0, -1, 0]), # Left    (-X) with up vector as -Y
            ([0, 0, 1],  [0, -1, 0]), # Front   (+Z) with up vector as -Y
            ([-1, 0, 0], [0, -1, 0]), # Right   (+X) with up vector as -Y
            ([0, 0, -1], [0, -1, 0]), # Back    (-Z) with up vector as -Y
            ([0, 1, 0],  [0, 0, 1]),  # Bottom  (+Y) with forward vector as +Z
        ])


    def _to_camera_list(self) -> list:

        # Render at slightly larger resolution to account for overlap
        new_fov_rad = np.radians(90 + self.overlap)
        focal_length = (self.res/2) / np.tan(np.pi/4)
        new_half_width = focal_length * np.tan(new_fov_rad/2)
        padding = int(((new_half_width * 2) - self.res) / 2)
        render_res = self.res + (2 * padding)

        camera_path = []
        
        for direction, up in self.directions:

            direction = np.array(direction)
            up = np.array(up)
            
            # Calculate right vector
            right = np.cross(direction, up)
            right = right / np.linalg.norm(right)
            
            # Recalculate up vector to ensure orthogonality
            up = np.cross(right, direction)
            
            rotation = np.stack([right, up, -direction], axis=1)
            
            transform = {
                "camera_to_world": torch.tensor([
                    [rotation[0, 0], rotation[0, 1], rotation[0, 2], self.center[0]],
                    [rotation[1, 0], rotation[1, 1], rotation[1, 2], self.center[1]],
                    [rotation[2, 0], rotation[2, 1], rotation[2, 2], self.center[2]],
                    [0.0, 0.0, 0.0, 1.0]
                ], dtype=torch.float32),
                "camera_type": "perspective",
                "fx": focal_length,
                "fy": focal_length,
                "height": render_res,
                "width": render_res,
            }
            camera_path.append(transform)

        return camera_path
    

    def _create_projection_matrix(self, fx:float, fy:float, width:int, height:int) -> torch.Tensor:

        """Create projection matrix for gsplat."""
        projection = torch.zeros(4, 4, dtype=torch.float32)
        projection[0, 0] = 2 * fx / width
        projection[1, 1] = 2 * fy / height
        projection[2, 2] = -1  # Near and far planes at 1 and -1
        projection[3, 2] = -1
        # Use symmetric perspective projection
        # aspect = width / height
        # projection[0, 0] = 1.0 / (aspect * torch.tan(torch.pi / 4))  # 90 degree FOV
        # projection[1, 1] = 1.0 / torch.tan(torch.pi / 4)
        # projection[2, 2] = -1.0  # Map z to [-1, 1]
        # projection[3, 2] = -1.0
        # projection[2, 3] = 0.0   # Perspective divide
        return projection
    

    def to_cubemap(self, gauss_params:dict, filepath:str) -> None:
        cameras = self._to_camera_list()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Convert gaussian parameters to device
        means = gauss_params['means'].to(device, dtype=torch.float32)
        scales = gauss_params['scales'].to(device, dtype=torch.float32)
        quats = gauss_params['quats'].to(device, dtype=torch.float32)
        opacities = gauss_params['opacities'].squeeze(-1).to(device, dtype=torch.float32)
        colors = gauss_params['rgbs'].to(device, dtype=torch.float32)
        
        faces = []
        for cam in cameras:
            camera_to_world = cam['camera_to_world'].to(device, dtype=torch.float32)
            world_to_camera = torch.inverse(camera_to_world)
            
            render_res = cam['height']
            K = torch.zeros(3, 3, dtype=torch.float32, device=device)
            K[0, 0] = float(cam['fx'])
            K[1, 1] = float(cam['fy'])
            K[0, 2] = float(render_res / 2)
            K[1, 2] = float(render_res / 2)
            K[2, 2] = 1.0
            
            viewmat = world_to_camera.unsqueeze(0)
            K = K.unsqueeze(0)
            
            backgrounds = None if self.bg_color is None else self.bg_color.to(device).unsqueeze(0)
            
            rendered, alpha, _ = gsplat.rasterization(
                means=means,
                quats=quats,
                scales=torch.exp(scales),
                opacities=torch.sigmoid(opacities),
                colors=colors,
                viewmats=viewmat,
                Ks=K,
                width=render_res,
                height=render_res,
                packed=False,
                near_plane=0.05,
                far_plane=1e10,
                render_mode="RGB",
                backgrounds=backgrounds
            )
            
            # Convert to PIL Image and crop to final size
            arr = (rendered[0] * 255).byte().cpu().numpy()
            initial_img = Image.fromarray(arr)
            
            # Crop out the overlap region
            margin = (render_res - self.res) // 2
            crop_box = (
                margin,              # left
                margin,              # top
                render_res - margin, # right
                render_res - margin  # bottom
            )
            face_img = initial_img.crop(crop_box)

            faces.append(face_img)
        
        # Create the final cubemap
        cubemap = Image.new('RGB', (self.res * 4, self.res * 3))
        
        # Place faces with proper orientation
        # Order: top, left, front, right, back, bottom
        positions = [
            (self.res, 0),            # top
            (0, self.res),            # left
            (self.res, self.res),     # front
            (self.res * 2, self.res), # right
            (self.res * 3, self.res), # back
            (self.res, self.res * 2)  # bottom
        ]

        for face, pos in zip(faces, positions):
            cubemap.paste(face, pos)
        
        cubemap.save(filepath, format='PNG', optimize=True)
        print(f'Exported cubemap from {self.center}: {filepath}')


    def rotate(self, rotmat):
        
        assert rotmat.shape == (6, 6)
        self.directions = rotmat @ self.directions


if __name__ == '__main__':

    import argparse
    parser = argparse.ArgumentParser(description='Bake light probes from a Gaussian Splat PLY file (gsplat backend)')
    parser.add_argument('--ply_file', required=True, help='Path to the input PLY file')
    parser.add_argument('--output_dir', required=True, help='Directory to write cubemap PNGs and JSON')
    parser.add_argument('--n_per_axis', type=int, default=10, help='Light probe grid density per axis (default: 10)')
    parser.add_argument('--overlap', type=float, default=0, help='Cubemap face overlap in degrees (default: 0)')
    args = parser.parse_args()

    scene_name = os.path.splitext(os.path.basename(args.ply_file))[0]
    scene = Scene(scene_name, ply_path=args.ply_file, n_per_axis=args.n_per_axis, overlap=args.overlap)
    scene.bake(folder=args.output_dir)