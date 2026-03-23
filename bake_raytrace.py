import torch
import numpy as np
import os
from pathlib import Path
import cv2
from tqdm import tqdm
import math
from omegaconf import OmegaConf
from PIL import Image
import json

# Import MixtureOfGaussians
from threedgrut.model.model import MixtureOfGaussians

# Define camera model for generating view directions
class PerspectiveCamera:
    """Camera implementation for rendering"""
    def __init__(self, world_view_transform, camera_center, width, height, 
                 FoVx, FoVy, Px=0.0, Py=0.0, z_near=0.01, z_far=1000.0):
        self.world_view_transform = world_view_transform  # Camera-to-world transform
        self.camera_center = camera_center
        self.width = width
        self.height = height
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.Px = Px
        self.Py = Py
        self.z_near = z_near
        self.z_far = z_far
        
    def to(self, device):
        """Move tensors to specified device"""
        self.world_view_transform = self.world_view_transform.to(device)
        self.camera_center = self.camera_center.to(device)
        return self


class LightProbe:
    """Light probe for generating cubemaps"""
    
    def __init__(self, center, resolution=800):
        """Initialize a light probe at the given center position"""
        self.center = torch.tensor(center, dtype=torch.float32)
        self.resolution = resolution
        
        # Define the 6 camera directions for a proper cubemap
        # Each tuple is (direction, up_vector)
        self.directions = [
            ([0, 1, 0], [0, 0, 1]),    # Top
            ([1, 0, 0], [0, -1, 0]),   # Left
            ([0, 0, 1], [0, -1, 0]),   # Front
            ([-1, 0, 0], [0, -1, 0]),  # Right
            ([0, 0, -1], [0, -1, 0]),  # Back
            ([0, -1, 0], [0, 0, -1]),  # Bottom
        ]
    
    def get_cameras(self):
        """Get a list of cameras for the six cubemap faces"""
        cameras = []
        
        for direction, up in self.directions:
            # Compute orthogonal vectors to define camera
            direction = torch.tensor(direction, dtype=torch.float32)
            up = torch.tensor(up, dtype=torch.float32)
            
            right = torch.cross(direction, up)
            right = right / torch.norm(right)
            
            up = torch.cross(right, direction)
            up = up / torch.norm(up)
            
            # Set Camera-to-World transformation matrix
            c2w = torch.eye(4)
            c2w[:3, 0] = right
            c2w[:3, 1] = up
            c2w[:3, 2] = direction
            c2w[:3, 3] = self.center
            
            # Create camera with 90-degree FOV for proper cubemap faces
            camera = PerspectiveCamera(
                world_view_transform=c2w,
                camera_center=self.center,
                width=self.resolution,
                height=self.resolution,
                FoVx=np.pi/2,  # 90 degrees horizontal FOV
                FoVy=np.pi/2,  # 90 degrees vertical FOV
                z_near=0.01,
                z_far=1000.0
            )
            
            cameras.append(camera)
        
        return cameras
    
    def create_cubemap(self, images, output_path):
        """Create and save a cubemap from the six face images"""
        # Create a new image with space for all 6 faces in a cross layout
        cubemap = Image.new('RGB', (self.resolution * 4, self.resolution * 3))
        
        # Define positions for each face in the cubemap layout
        # Order: top, left, front, right, back, bottom
        positions = [
            (self.resolution, 0),            # top
            (0, self.resolution),            # left
            (self.resolution, self.resolution),     # front
            (self.resolution * 2, self.resolution), # right
            (self.resolution * 3, self.resolution), # back
            (self.resolution, self.resolution * 2)  # bottom
        ]
        
        # Process each image and paste it into the cubemap
        faces = []
        for img_array in images:
            # Convert numpy array to PIL Image
            img_array = (img_array * 255).clip(0, 255).astype(np.uint8)
            face_img = Image.fromarray(img_array)
            faces.append(face_img)
        
        # Paste each face into the cubemap at the correct position
        for face, pos in zip(faces, positions):
            cubemap.paste(face, pos)
        
        # Save the cubemap
        cubemap.save(output_path, format='PNG', optimize=True)
        print(f'Saved cubemap to {output_path}')
        
        return cubemap


def create_default_config(ply_file_path):
    """Create a default configuration that includes all required fields"""
    conf = OmegaConf.create({
        "path": ply_file_path,
        "experiment_name": "",
        "out_dir": "./runs",
        
        "dataset": {
            "type": "colmap",
            "downsample_factor": 1
        },
        
        "model": {
            "strategy": "GSStrategy",
            "density_activation": "sigmoid",
            "scale_activation": "exp",
            "default_density": 0.1,
            "optimize_density": True,
            "optimize_features_albedo": True,
            "optimize_features_specular": True,
            "optimize_position": True,
            "optimize_rotation": True,
            "optimize_scale": True,
            "bvh_update_frequency": 1,
            
            "progressive_training": {
                "feature_type": "sh",
                "init_n_features": 0,
                "max_n_features": 3,
                "increase_frequency": 1000,
                "increase_step": 1
            },
            
            "density_decay": {
                "gamma": 0.99,
                "start_iteration": -1,
                "end_iteration": -1,
                "frequency": 50
            },
            
            "background": {
                "name": "background-color",
                "color": "black"
            },
            
            "print_stats": True,
            
            "densify": {
                "params": "positions",
                "frequency": 300,
                "start_iteration": 500,
                "end_iteration": 15000,
                "clone_grad_threshold": 0.0002,
                "split_grad_threshold": 0.0002,
                "relative_size_threshold": 0.01,
                "split": {
                    "n_gaussians": 2
                },
                "share_density": False
            },
            
            "prune": {
                "frequency": 100,
                "start_iteration": 500,
                "end_iteration": 15000,
                "density_threshold": 0.01
            },
            
            "prune_weight": {
                "frequency": 100,
                "start_iteration": -1,
                "end_iteration": -1,
                "weight_threshold": 0.5
            },
            
            "prune_scale": {
                "frequency": 100,
                "start_iteration": -1,
                "end_iteration": -1,
                "threshold": 1.0
            },
            
            "reset_density": {
                "frequency": 3000,
                "start_iteration": 0,
                "end_iteration": 15000,
                "new_max_density": 0.01
            }
        },
        
        "render": {
            "method": "3dgrt",
            "pipeline_type": "reference",
            "backward_pipeline_type": "referenceBwd",
            "particle_kernel_degree": 4,
            "particle_kernel_density_clamping": True,
            "particle_kernel_min_response": 0.0113,
            "particle_kernel_min_alpha": 1.0/255.0,
            "particle_kernel_max_alpha": 0.99,
            "particle_radiance_sph_degree": 3,
            "primitive_type": "instances",
            "min_transmittance": 0.001,
            "max_consecutive_bvh_update": 15,
            "enable_normals": False,
            "enable_hitcounts": True,
            "enable_kernel_timings": True,
            
            "splat": {
                "rect_bounding": True,
                "tight_opacity_bounding": True,
                "tile_based_culling": True,
                "n_rolling_shutter_iterations": 5,
                "ut_alpha": 1.0,
                "ut_beta": 2.0,
                "ut_kappa": 0.0,
                "ut_in_image_margin_factor": 0.1,
                "ut_require_all_sigma_points_valid": False,
                "k_buffer_size": 0,
                "global_z_order": True
            }
        }
    })
    
    return conf


class PLYModelLoader:
    def __init__(self, ply_file_path, output_path="output", default_resolution=(1920, 1080)):
        """Initialize with a PLY file path"""
        self.ply_file_path = ply_file_path
        self.output_path = output_path
        self.width, self.height = default_resolution
        self.scene_name = Path(ply_file_path).stem
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model
        self.model = self._init_model(ply_file_path)
    
    def _init_model(self, ply_file_path):
        """Initialize the MixtureOfGaussians model with the PLY file"""
        os.makedirs(self.output_path, exist_ok=True)
        
        # Create a complete default config
        conf = create_default_config(ply_file_path)
        print(f"Loading PLY file: {ply_file_path}")
        
        # Initialize model
        try:
            model = MixtureOfGaussians(conf)
            model.init_from_ply(ply_file_path, init_model=False)
            if model.positions.shape == 0:
                model.init_from_pretrained_point_cloud(ply_file_path, init_model=False)
            print(f"Successfully initialized MixtureOfGaussians model with {len(model.positions)} gaussians")
            return model
        except Exception as e:
            print(f"Error initializing model: {str(e)}")
            raise
    
    def get_scene_bounds(self):
        """Get the bounds of the scene"""
        positions = self.model.positions.detach()
        min_bounds = positions.min(dim=0)[0].cpu().numpy()
        max_bounds = positions.max(dim=0)[0].cpu().numpy()
        return min_bounds, max_bounds
    
    def get_scene_center(self):
        """Get the center of the scene"""
        positions = self.model.positions.detach()
        center = (positions.max(dim=0)[0] + positions.min(dim=0)[0]) / 2
        return center.cpu().numpy()

    def generate_light_probes(self, n_per_axis=10, buffer=0.1, resolution=800, custom_bounds=None):
        """Generate light probes in a grid throughout the scene"""
        # Get the positions of all gaussians
        positions = self.model.positions.detach().cpu().numpy()
        
        # Calculate the scene bounds
        if custom_bounds is None:
            min_bounds = positions.min(axis=0)
            max_bounds = positions.max(axis=0)
        else:
            min_bounds, max_bounds = custom_bounds
        
        # Add buffer around the bounds
        padding = buffer * np.abs(max_bounds - min_bounds)
        min_bounds -= padding
        max_bounds += padding
        
        # Handle n_per_axis as either a single value or a tuple of three values
        if isinstance(n_per_axis, int):
            x_per = y_per = z_per = n_per_axis
        else:
            assert len(n_per_axis) == 3
            x_per, y_per, z_per = n_per_axis
        
        # Create evenly spaced coordinates along each axis
        x = np.linspace(min_bounds[0], max_bounds[0], x_per)
        y = np.linspace(min_bounds[1], max_bounds[1], y_per)
        z = np.linspace(min_bounds[2], max_bounds[2], z_per)
        
        # Create 3D grid of points
        x, y, z = np.meshgrid(x, y, z, indexing='ij')
        points = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)
        
        # Create a light probe for each point
        probes = [LightProbe(pt, resolution=resolution) for pt in points]
        print(f"Generated {len(probes)} light probes in a {x_per}x{y_per}x{z_per} grid")
        
        return probes, min_bounds, max_bounds
    
    def render_probe(self, probe, renderer=None):
        """Render views for a single light probe"""
        # Get the six cameras for the cubemap faces
        cameras = probe.get_cameras()
        if self.device.type == 'cuda':
            cameras = [cam.to(self.device) for cam in cameras]
        
        # Render the six views using the render function
        images = render(self.model, cameras, 
                       max_prim_slice=1024, 
                       rnd_sample=2, 
                       supersampling=(2, 2), 
                       white_background=False)
        
        return images
    
    def bake_probes(self, probes, output_dir, scene_name=None):
        """Bake all probes to cubemaps and save them to disk"""
        if scene_name is None:
            scene_name = self.scene_name
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # List to store probe data for the JSON output
        probe_data = []
        
        # Process each probe
        for i, probe in tqdm(enumerate(probes), total=len(probes), desc="Baking probes"):
            # Generate a filename for the cubemap
            filename = f"{scene_name}_{i}.png"
            output_path = os.path.join(output_dir, filename)
            
            # Render the six views for this probe
            images = self.render_probe(probe)
            
            # Create and save the cubemap
            probe.create_cubemap(images, output_path)
            
            # Add probe info to the data list
            probe_info = {
                "index": i,
                "position": [float(coord) for coord in probe.center.cpu().numpy()],
                "cubemap": f"Assets/ProbeData/Cubemaps/{filename}"
            }
            probe_data.append(probe_info)
        
        # Save the probe data to a JSON file
        json_path = os.path.join(output_dir, f"{scene_name}_probe_data.json")
        with open(json_path, 'w') as f:
            json.dump({"probes": probe_data}, f, indent=4)
        
        print(f"Saved probe data to {json_path}")
        return probe_data


def render(model, cameras, max_prim_slice=1024, rnd_sample=2, supersampling=(2, 2), white_background=False):
    """
    Render views using the model and cameras.
    This implementation uses the MixtureOfGaussians model to render the views.
    
    Args:
        model: MixtureOfGaussians model
        cameras: List of PerspectiveCamera objects
        max_prim_slice: Maximum number of primitives to render at once
        rnd_sample: Number of random samples per pixel
        supersampling: Supersampling factor (width, height)
        white_background: Whether to use a white background
        
    Returns:
        List of rendered images as numpy arrays
    """
    images = []
    device = model.device
    
    # Make sure the acceleration structure is built
    model.build_acc(rebuild=False)
    
    # Set the background color
    if white_background:
        bg_color = torch.tensor([1.0, 1.0, 1.0], device=device)
    else:
        bg_color = torch.tensor([0.0, 0.0, 0.0], device=device)
    
    # Render each camera view
    for camera in cameras:
        # Calculate the image size
        W = camera.width
        H = camera.height
        
        # Create camera rays
        c2w = camera.world_view_transform
        
        # Compute the camera rays
        i, j = torch.meshgrid(
            torch.linspace(0, W - 1, W),
            torch.linspace(0, H - 1, H),
            indexing='ij'
        )
        
        # Calculate ray directions in camera space
        FoVx = camera.FoVx
        FoVy = camera.FoVy
        
        # Calculate the pixel centers in NDC space (-1 to 1)
        x = (2 * (i.t() + 0.5) / W - 1) * math.tan(FoVx / 2)
        y = (2 * (j.t() + 0.5) / H - 1) * math.tan(FoVy / 2)
        
        # Create ray directions
        rays_d = torch.stack(
            [x.reshape(-1), -y.reshape(-1), -torch.ones_like(x.reshape(-1))], 
            dim=-1
        ).to(device)
        
        # Transform ray directions to world space
        rot = c2w[:3, :3].to(device)
        rays_d = torch.matmul(rays_d, rot.T)
        rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        
        # Ray origins (camera center, same for all rays)
        rays_o = camera.camera_center.expand(rays_d.shape[0], 3).to(device)
        
        # Create a batch for the model
        from threedgrut.datasets.protocols import Batch
        
        # Reshape rays to match the expected format [B, H, W, 3]
        rays_o_reshaped = rays_o.reshape(1, H, W, 3)
        rays_d_reshaped = rays_d.reshape(1, H, W, 3)

        # Single transformation matrix
        T_to_world = torch.eye(4, dtype=torch.float32, device=device)[None]  # [1, 4, 4]

        # Create batch
        batch = Batch(
            T_to_world=T_to_world,
            rays_ori=rays_o_reshaped,
            rays_dir=rays_d_reshaped
        )

        # Forward pass
        with torch.no_grad():
            output = model(batch)

        # Get RGB values
        img = output['pred_rgb'][0]
        
        # Convert to numpy
        img_np = img.cpu().numpy()
        images.append(img_np)
    
    return images


# Main block with hardcoded paths - just hit F5 to run
import argparse
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Process PLY file')
    parser.add_argument('--ply_file', default='hotdog/hotdog_ns.ply',
                        help='Path to PLY file (default: hotdog/hotdog_ns.ply)')
    parser.add_argument('--n_per_axis', type=int, default=5,
                        help='Number per axis (default: 5)')
    parser.add_argument('--cubemap_resolution', '--res', type=int, default=800,
                        help='Cubemap resolution (default: 800)')
    
    args = parser.parse_args()
    
    # Your existing code using the arguments
    print(f"Processing {args.ply_file} with {args.n_per_axis} per axis and {args.cubemap_resolution} resolution")
    

    PLY_FILE_PATH = os.path.join('data', 'splats', args.ply_file)
    OUTPUT_PATH = os.path.join('data', 'cubemaps', os.path.basename(args.ply_file))
    
    # Initialize the model loader
    loader = PLYModelLoader(PLY_FILE_PATH, OUTPUT_PATH)
    
    # Print information about the model
    num_gaussians = len(loader.model.positions)
    print(f"Model contains {num_gaussians} gaussians")
    
    # Get scene center and bounds for informational purposes
    scene_center = loader.get_scene_center()
    min_bounds, max_bounds = loader.get_scene_bounds()
    print(f"Scene center: {scene_center}")
    print(f"Scene bounds: {min_bounds} to {max_bounds}")
    
    # Generate light probes in a grid (adjust density based on scene size)
    probes, min_bounds, max_bounds = loader.generate_light_probes(
        n_per_axis=args.n_per_axis,  # Adjust based on your needs (5 creates 125 probes)
        buffer=0.1,    # Buffer around the scene bounds
        resolution=args.cubemap_resolution # Resolution of each face
    )
    print(f"Generated {len(probes)} probes in the scene bounds")
    
    # Bake all probes to cubemaps
    probe_data = loader.bake_probes(probes, OUTPUT_PATH)
    print(f"Baked {len(probe_data)} probes to cubemaps in {OUTPUT_PATH}")