#!/usr/bin/env python
"""
Simple TIGRE Raw Projection Processor
=====================================
This script processes raw projection files (.raw) and performs CT reconstruction.

Usage:
    1. Set the DATA_DIR path to your directory containing .raw files
    2. Configure the detector dimensions (DETECTOR_HEIGHT, DETECTOR_WIDTH)
    3. Configure geometry parameters if needed
    4. Run: python process_raw_projections.py
"""

import os
import numpy as np
import tigre
import tigre.algorithms as algs
from pathlib import Path
from tqdm import tqdm

# =============================================================================
# CONFIGURATION - MODIFY THESE SETTINGS
# =============================================================================

# Path to directory containing your .raw projection files
DATA_DIR = "/path/to/your/raw/files"

# Detector dimensions (in pixels)
DETECTOR_HEIGHT = 512  # Number of rows (Y direction)
DETECTOR_WIDTH = 512   # Number of columns (X direction)

# Data type of raw files (common options: 'uint16', 'uint8', 'float32')
DATA_TYPE = 'uint16'

# White level for normalization (maximum intensity value)
# For uint16: typically 65535 (2^16 - 1)
# For uint8: typically 255 (2^8 - 1)
WHITE_LEVEL = 65535

# Apply log transformation (Beer-Lambert law)
APPLY_LOG_TRANSFORM = True

# File naming pattern (use glob pattern)
FILE_PATTERN = "*.raw"  # e.g., "projection_*.raw", "*.raw", "proj_????.raw"

# Output directory for results
OUTPUT_DIR = "./reconstruction_results"

# Geometry parameters (distances in mm)
GEO_CONFIG = {
    'DSD': 1536,           # Distance Source to Detector (mm)
    'DSO': 1000,           # Distance Source to Origin (mm)
    'detector_pixel_size': [0.8, 0.8],  # Pixel size in mm [height, width]
    'voxel_count': [256, 256, 256],     # Reconstruction volume [Z, Y, X]
    'voxel_size_mm': [256, 256, 256],   # Volume size in mm [Z, Y, X]
}

# Angle configuration
ANGLE_CONFIG = {
    'start': 0,           # Starting angle (degrees)
    'end': 360,           # Ending angle (degrees)
    'total_projections': None,  # Total number of projections (auto-detect if None)
}

# Reconstruction algorithm ('FDK', 'SART', 'CGLS', 'OSSART')
RECON_ALGORITHM = 'FDK'

# Algorithm-specific parameters
ALGO_PARAMS = {
    'SART': {'iterations': 50},
    'OSSART': {'iterations': 50, 'blocksize': 20},
    'CGLS': {'iterations': 50},
}

# =============================================================================
# FUNCTIONS
# =============================================================================

def setup_geometry(detector_shape):
    """
    Set up TIGRE geometry based on configuration.

    Parameters:
        detector_shape: tuple (height, width) of detector in pixels

    Returns:
        geo: TIGRE geometry object
    """
    geo = tigre.geometry()

    # Detector parameters
    geo.nDetector = np.array([detector_shape[0], detector_shape[1]])
    geo.dDetector = np.array(GEO_CONFIG['detector_pixel_size'])
    geo.sDetector = geo.nDetector * geo.dDetector

    # Image/Volume parameters
    geo.nVoxel = np.array(GEO_CONFIG['voxel_count'])
    geo.sVoxel = np.array(GEO_CONFIG['voxel_size_mm'])
    geo.dVoxel = geo.sVoxel / geo.nVoxel

    # Distance parameters
    geo.DSD = GEO_CONFIG['DSD']
    geo.DSO = GEO_CONFIG['DSO']

    # Offset parameters
    geo.offOrigin = np.array([0, 0, 0])
    geo.offDetector = np.array([0, 0])

    # Optional parameters
    geo.COR = 0
    geo.rotDetector = np.array([0, 0, 0])
    geo.accuracy = 0.5
    geo.mode = "cone"

    return geo


def load_raw_projections(data_dir, detector_shape, data_type, pattern="*.raw"):
    """
    Load raw projection files from directory.

    Parameters:
        data_dir: Path to directory containing .raw files
        detector_shape: tuple (height, width) of detector in pixels
        data_type: numpy data type (e.g., 'uint16')
        pattern: File pattern to match

    Returns:
        projections: numpy array of shape [num_projections, height, width]
        file_list: list of loaded file names
    """
    # Find all raw files matching pattern
    data_path = Path(data_dir)
    raw_files = sorted(data_path.glob(pattern))

    if not raw_files:
        raise FileNotFoundError(f"No files matching '{pattern}' found in {data_dir}")

    print(f"Found {len(raw_files)} raw files")

    # Initialize projection array
    num_projections = len(raw_files)
    projections = np.zeros([num_projections, detector_shape[0], detector_shape[1]],
                          dtype=np.float32)

    # Load each projection
    print("Loading projection files...")
    for i, file_path in enumerate(tqdm(raw_files)):
        # Read raw binary data
        image = np.fromfile(file_path, dtype=data_type)

        # Check if file size matches expected dimensions
        expected_size = detector_shape[0] * detector_shape[1]
        if image.size != expected_size:
            print(f"\nWarning: File {file_path.name} has {image.size} elements, "
                  f"expected {expected_size}")
            print(f"Attempting to reshape anyway...")

        # Reshape to detector dimensions
        try:
            image = image.reshape(detector_shape)
        except ValueError as e:
            print(f"\nError reshaping {file_path.name}: {e}")
            print(f"Skipping this file...")
            continue

        # Convert to float32
        image = image.astype(np.float32)

        # Apply log transformation (Beer-Lambert law) if requested
        if APPLY_LOG_TRANSFORM:
            # Avoid log(0) by adding small epsilon
            image = np.clip(image, 1e-6, None)
            projections[i, :, :] = -np.log(image / float(WHITE_LEVEL))
        else:
            projections[i, :, :] = image

    file_list = [f.name for f in raw_files]
    return projections, file_list


def generate_angles(num_projections):
    """
    Generate projection angles.

    Parameters:
        num_projections: Number of projections

    Returns:
        angles: numpy array of angles in radians
    """
    if ANGLE_CONFIG['total_projections'] is not None:
        num_angles = ANGLE_CONFIG['total_projections']
    else:
        num_angles = num_projections

    start_deg = ANGLE_CONFIG['start']
    end_deg = ANGLE_CONFIG['end']

    # Convert to radians
    angles = np.linspace(start_deg, end_deg, num_angles, endpoint=False) * np.pi / 180

    return angles


def perform_reconstruction(projections, geo, angles, algorithm='FDK'):
    """
    Perform CT reconstruction using specified algorithm.

    Parameters:
        projections: numpy array of projections
        geo: TIGRE geometry object
        angles: numpy array of angles
        algorithm: reconstruction algorithm name

    Returns:
        img: reconstructed 3D volume
    """
    print(f"\nPerforming {algorithm} reconstruction...")

    if algorithm.upper() == 'FDK':
        img = algs.fdk(projections, geo, angles)

    elif algorithm.upper() == 'SART':
        niter = ALGO_PARAMS['SART']['iterations']
        img = algs.sart(projections, geo, angles, niter)

    elif algorithm.upper() == 'OSSART':
        niter = ALGO_PARAMS['OSSART']['iterations']
        blocksize = ALGO_PARAMS['OSSART']['blocksize']
        img = algs.ossart(projections, geo, angles, niter, blocksize=blocksize)

    elif algorithm.upper() == 'CGLS':
        niter = ALGO_PARAMS['CGLS']['iterations']
        img = algs.cgls(projections, geo, angles, niter)

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    return img


def save_results(img, output_dir, projections=None):
    """
    Save reconstruction results.

    Parameters:
        img: reconstructed 3D volume
        output_dir: directory to save results
        projections: optional projection data to save
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save reconstructed volume as numpy array
    volume_path = os.path.join(output_dir, "reconstructed_volume.npy")
    np.save(volume_path, img)
    print(f"\nSaved reconstructed volume to: {volume_path}")

    # Save middle slices as images
    try:
        import matplotlib.pyplot as plt

        # Get middle slices
        mid_z = img.shape[0] // 2
        mid_y = img.shape[1] // 2
        mid_x = img.shape[2] // 2

        # Create figure with three slices
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # XY slice (axial)
        axes[0].imshow(img[mid_z, :, :], cmap='gray')
        axes[0].set_title(f'XY Slice (Z={mid_z})')
        axes[0].axis('off')

        # XZ slice (coronal)
        axes[1].imshow(img[:, mid_y, :], cmap='gray')
        axes[1].set_title(f'XZ Slice (Y={mid_y})')
        axes[1].axis('off')

        # YZ slice (sagittal)
        axes[2].imshow(img[:, :, mid_x], cmap='gray')
        axes[2].set_title(f'YZ Slice (X={mid_x})')
        axes[2].axis('off')

        plt.tight_layout()
        slice_path = os.path.join(output_dir, "reconstruction_slices.png")
        plt.savefig(slice_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved slice images to: {slice_path}")

        # Save a projection preview if available
        if projections is not None and projections.shape[0] > 0:
            mid_proj = projections.shape[0] // 2
            plt.figure(figsize=(8, 8))
            plt.imshow(projections[mid_proj, :, :], cmap='gray')
            plt.title(f'Projection {mid_proj}/{projections.shape[0]}')
            plt.axis('off')
            proj_path = os.path.join(output_dir, "sample_projection.png")
            plt.savefig(proj_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved sample projection to: {proj_path}")

    except ImportError:
        print("\nMatplotlib not available. Skipping image visualization.")
        print("Install matplotlib to generate preview images: pip install matplotlib")


def print_info(projections, geo, angles):
    """Print information about loaded data and geometry."""
    print("\n" + "="*60)
    print("DATA INFORMATION")
    print("="*60)
    print(f"Projection shape: {projections.shape}")
    print(f"  - Number of projections: {projections.shape[0]}")
    print(f"  - Detector height: {projections.shape[1]} pixels")
    print(f"  - Detector width: {projections.shape[2]} pixels")
    print(f"  - Data range: [{projections.min():.6f}, {projections.max():.6f}]")
    print(f"\nAngle range: [{angles.min()*180/np.pi:.2f}°, {angles.max()*180/np.pi:.2f}°]")
    print(f"Number of angles: {len(angles)}")

    print("\n" + "="*60)
    print("GEOMETRY INFORMATION")
    print("="*60)
    print(f"Detector pixels: {geo.nDetector}")
    print(f"Detector size (mm): {geo.sDetector}")
    print(f"Pixel size (mm): {geo.dDetector}")
    print(f"\nVolume voxels: {geo.nVoxel}")
    print(f"Volume size (mm): {geo.sVoxel}")
    print(f"Voxel size (mm): {geo.dVoxel}")
    print(f"\nDSD (mm): {geo.DSD}")
    print(f"DSO (mm): {geo.DSO}")
    print("="*60 + "\n")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main execution function."""

    print("="*60)
    print("TIGRE Raw Projection Processor")
    print("="*60)

    # Validate data directory
    if not os.path.isdir(DATA_DIR):
        print(f"\nError: Data directory not found: {DATA_DIR}")
        print("\nPlease set DATA_DIR in the script to your directory containing .raw files")
        return

    try:
        # Setup geometry
        detector_shape = (DETECTOR_HEIGHT, DETECTOR_WIDTH)
        geo = setup_geometry(detector_shape)

        # Load projections
        projections, file_list = load_raw_projections(
            DATA_DIR, detector_shape, DATA_TYPE, FILE_PATTERN
        )

        # Generate angles
        angles = generate_angles(projections.shape[0])

        # Print information
        print_info(projections, geo, angles)

        # Perform reconstruction
        img = perform_reconstruction(projections, geo, angles, RECON_ALGORITHM)

        # Save results
        save_results(img, OUTPUT_DIR, projections)

        print("\n" + "="*60)
        print("PROCESSING COMPLETE!")
        print("="*60)
        print(f"Reconstructed volume shape: {img.shape}")
        print(f"Results saved to: {OUTPUT_DIR}")

    except Exception as e:
        print(f"\nError during processing: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()
