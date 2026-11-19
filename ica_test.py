import sys
import seas
import numpy as np
import tifffile as tif
import matplotlib.pyplot as plt
from seas.ica import Input, Config, rebuild_residuals

TEST_BRANCH="ica-refactor"
TEST_VIDEO="/QRISdata/Q5451/derivatives/sub-201_species-ftd_id-U2631h_age-P34/ses-01_date-20260605/funcimg/sub-201_ses-01_age-P34_rec-baseline_run-01_comp-014_crop-LH_video-dfof.tif"
TEST_FPS=7.5
TEST_MASK="/QRISdata/Q5451/derivatives/sub-201_species-ftd_id-U2631h_age-P34/ses-01_date-20260605/funcimg/sub-201_ses-01_age-P34_rec-baseline_run-01_comp-014_crop-LH_image-cropmask.tif"
TEST_MAXITER=1000
TEST_OUTPATH=f"/scratch/user/s4296607/sub-201_ses-01_age-P34_rec-baseline_run-01_comp-014_crop-LH_ica-test_branch-{TEST_BRANCH}.hdf5"
TEST_ALGO="fastica"


def load_data(video: str, fps: float, mask: str) -> Input:
    # Load video and mask data
    try:
        video_data = tif.imread(video)
        print(f"Video is Type: {type(video_data)} \nShape: {video_data.shape}")
        t = video_data.shape[0]
        if t > 9200:
            print(f"Video frames is: {t}")
            print(f"Video is a 1300s recording, calculating 50s buffer @ {fps}fps.")
            buffer_frames = int(50*fps)
            print(f"Clipping ends by {buffer_frames} frames.")
            video_data = video_data[buffer_frames : t-buffer_frames]
            t_new = video_data.shape[0]
            print(f"New video frames is: {t_new}")
    except FileNotFoundError:
        print('File not found', flush=True)
    try:
        mask_data = tif.imread(mask)
        print(f"Mask is Type: {type(mask_data)} \nShape: {mask_data.shape}")
        binary_mask = (mask_data > 0).astype(int)
        print(f"Unique values: {np.unique(binary_mask)}") # NO SNEAKY FLOATS
    except FileNotFoundError:
        print('Mask not found', flush=True)

    # Prep shape and vidvec
    t, y, x = video_data.shape
    print("Original video shape: (t, y, x) =", (t, y, x))
    shape = (t, y, x) 
    print(f"Shape of the original video: {shape} as {type(shape)}") 
    vidvec = video_data.reshape(t, x*y).T
    
    return Input(vidvec, shape, binary_mask)


def load_data_master(video, fps, mask):
        # Original load_data from succinct_pyseas
        try:
            video_data = tif.imread(video)  # Load the video data using tifffile
            print(f"Video is Type: {type(video_data)} \nShape: {video_data.shape}") # Check array shape
            t = video_data.shape[0]
            if t > 9200:
                print(f"Video frames is: {t}")
                print(f"Video is a 1300s recording, calculating 50s buffer @ {fps}fps.")
                buffer_frames = 50*fps
                print(f"Clipping ends by {buffer_frames} frames.")
                video_data = video_data[buffer_frames : t-buffer_frames]
                t_new = video_data.shape[0]
                print(f"New video frames is: {t_new}")
        except FileNotFoundError:
            print('File not found', flush=True)
        try:
            mask_data = tif.imread(mask) # Load the mask data using tifffile
            print(f"Mask is Type: {type(mask_data)} \nShape: {mask_data.shape}") # Check array shape
            binary_mask = (mask_data > 0).astype(int) # Ensure mask format is binary
            print(f"Unique values: {np.unique(binary_mask)}") # make sure no sneaky floats, must be int 0 1
        except FileNotFoundError:
            print('Mask not found', flush=True)

        # Original preprocessing from succinct_pyseas
        t, y, x = video_data.shape # Extract video dimensions
        print("Original video shape: (t, y, x) =", (t, y, x))
        shape = (t, y, x) # Store video dimensions
        print(f"Shape of the original video: {shape} as {type(shape)}") # Implementation of type() within class?
        vidvec = video_data.reshape(t, x*y).T # Reshape video
        print("Vector dimensions (should be (x*y, t)): " + str(vidvec.shape))
        
        return vidvec, shape, binary_mask


def run_ica_master(vidvec, shape, roimask, max_iter) -> dict:
    components = seas.ica.project(
            vector=vidvec, 
            shape=shape, 
            roimask=roimask,
            calc_residuals=False,
            max_iter=max_iter,
            )

    return components


def run_ica(input: Input, config: Config) -> dict:
    components = seas.ica.project(input, config)
    
    return components


def calculate_domain_map(components) -> dict:
    domain_map = seas.domains.get_domain_map(components, map_only=False)
    components.update(domain_map)

    return components


def save_data(components: dict, outpath: str) -> None:
    f = seas.hdf5manager(outpath)
    f.save(components)


def save_video(video_data: np.ndarray, outpath: str) -> None:
     tif.imwrite(outpath, video_data.astype(np.float32), imagej=True)


def main(video, fps, max_iter, mask, outpath, test_projector) -> None:
    print(f'Running ica test with branch: {TEST_BRANCH}')
    match TEST_BRANCH:
        case "ica-refactor":
            input = load_data(video, fps, mask)
            config = Config(n_components=None,
                            calc_residuals=False,
                            crop_excess_noise=True, 
                            max_iter=max_iter,
                            projector=test_projector,
                            estimator='svd',
                            )
            print(f'Running ICA test with projector: {test_projector}')
            components = run_ica(input, config)
        case "master":
            vidvec, shape, binary_mask = load_data_master(video, fps, mask)
            print('Running ICA test with default algo (FastICA)')
            components = run_ica_master(vidvec, shape, binary_mask, max_iter)
    #components = calculate_domain_map(components)
    #residuals = rebuild_residuals(input, components)
    save_data(components, outpath)
    #residuals_path = outpath.replace("ica-initial", "ica-residuals")
    #save_video(residuals, residuals_path)


if __name__ == '__main__':
    video = TEST_VIDEO
    fps = TEST_FPS
    max_iter = TEST_MAXITER
    mask = TEST_MASK
    outpath = TEST_OUTPATH
    test_projector=TEST_ALGO
    
    main(video, fps, max_iter, mask, outpath, test_projector)