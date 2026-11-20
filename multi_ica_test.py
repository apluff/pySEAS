import sys
import seas
import numpy as np
import tifffile as tif
from seas.ica import Input, Config 


def load_data(video: np.ndarray, 
              mask: np.ndarray,
              fps: float, 
              dfof_window_sec: float,
              ) -> Input:
    # Load video and mask data
    try:
        video_data = tif.imread(video)
        print(f"Video is Type: {type(video_data)} \nShape: {video_data.shape}")
        video_data = clip_dfof_buffer(video_data, fps, dfof_window_sec)
    except FileNotFoundError:
        print('File not found')
    try:
        mask_data = tif.imread(mask)
        print(f"Mask is Type: {type(mask_data)} \nShape: {mask_data.shape}")
        binary_mask = (mask_data > 0).astype(int)
        print(f"Unique values: {np.unique(binary_mask)}") # NO SNEAKY FLOATS
    except FileNotFoundError:
        print('Mask not found')

    # Prep shape and vidvec
    t, y, x = video_data.shape
    print("Original video shape: (t, y, x) =", (t, y, x))
    shape = (t, y, x) 
    print(f"Shape of the original video: {shape} as {type(shape)}")
    vidvec = video_data.reshape(t, x*y).T
    
    return Input(vidvec, shape, binary_mask)


def clip_dfof_buffer(video_data: np.ndarray, 
                     fps: float,
                     dfof_window_sec: float,
                     ) -> np.ndarray:
    t = video_data.shape[0]
    print(f"Video frames is: {t}")
    print("THIS SCRIPT CLIPS VIDEOS TO ACCOUNT FOR THE DFOF WINDOW.") 
    print(f"Calculating {dfof_window_sec/2}s buffer @ {fps}fps.")
    buffer_frames = int(dfof_window_sec*fps/2)
    print(f"Clipping ends by {buffer_frames} frames.")
    clipped_data = video_data[buffer_frames : t-buffer_frames]
    t_new = video_data.shape[0]
    print(f"New video frames is: {t_new}")

    return clipped_data


def run_ica(input: Input, config: Config) -> dict:
    components = seas.ica.project(input, config)
    domains = seas.domains.get_domain_map(
            components,
            apply_filter_mean=False, 
            map_only=False
            )
    components.update(domains)

    return components


def save_data(components: dict, outpath: str) -> None:
    f = seas.hdf5manager(outpath)
    f.save(components)


def main(video, mask, fps, dfof_window_sec, max_iter, outpath, seed, algo) -> None:
    input = load_data(video, mask, fps, dfof_window_sec)
    config = Config(n_components=None,
            calc_residuals=False,
            crop_excess_noise=True, 
            max_iter=max_iter,
            projector=algo,
            estimator='svd',
            random_state=seed,
            random_init=True,
            )
    components = run_ica(input, config)
    save_data(components, outpath)


if __name__ == '__main__':
    video = sys.argv[1]
    mask = sys.argv[2]
    fps = float(sys.argv[3])
    dfof_window_sec = float(sys.argv[4])
    max_iter = int(sys.argv[5]) # Max iterations for ICA
    outpath = sys.argv[6]
    seed = int(sys.argv[7])
    algo = sys.argv[8]
    
    main(video, mask, fps, dfof_window_sec, max_iter, outpath, seed, algo)
