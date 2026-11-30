import os
import numpy as np
import seas.hdf5manager
from seas.ica import unflip_components, normalise_components, apply_dynamic_thresholds
from seas.cnmf import run_cnmf

TEST_DIR="/scratch/user/s4296607/"
TEST_INPATH = (TEST_DIR + 
    "sub-146_ses-02_age-P39_rec-baseline_run-01_comp-019_crop-LH_ica-filtered_algo-picard_n-100.hdf5")
TEST_OUTPATH = (TEST_DIR + 
    "sub-146_ses-02_age-P39_rec-baseline_run-01_comp-019_crop-LH_cnmf-initial_algo-picard_n-100.hdf5")


def load_data(inpath: str) -> dict:
    # Load pyseas dictionary
    if os.path.exists(inpath):
        f = seas.hdf5manager(inpath)
    else:
         print(FileNotFoundError)

    return f.load()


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
            video_data = video_data[buffer_frames : 1500]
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


def cnmf_preprocessing(components: dict) -> dict:
     flip = unflip_components(components)
     components.update(flip)
     #normal = normalise_components(components)
     #components.update(normal)
     thresholds = apply_dynamic_thresholds(components)
     print(thresholds)
     print(np.unique(thresholds["thresh_vec"]))
     components.update(thresholds)

     return components


def save_data(components: dict, outpath: str) -> None:
    f = seas.hdf5manager(outpath)
    f.save(components)


def main(inpath, outpath) -> None:
    components = load_data(inpath)
    print(f'Running CNMF test using file: {inpath}')
    preprocessed_components = cnmf_preprocessing(components)
    print(f'Preprocessed components look like this:')
    cnmf_components = run_cnmf(preprocessed_components)
    save_data(cnmf_components, outpath)


if __name__ == '__main__':
    inpath = TEST_INPATH
    outpath = TEST_OUTPATH
    
    main(inpath, outpath)
