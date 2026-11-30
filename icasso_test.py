import pathlib
import pprint
import seas
import seas.validation

TEST_DIR=pathlib.Path("/scratch/user/s4296607/")
TEST_STEM="sub-146_ses-02_age-P39_rec-baseline_run-01_comp-019_crop-LH"
TEST_CONCENSUS="/scratch/user/s4296607/sub-146_ses-02_age-P39_rec-baseline_run-01_comp-019_crop-LH_ica-consensus_algo-picard_n-100.hdf5"
TEST_STATS="/scratch/user/s4296607/sub-146_ses-02_age-P39_rec-baseline_run-01_comp-019_crop-LH_ica-validation_algo-picard_n-100.hdf5"
TEST_PLOT="/scratch/user/s4296607/sub-146_ses-02_age-P39_rec-baseline_run-01_comp-019_crop-LH_plot-icavalidation_algo-picard_n-100.png"

filepaths = sorted(list(TEST_DIR.glob(TEST_STEM + "_ica-test_seed-*_algo-picard.hdf5")))
runs = [str(path) for path in filepaths]
print("Found files for validation:")
pprint.pp(runs)
validation, consensus = seas.validation.bootstrap_ica_components(
        filepaths=runs,
        min_reproducibility=0.95,
        build_consensus_dict=True,        
)
v = seas.hdf5manager(TEST_STATS)
v.save(validation)
c = seas.hdf5manager(TEST_CONCENSUS)
c.save(consensus)
seas.validation.plot_bootstrap_stability(
        validation_stats=validation,
        save_path=TEST_PLOT,
)
