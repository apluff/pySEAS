import pathlib
import seas

TEST_DIR=pathlib.Path("/scratch/user/s4296607/")
TEST_STEM=pathlib.Path("sub-201_ses-01_age-P34_rec-baseline_run-01_comp-014_crop-LH")
TEST_CONCENSUS=pathlib.Path("/scratch/user/s4296607/sub-201_ses-01_age-P34_rec-baseline_run-01_comp-014_crop-LH_ica-consensus.hdf5")
TEST_STATS=pathlib.Path("/scratch/user/s4296607/sub-201_ses-01_age-P34_rec-baseline_run-01_comp-014_crop-LH_ica-validation.hdf5")
TEST_PLOT=pathlib.Path("/scratch/user/s4296607/sub-201_ses-01_age-P34_rec-baseline_run-01_comp-014_crop-LH_plot-icavalidation.png")

runs = TEST_DIR.glob(TEST_STEM + "_ica-test_seed-*.hdf5")
validation, consensus = seas.validation.bootstrap_ica_components(
        filepaths=runs,
        build_consensus_dict = True,        
)
v = seas.hdf5manager(TEST_STATS)
v.save(validation)
c = seas.hdf5manager(TEST_CONCENSUS)
c.save(consensus)
seas.validation.plot_bootstrap_stability(
        validation_stats=validation,
        save_path=TEST_PLOT,
)