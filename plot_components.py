import seas
import seas.validation

f = seas.hdf5manager("/scratch/user/s4296607/sub-146_ses-02_age-P39_rec-baseline_run-01_comp-019_crop-LH_cnmf-initial_algo-picard_n-100.hdf5")
components = f.load()
n_components = components['n_components']
seas.validation.plot_component(components, "sub-146cnmf", list(range(n_components)))
