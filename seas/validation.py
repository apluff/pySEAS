from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import mean_squared_error

from seas.hdf5manager import hdf5manager
from seas.ica import (
    rebuild_eigenbrain,
    rebuild,
    Input,
    unflip_components,
    apply_dynamic_thresholds,
)


def plot_component(components: dict, index: List[int]) -> None:
    # Localise our data
    eig_vec = components['eig_vec']
    timecourses = components['timecourses']
    roimask = components['roimask']

    for i in index:
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, 
                                                figsize=(20, 4), 
                                                layout='constrained')
        eigenbrain = rebuild_eigenbrain(eig_vec, 
                                        index=i, 
                                        roimask=roimask)
        ax1.imshow(eigenbrain)
        ax2.hist(eig_vec[:, i], bins='fd', log=False)
        ax3.plot(timecourses[i])
        ax4.hist(timecourses[i], bins='fd')
        ax4.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
        fig.suptitle("Component index=" + str(i))
        #plt.show()
        plt.savefig("/home/apluff/dev/test_data/fig_out/sub-201_base1_nmfcomp-" + str(i) + ".png")


def plot_pixel_variance(video_data: np.ndarray, roimask: np.ndarray) -> None:
    boolmask = roimask.astype(np.bool)
    # maskind = np.where(roimask.flat == 1)
    # t, y, x = rebuilt.shape
    # print("Original video shape: (t, y, x) =", (t, y, x))
    # shape = (t, y, x) 
    # print(f"Shape of the original video: {shape} as {type(shape)}") 
    # vidvec = rebuilt.reshape(t, x*y).T
    var_map = np.var(video_data, axis=0, where=boolmask)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 4), layout='constrained')
    ax1.imshow(var_map)
    ax2.hist(var_map.flatten(), bins='fd', log=False)
    fig.suptitle("Residual variance map")
    plt.show


def component_MSE(input: Input,
                  components: dict,
                  ) -> dict:

    # This is the draft case for a non-overlapping component.

    dfofvec = input.vector.astype('float64')
    # rebuilt = rebuild(components,
    #                   artifact_components='none',
    #                   apply_mean_filter=False,
    #                   )
    n_components = components['n_components']
    eig_vec = components["eig_vec"]
    eig_mix = components["eig_mix"]
    thresh_vec = components["thresh_vec"]
        
    assert components['shape'] == input.shape, \
        "Original and rebuilt video shapes don't match, are these the same video?"

    # Flat-full to flat-masked
    # maskind = np.where(input.roimask.flat == 1)
    # masked_dfof = vector[maskind, :]
    
    component_errors = np.empty(n_components)
    component_errors[:] = np.nan

    thresh_indices = thresh_vec.astype(np.bool)
    for i in n_components:
        thresh_idx = thresh_indices[i] #CHECK
        #Flat-masked to flat-submasked
        y_true = dfofvec[thresh_idx]
        # Rebuild pixels of interest for single component only
        y_pred = np.dot(eig_vec[i, thresh_idx], eig_mix[:, i])
        # Calculate MSE
        mse = mean_squared_error(y_true, y_pred)
        component_errors[i] = mse

    # We check that MSE was calculated and stored for all components.
    assert np.any(np.isnan(component_errors)) is not True, \
        "At least one component returned NaN for MSE. Check output."

    output = {}
    output["component_MSE"] = component_errors

    return output


def load_ica_run_metadata(
    filepaths: List[str],
    exclude_noise: bool = True,
    use_thresholded: bool = False,
    ) -> List[dict]:
    """
    Loads spatial components and lightweight metadata from multiple ICA hdf5 files
    without keeping all full timecourse mixing matrices in memory simultaneously.
    """
    runs = []
    target_keys = [
        'eig_vec', 'noise_components', 'n_components',
        'roimask', 'shape', 'project_meta', 'lag1'
    ]
    if use_thresholded:
        target_keys.append('eig_mix')  # Needed if unflip_components is called

    for idx, path in enumerate(sorted(filepaths)):
        f = hdf5manager(path, create=False)
        components = f.load(target=target_keys)

        # Ensure consistent positive spatial polarity
        if 'eig_mix' not in components:
            # Lightweight sign unflip on eig_vec only
            eig_vec = components['eig_vec'].copy()
            max_idx = np.argmax(np.abs(eig_vec), axis=0)
            signs = np.sign(eig_vec[max_idx, np.arange(eig_vec.shape[1])])
            signs[signs == 0] = 1
            eig_vec *= signs
            components['eig_vec'] = eig_vec
        else:
            components.update(unflip_components(components))

        if use_thresholded:
            thresh_dict = apply_dynamic_thresholds(components)
            components['thresh_vec'] = thresh_dict['thresh_vec']
            # Free eig_mix until consensus building to save RAM across many runs
            del components['eig_mix']

        n_comp = components['eig_vec'].shape[1]
        if exclude_noise and 'noise_components' in components and components['noise_components'] is not None:
            valid_idx = np.where(components['noise_components'] == 0)[0]
        else:
            valid_idx = np.arange(n_comp)

        components['valid_indices'] = valid_idx
        components['filepath'] = path
        components['run_id'] = idx
        runs.append(components)

    # Verify all runs share the same ROI mask and movie shape
    ref_mask = runs[0]['roimask']
    for r in runs[1:]:
        assert np.array_equal(ref_mask, r['roimask']), (
            f"ROI mask mismatch in {r['filepath']}"
        )
    return runs


def compute_spatial_similarity(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    metric: str = 'correlation',
    sign_invariant: bool = False,
    ) -> np.ndarray:
    """
    Computes pairwise spatial similarity between columns of mat_a (P, K_a)
    and columns of mat_b (P, K_b).

    Parameters:
        mat_a: (n_pixels, n_comp_a) array
        mat_b: (n_pixels, n_comp_b) array
        metric: 'correlation', 'cosine', 'iou', or 'dice'
        sign_invariant: If True, takes absolute value of correlation/cosine.

    Returns:
        sim_matrix: (n_comp_a, n_comp_b) similarity matrix in [0, 1]
    """
    eps = 1e-12
    a = mat_a.astype(np.float64, copy=False)
    b = mat_b.astype(np.float64, copy=False)

    match metric:
        case 'correlation':
            a_centered = a - np.mean(a, axis=0, keepdims=True)
            b_centered = b - np.mean(b, axis=0, keepdims=True)
            a_norm = a_centered / (np.linalg.norm(a_centered, axis=0, keepdims=True) + eps)
            b_norm = b_centered / (np.linalg.norm(b_centered, axis=0, keepdims=True) + eps)
            sim = a_norm.T @ b_norm
            if sign_invariant:
                sim = np.abs(sim)
            return np.clip(sim, 0.0, 1.0)

        case 'cosine' | 'thresh_cosine':
            a_norm = a / (np.linalg.norm(a, axis=0, keepdims=True) + eps)
            b_norm = b / (np.linalg.norm(b, axis=0, keepdims=True) + eps)
            sim = a_norm.T @ b_norm
            if sign_invariant:
                sim = np.abs(sim)
            return np.clip(sim, 0.0, 1.0)

        case 'iou' | 'dice':
            a_bin = (a > 0).astype(np.float64)
            b_bin = (b > 0).astype(np.float64)
            intersection = a_bin.T @ b_bin
            sum_a = np.sum(a_bin, axis=0)[:, None]
            sum_b = np.sum(b_bin, axis=0)[None, :]
            if metric == 'iou':
                union = sum_a + sum_b - intersection
                return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
            else:
                denom = sum_a + sum_b
                return np.divide(2.0 * intersection, denom, out=np.zeros_like(intersection), where=denom > 0)

        case _:
            raise ValueError(f"Unsupported metric: {metric}")


def bootstrap_ica_components(
    filepaths: List[str],
    metric: str = 'correlation',
    similarity_threshold: float = 0.75,
    min_reproducibility: float = 0.5,
    exclude_noise: bool = True,
    build_consensus_dict: bool = True,
    ) -> Tuple[dict, dict | None]:
    """
    ICASSO-style clustering of spatial components across M ICA decompositions.
    Identifies reproducible vs. unreliable components across runs and optionally
    builds a unified pySEAS components dictionary from the cluster centrotypes.

    Parameters:
        filepaths: List of paths to *_ica-initial.hdf5 files.
        metric: 'correlation', 'cosine', 'thresh_cosine', 'iou', or 'dice'.
        similarity_threshold: Minimum average intra-cluster similarity (distance = 1 - sim).
        min_reproducibility: Fraction of runs a cluster must appear in to be considered reliable.
        exclude_noise: If True, ignores components flagged in noise_components.
        build_consensus_dict: If True, constructs a pySEAS components dictionary of
                              validated centrotype components ready for CNMF filtering.

    Returns:
        validation_stats: Dictionary of clustering metrics, Iq stability, and reproducibility.
        consensus_components: Unified pySEAS components dict (or None if build_consensus_dict=False).
    """
    use_thresh = metric in ('thresh_cosine', 'iou', 'dice')
    runs = load_ica_run_metadata(
        filepaths, exclude_noise=exclude_noise, use_thresholded=use_thresh
    )
    n_runs = len(runs)
    vec_key = 'thresh_vec' if use_thresh else 'eig_vec'

    # Pool all valid spatial vectors across runs
    pooled_vecs = []
    comp_origin = []  # List of (run_id, original_comp_idx)
    for r_idx, run in enumerate(runs):
        valid = run['valid_indices']
        pooled_vecs.append(run[vec_key][:, valid])
        for c_idx in valid:
            comp_origin.append((r_idx, int(c_idx)))

    all_vecs = np.hstack(pooled_vecs)
    comp_origin = np.array(comp_origin, dtype=int)
    n_total = all_vecs.shape[1]

    # Global pairwise similarity matrix (N_total, N_total)
    sim_matrix = compute_spatial_similarity(all_vecs, all_vecs, metric=metric)
    np.fill_diagonal(sim_matrix, 1.0)

    # Convert to condensed distance matrix for average-linkage clustering
    dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 1.0)
    np.fill_diagonal(dist_matrix, 0.0)
    condensed_dist = squareform(dist_matrix, checks=False)

    Z = linkage(condensed_dist, method='average')
    cluster_labels = fcluster(Z, t=(1.0 - similarity_threshold), criterion='distance')
    unique_clusters = np.unique(cluster_labels)

    cluster_summary = []
    for cid in unique_clusters:
        members = np.where(cluster_labels == cid)[0]
        member_runs = comp_origin[members, 0]
        n_unique_runs = len(np.unique(member_runs))
        repro_rate = n_unique_runs / n_runs

        # Calculate ICASSO stability index Iq = mean(S_in) - mean(S_out)
        if len(members) > 1:
            sub_sim = sim_matrix[np.ix_(members, members)]
            triu_idx = np.triu_indices(len(members), k=1)
            intra_sim = float(np.mean(sub_sim[triu_idx]))
            # Centrotype: member with highest mean similarity to other members in cluster
            centrotype_local = np.argmax(np.mean(sub_sim, axis=1))
            centrotype_global = int(members[centrotype_local])
        else:
            intra_sim = 1.0
            centrotype_global = int(members[0])

        non_members = np.setdiff1d(np.arange(n_total), members)
        extra_sim = (
            float(np.mean(sim_matrix[np.ix_(members, non_members)]))
            if len(non_members) > 0 else 0.0
        )
        iq_score = intra_sim - extra_sim

        c_run, c_idx = comp_origin[centrotype_global]
        cluster_summary.append({
            'cluster_id': int(cid),
            'n_members': int(len(members)),
            'n_unique_runs': int(n_unique_runs),
            'reproducibility': float(repro_rate),
            'intra_similarity': intra_sim,
            'extra_similarity': extra_sim,
            'iq_score': float(iq_score),
            'centrotype_run': int(c_run),
            'centrotype_comp_idx': int(c_idx),
            'centrotype_global_idx': centrotype_global,
            'is_reliable': bool(repro_rate >= min_reproducibility),
        })

    # Sort clusters by reproducibility (descending), then Iq stability (descending)
    cluster_summary.sort(key=lambda x: (x['reproducibility'], x['iq_score']), reverse=True)

    validation_stats = {
        'n_runs': n_runs,
        'n_total_pooled_components': n_total,
        'metric': metric,
        'similarity_threshold': similarity_threshold,
        'min_reproducibility': min_reproducibility,
        'clusters': cluster_summary,
    }

    if not build_consensus_dict:
        return validation_stats, None

    # Build a unified components dictionary from reliable cluster centrotypes
    reliable_clusters = [c for c in cluster_summary if c['is_reliable']]
    if len(reliable_clusters) == 0:
        raise RuntimeError(
            "No components met min_reproducibility. Try lowering min_reproducibility or similarity_threshold."
        )

    # Group required centrotypes by source run to load full timecourses (eig_mix) only once per file
    runs_to_load: Dict[int, List[Tuple[int, int]]] = {}
    for out_idx, c in enumerate(reliable_clusters):
        r_id = c['centrotype_run']
        c_id = c['centrotype_comp_idx']
        runs_to_load.setdefault(r_id, []).append((out_idx, c_id))

    k_valid = len(reliable_clusters)
    ref_full = hdf5manager(runs[0]['filepath'], create=False).load()
    n_pixels = ref_full['eig_vec'].shape[0]
    n_frames = ref_full['eig_mix'].shape[0]

    consensus_eig_vec = np.empty((n_pixels, k_valid), dtype=ref_full['eig_vec'].dtype)
    consensus_eig_mix = np.empty((n_frames, k_valid), dtype=ref_full['eig_mix'].dtype)
    consensus_lag1 = np.empty(k_valid, dtype=np.float64)

    for r_id, items in runs_to_load.items():
        f = hdf5manager(runs[r_id]['filepath'], create=False)
        r_data = f.load(target=['eig_vec', 'eig_mix', 'lag1'])
        for out_idx, c_id in items:
            consensus_eig_vec[:, out_idx] = r_data['eig_vec'][:, c_id]
            consensus_eig_mix[:, out_idx] = r_data['eig_mix'][:, c_id]
            consensus_lag1[out_idx] = r_data['lag1'][c_id]

    consensus_components = {
        'eig_vec': consensus_eig_vec,
        'eig_mix': consensus_eig_mix,
        'timecourses': consensus_eig_mix.T,
        'mean': ref_full['mean'],
        'n_components': k_valid,
        'noise_components': np.zeros(k_valid, dtype=np.uint8),
        'lag1': consensus_lag1,
        'lag1_full': consensus_lag1,
        'shape': ref_full['shape'],
        'roimask': ref_full['roimask'],
        'svd_multiplier': ref_full.get('svd_multiplier', None),
        'svd_cutoff': ref_full.get('svd_cutoff', None),
        'increased_cutoff': ref_full.get('increased_cutoff', 0),
        'cutoff': ref_full.get('cutoff', 0.0),
        'bootstrap_reproducibility': np.array([c['reproducibility'] for c in reliable_clusters]),
        'bootstrap_iq': np.array([c['iq_score'] for c in reliable_clusters]),
    }

    return validation_stats, consensus_components


def plot_bootstrap_stability(
    validation_stats: dict,
    save_path: str | None = None,
    ) -> None:
    """
    Plots cluster reproducibility and ICASSO stability index (Iq) across all
    discovered component clusters to visualize the transition from reliable
    cortical domains to unrepeatable components.
    """
    clusters = validation_stats['clusters']
    repro = [c['reproducibility'] for c in clusters]
    iq = [c['iq_score'] for c in clusters]
    sizes = [c['n_members'] for c in clusters]
    min_repro = validation_stats['min_reproducibility']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')

    ranks = np.arange(len(clusters))
    ax1.plot(ranks, repro, marker='o', markersize=4, label='Reproducibility Rate')
    ax1.plot(ranks, iq, marker='s', markersize=3, alpha=0.8, label='Stability Index ($I_q$)')
    ax1.axhline(min_repro, color='r', linestyle='--', label=f'Cutoff ({min_repro})')
    ax1.set_xlabel('Sorted Cluster Rank')
    ax1.set_ylabel('Score')
    ax1.set_title('Component Reproducibility & Stability Across Runs')
    ax1.legend()

    sc = ax2.scatter(iq, repro, c=sizes, cmap='viridis', alpha=0.8)
    ax2.axhline(min_repro, color='r', linestyle='--')
    ax2.set_xlabel('Stability Index ($I_q$)')
    ax2.set_ylabel('Reproducibility (Fraction of Runs)')
    ax2.set_title('Cluster Compactness vs. Reproducibility')
    fig.colorbar(sc, ax=ax2, label='Cluster Size (# Components)')

    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()