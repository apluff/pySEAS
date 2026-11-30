from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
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


def plot_component(components: dict, prefix: str, index: List[int]) -> None:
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
        plt.savefig("/scratch/user/s4296607/component_plots/" + prefix + "/" + prefix + "_comp-" + str(i) + ".png")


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


def component_MSE(
    input_data: Input,
    components: dict | str,
    exclude_noise: bool = True,
    exclude_artifacts: bool = True,
    exclude_cnmf_union: bool = False,
    use_thresh_weights: bool = False,
    min_overlap_iou: float = 1e-6,
    subtract_mean: bool = True,
    ) -> dict:
    """
    Evaluates regional Mean Squared Error (MSE) and Explained Variance (R^2)
    by agglomerating overlapping thresholded spatial domains into patches,
    testing each patch as a group, and testing each component one-by-one
    against the rest of its overlapping group.

    Parameters:
        input_data: pySEAS Input object containing the masked dF/F video vector (n_pixels, t).
        components: pySEAS components dict or path to .hdf5 file.
        exclude_noise: Exclude components where noise_components == 1.
        exclude_artifacts: Exclude components where artifact_components == 1.
        exclude_cnmf_union: Drop the trailing union component if evaluating CNMF output.
        use_thresh_weights: If True, reconstructs using thresholded spatial weights
                            (thresh_vec); if False, uses raw eig_vec within the
                            suprathreshold domain mask.
        min_overlap_iou: Minimum pairwise IoU (> 0 for any shared pixel) to link
                         components into the same overlapping spatial patch.
        subtract_mean: Subtract components['mean'] from input_data.vector before
                       evaluating zero-mean ICA components.

    Returns:
        output: Dictionary containing per-component metrics, patch-level evaluations,
                and component rankings sorted by unique explained variance.
    """
    if isinstance(components, str):
        f = hdf5manager(components, create=False)
        components = f.load()
    else:
        components = dict(components)

    assert tuple(components['shape']) == tuple(input_data.shape), (
        f"Shape mismatch: components {components['shape']} vs input {input_data.shape}"
    )

    # 1. Align ROI masks (handles both full-mask ICA and sub-masked CNMF dictionaries)
    comp_roimask = (np.nan_to_num(components['roimask'], nan=0.0) > 0)
    in_roimask = (np.nan_to_num(input_data.roimask, nan=0.0) > 0)

    if np.array_equal(comp_roimask, in_roimask):
        dfofvec = input_data.vector.astype(np.float64, copy=True)
    else:
        in_flat_idx = np.where(in_roimask.flat)[0]
        comp_flat_idx = np.where(comp_roimask.flat)[0]
        sub_mask = np.isin(in_flat_idx, comp_flat_idx)
        assert np.count_nonzero(sub_mask) == comp_flat_idx.size, (
            "components['roimask'] is not a valid subset of input_data.roimask."
        )
        dfofvec = input_data.vector[sub_mask, :].astype(np.float64, copy=True)

    # Account for the frame-wise mean removed during ICA preprocessing
    if subtract_mean and 'mean' in components and components['mean'] is not None:
        mean_tc = np.asarray(components['mean'], dtype=np.float64).flatten()
        if np.any(mean_tc != 0):
            dfofvec -= mean_tc[None, :]

    # 2. Ensure positive polarity and thresholded spatial footprints
    is_cnmf_output = 'H_init' in components and 'W_init' in components
    if not is_cnmf_output and components.get('flipped', None) is None:
        components.update(unflip_components(components))

    eig_vec = components['eig_vec'].astype(np.float64, copy=False)
    eig_mix = components['eig_mix'].astype(np.float64, copy=False)
    n_components = int(components['n_components'])

    if 'thresh_vec' in components and components['thresh_vec'] is not None:
        thresh_vec = components['thresh_vec'].astype(np.float64, copy=False)
    elif is_cnmf_output:
        thresh_vec = np.clip(eig_vec, 0.0, None)
    else:
        thresh_dict = apply_dynamic_thresholds(components)
        components.update(thresh_dict)
        thresh_vec = components['thresh_vec'].astype(np.float64, copy=False)

    # 3. Filter active signal components
    keep_mask = np.ones(n_components, dtype=bool)
    if exclude_noise and 'noise_components' in components and components['noise_components'] is not None:
        keep_mask &= (components['noise_components'] == 0)
    if exclude_artifacts and 'artifact_components' in components and components['artifact_components'] is not None:
        keep_mask &= (components['artifact_components'] == 0)
    if exclude_cnmf_union and is_cnmf_output:
        keep_mask[-1] = False

    # Also exclude any component whose thresholded domain has 0 pixels
    has_domain = np.any(thresh_vec > 0, axis=0)
    keep_mask &= has_domain

    valid_indices = np.where(keep_mask)[0]
    k_valid = valid_indices.size
    if k_valid == 0:
        raise ValueError("No valid components with non-empty thresholded domains found.")

    # Spatial weights used for reconstruction: either strictly thresholded or raw eig_vec
    spatial_weights = thresh_vec if use_thresh_weights else eig_vec
    bin_masks = (thresh_vec[:, valid_indices] > 0).astype(np.float64)

    # 4. Agglomerate overlapping domains into connected patches
    intersection = bin_masks.T @ bin_masks
    areas = np.sum(bin_masks, axis=0)
    union = areas[:, None] + areas[None, :] - intersection
    iou_matrix = np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )

    adj_matrix = (iou_matrix > min_overlap_iou).astype(int)
    n_patches, patch_labels = connected_components(csr_matrix(adj_matrix), directed=False)

    # Allocate full-length arrays (indexed by original component index)
    solo_mse = np.full(n_components, np.nan, dtype=np.float64)
    solo_r2 = np.full(n_components, np.nan, dtype=np.float64)
    rest_of_group_mse_on_domain = np.full(n_components, np.nan, dtype=np.float64)
    rest_of_group_r2_on_domain = np.full(n_components, np.nan, dtype=np.float64)
    full_group_mse_on_domain = np.full(n_components, np.nan, dtype=np.float64)
    full_group_r2_on_domain = np.full(n_components, np.nan, dtype=np.float64)
    local_marginal_mse_drop = np.full(n_components, np.nan, dtype=np.float64)
    local_marginal_r2 = np.full(n_components, np.nan, dtype=np.float64)
    patch_marginal_mse_drop = np.full(n_components, np.nan, dtype=np.float64)
    patch_marginal_r2 = np.full(n_components, np.nan, dtype=np.float64)
    component_patch_id = np.full(n_components, -1, dtype=int)
    domain_pixel_count = np.zeros(n_components, dtype=int)

    patch_summaries = []

    # 5. Evaluate each agglomerated patch and test members one-by-one against the rest of the group
    for p_id in range(n_patches):
        local_members = np.where(patch_labels == p_id)[0]
        global_members = valid_indices[local_members]
        component_patch_id[global_members] = p_id

        # Union of all thresholded domains in this patch
        patch_mask = np.any(bin_masks[:, local_members] > 0, axis=1)
        patch_pix_idx = np.where(patch_mask)[0]
        y_true_patch = dfofvec[patch_pix_idx, :]

        # Baseline variance of the original dF/F video in this patch
        patch_var = float(np.mean(np.square(y_true_patch - np.mean(y_true_patch))))
        if patch_var < 1e-15:
            patch_var = 1e-15

        # Full group reconstruction over the patch union mask
        # Only sum each component inside its own thresholded mask if use_thresh_weights=False
        S_patch = np.where(
            bin_masks[np.ix_(patch_pix_idx, local_members)] > 0,
            spatial_weights[np.ix_(patch_pix_idx, global_members)],
            0.0,
        )
        M_patch = eig_mix[:, global_members]  # (t, n_members)
        y_pred_patch_full = S_patch @ M_patch.T  # (n_patch_pixels, t)

        mse_patch_full = float(mean_squared_error(y_true_patch, y_pred_patch_full))
        r2_patch_full = 1.0 - (mse_patch_full / patch_var)

        patch_summaries.append({
            'patch_id': int(p_id),
            'component_indices': global_members.tolist(),
            'n_components': int(global_members.size),
            'n_pixels': int(patch_pix_idx.size),
            'patch_variance': patch_var,
            'patch_mse': mse_patch_full,
            'patch_r2': float(r2_patch_full),
        })

        # Test each member component i against the rest of the group (G_m \ {i})
        for pos_idx, comp_i in enumerate(global_members):
            # Boolean mask of component i's own domain within patch_pix_idx
            comp_in_patch_mask = bin_masks[patch_pix_idx, local_members[pos_idx]] > 0
            domain_pixel_count[comp_i] = int(np.count_nonzero(comp_in_patch_mask))

            y_true_dom = y_true_patch[comp_in_patch_mask, :]
            dom_var = float(np.mean(np.square(y_true_dom - np.mean(y_true_dom))))
            if dom_var < 1e-15:
                dom_var = 1e-15

            # (a) Solo reconstruction of component i on its own domain D_i
            y_pred_solo_patch = np.outer(S_patch[:, pos_idx], M_patch[:, pos_idx])
            y_pred_solo_dom = y_pred_solo_patch[comp_in_patch_mask, :]

            mse_solo = float(mean_squared_error(y_true_dom, y_pred_solo_dom))
            r2_solo = 1.0 - (mse_solo / dom_var)
            solo_mse[comp_i] = mse_solo
            solo_r2[comp_i] = r2_solo

            # (b) Full group reconstruction restricted to component i's domain D_i
            y_pred_full_dom = y_pred_patch_full[comp_in_patch_mask, :]
            mse_full_dom = float(mean_squared_error(y_true_dom, y_pred_full_dom))
            r2_full_dom = 1.0 - (mse_full_dom / dom_var)
            full_group_mse_on_domain[comp_i] = mse_full_dom
            full_group_r2_on_domain[comp_i] = r2_full_dom

            # (c) Rest-of-group (G_m \ {i}) reconstruction on D_i and on the whole patch P_m
            if global_members.size == 1:
                # Non-overlapping isolated domain: rest of group is zero
                mse_rest_dom = dom_var
                r2_rest_dom = 0.0
                mse_rest_patch = patch_var
                r2_rest_patch = 0.0
            else:
                y_pred_rest_patch = y_pred_patch_full - y_pred_solo_patch
                y_pred_rest_dom = y_pred_rest_patch[comp_in_patch_mask, :]

                mse_rest_dom = float(mean_squared_error(y_true_dom, y_pred_rest_dom))
                r2_rest_dom = 1.0 - (mse_rest_dom / dom_var)

                mse_rest_patch = float(mean_squared_error(y_true_patch, y_pred_rest_patch))
                r2_rest_patch = 1.0 - (mse_rest_patch / patch_var)

            rest_of_group_mse_on_domain[comp_i] = mse_rest_dom
            rest_of_group_r2_on_domain[comp_i] = r2_rest_dom

            # Marginal improvement when adding component i to the rest of its group
            local_marginal_mse_drop[comp_i] = mse_rest_dom - mse_full_dom
            local_marginal_r2[comp_i] = r2_full_dom - r2_rest_dom

            patch_marginal_mse_drop[comp_i] = mse_rest_patch - mse_patch_full
            patch_marginal_r2[comp_i] = r2_patch_full - r2_rest_patch

    # 6. Rank all valid components by their unique local marginal R^2 contribution
    ranking_table = []
    for comp_i in valid_indices:
        p_id = int(component_patch_id[comp_i])
        patch_size = next(
            p['n_components'] for p in patch_summaries if p['patch_id'] == p_id
        )
        ranking_table.append({
            'component_index': int(comp_i),
            'patch_id': p_id,
            'patch_n_components': patch_size,
            'domain_pixels': int(domain_pixel_count[comp_i]),
            'solo_mse': float(solo_mse[comp_i]),
            'solo_r2': float(solo_r2[comp_i]),
            'rest_of_group_r2_on_domain': float(rest_of_group_r2_on_domain[comp_i]),
            'full_group_r2_on_domain': float(full_group_r2_on_domain[comp_i]),
            'local_marginal_r2': float(local_marginal_r2[comp_i]),
            'local_marginal_mse_drop': float(local_marginal_mse_drop[comp_i]),
            'patch_marginal_r2': float(patch_marginal_r2[comp_i]),
        })

    # Sort descending by unique local marginal explained variance
    ranking_table.sort(key=lambda x: x['local_marginal_r2'], reverse=True)

    return {
        'valid_component_indices': valid_indices,
        'component_MSE': solo_mse,  # Backward-compatible key with draft
        'solo_mse': solo_mse,
        'solo_r2': solo_r2,
        'rest_of_group_mse_on_domain': rest_of_group_mse_on_domain,
        'rest_of_group_r2_on_domain': rest_of_group_r2_on_domain,
        'full_group_mse_on_domain': full_group_mse_on_domain,
        'full_group_r2_on_domain': full_group_r2_on_domain,
        'local_marginal_mse_drop': local_marginal_mse_drop,
        'local_marginal_r2': local_marginal_r2,
        'patch_marginal_mse_drop': patch_marginal_mse_drop,
        'patch_marginal_r2': patch_marginal_r2,
        'component_patch_id': component_patch_id,
        'patches': patch_summaries,
        'ranking': ranking_table,
        'roimask': comp_roimask,
        'thresh_vec': thresh_vec,
    }


def plot_component_mse_ranking(
    mse_results: dict,
    min_marginal_r2: float = 0.01,
    title: str | None = None,
    save_path: str | None = None,
    ) -> None:
    """
    Visualizes the 3-part Feature 4 validation summary:
      1. Ranked Component Breakdown: Solo R^2 vs. Rest-of-Group R^2 vs. Unique Marginal R^2
      2. Patch-Level Explained Variance (R^2) and Overlap Multiplicity Map
      3. Cortical Map of Agglomerated Patches & Overlap Density
    """
    ranking = mse_results['ranking']
    comp_ids = [r['component_index'] for r in ranking]
    solo_r2 = [r['solo_r2'] for r in ranking]
    rest_r2 = [r['rest_of_group_r2_on_domain'] for r in ranking]
    full_r2 = [r['full_group_r2_on_domain'] for r in ranking]
    marg_r2 = [r['local_marginal_r2'] for r in ranking]

    x = np.arange(len(ranking))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 5.5), layout='constrained')

    # Panel 1: Component Ranking by Unique Marginal R^2
    ax1.bar(x, marg_r2, color='teal', alpha=0.85, label='Unique Marginal $\Delta R^2$ (vs. Group)')
    ax1.plot(x, full_r2, 'k-o', markersize=3.5, linewidth=1.2, label='Full Group $R^2$ on Domain')
    ax1.plot(x, solo_r2, 'b--', markersize=3, linewidth=1.0, alpha=0.75, label='Solo Component $R^2$')
    ax1.plot(x, rest_r2, 'r:', markersize=3, linewidth=1.2, alpha=0.8, label='Rest-of-Group $R^2$ on Domain')
    ax1.axhline(min_marginal_r2, color='crimson', linestyle='--', linewidth=1, label=f'Cutoff ({min_marginal_r2})')
    ax1.set_xlabel('Ranked Component Index')
    ax1.set_ylabel('Explained Variance ($R^2$)')
    ax1.set_title('Component Ranking: Solo vs. Rest-of-Group vs. Marginal $\Delta R^2$')
    if len(comp_ids) <= 40:
        ax1.set_xticks(x, labels=comp_ids, rotation=90, fontsize=8)
    ax1.legend(fontsize=8, loc='upper right')

    # Panel 2: Agglomerated Patch R^2 vs. Patch Size (# Overlapping Components)
    patches = mse_results['patches']
    p_ids = [p['patch_id'] for p in patches]
    p_r2 = [p['patch_r2'] for p in patches]
    p_sizes = [p['n_components'] for p in patches]

    bars = ax2.bar(np.arange(len(patches)), p_r2, color='darkslateblue', alpha=0.85)
    for bar, sz in zip(bars, p_sizes):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f'n={sz}',
            ha='center', va='bottom', fontsize=8,
        )
    ax2.set_xticks(np.arange(len(patches)), labels=[f'P{i}' for i in p_ids], fontsize=8)
    ax2.set_ylim(0, max(1.0, max(p_r2) + 0.1 if p_r2 else 1.0))
    ax2.set_xlabel('Agglomerated Patch ID (n = # overlapping domains)')
    ax2.set_ylabel('Whole-Patch $R^2$')
    ax2.set_title('Explained Variance by Agglomerated Cortical Patch')

    # Panel 3: Cortical Overlap Density Map (Number of overlapping domains per pixel)
    valid_idx = mse_results['valid_component_indices']
    thresh_valid = (mse_results['thresh_vec'][:, valid_idx] > 0).astype(np.float32)
    overlap_count_vec = np.sum(thresh_valid, axis=1)[:, None]
    overlap_map = rebuild_eigenbrain(overlap_count_vec, roimask=mse_results['roimask'], bulk=False)

    im = ax3.imshow(overlap_map, cmap='inferno', vmin=0)
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04, label='# Overlapping Domains')
    ax3.set_title('Cortical Domain Overlap Multiplicity')
    ax3.set_axis_off()

    if title:
        fig.suptitle(title, fontsize=14)

    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()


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
