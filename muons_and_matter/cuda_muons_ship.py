import os
# Must be set before importing torch/numpy: OpenMP reads it once at load time. Otherwise torch's OpenMP
# threads are alive when the field-simulation Pool forks, and snoopy's OpenMP code deadlocks in the workers.
os.environ["OMP_NUM_THREADS"] = "1"
import time
import numpy as np
import pickle
import torch
import h5py
from lib.ship_muon_shield import get_design_from_params, get_field
import lib.reference_designs.params as params_lib
from cuda_muons import set_environment, propagate_muons_with_cuda
from bin.plot_magnet import construct_and_plot, plot_fields

assert torch.cuda.is_available(), f"CUDA is not available. Torch version: {torch.__version__} \n Torch cuda version: {print(torch.version.cuda)}"

from lib.magnet_simulations import get_symmetry


def get_corners_from_detector(detector, use_symmetry=True):
    def expand_corners(corners, dz, z_center):
        corners = np.array(corners).reshape(8, 2)
        z = np.full((8, 1), z_center - dz)
        z[4:] = z_center + dz
        return np.hstack([corners, z])

    all_corners = []
    for magnet in detector['magnets']:
        components = magnet['components'][:3] if use_symmetry else magnet['components']
        for comp in components:
            all_corners.append(expand_corners(comp['corners'], comp['dz'], comp['z_center']))
    return torch.from_numpy(np.array(all_corners))


def get_cavern_from_detector(detector):
    if 'cavern' not in detector:
        return torch.tensor([[-30, 30, -30, 30, 0],
                             [-30, 30, -30, 30, 0]], dtype=torch.float32)
    TCC8, ECN3 = detector['cavern'][0], detector['cavern'][1]
    return torch.tensor([
        [TCC8['x1'], TCC8['x2'], TCC8['y1'], TCC8['y2'], TCC8['z_center'] + TCC8['dz']],
        [ECN3['x1'], ECN3['x2'], ECN3['y1'], ECN3['y2'], ECN3['z_center'] - ECN3['dz']],
    ], dtype=torch.float32)


def get_magnetic_field_from_detector(detector, use_symmetry=True):
    """Extract magnetic field from detector dict.

    Returns either a field map dict (for FEM-simulated fields) or a tensor
    of shape (N_arb8s, 3) with uniform [Bx, By, Bz] per ARB8.
    """
    if 'global_field_map' in detector and detector['global_field_map']:
        # Field map mode
        mag_dict = detector['global_field_map']
        if isinstance(mag_dict['B'], str):
            with h5py.File(mag_dict['B'], 'r') as f:
                mag_dict['B'] = f['B'][:]
        if not use_symmetry:
            raise ValueError("Not correctly implemented, mag_dict gives ranges not points. Please set use_symmetry=True when using field maps.")
            points,B = get_symmetry(mag_dict['points'], mag_dict['B'])
            mag_dict['points'] = points
            mag_dict['B'] = B
        return mag_dict
    else:
        # Uniform field mode: extract field vectors from each component
        all_fields = []
        for magnet in detector['magnets']:
            components = magnet['components'][:3] if use_symmetry else magnet['components']
            for comp in components:
                all_fields.append(comp['field'])
        return torch.tensor(all_fields, dtype=torch.float32)


def load_histogram(filepath):
    with open(filepath, 'rb') as f:
        hist_data = pickle.load(f)
    return [
        hist_data['hist_2d_probability_table'],
        hist_data['hist_2d_alias_table'],
        hist_data['centers_first_dim'],
        hist_data['centers_second_dim'],
        hist_data['width_first_dim'],
        hist_data['width_second_dim'],
    ], hist_data['step_length']



def run_from_params(
    params,
    muons: np.ndarray,
    sensitive_plane={'dz': 0.02, 'dx': 4, 'dy': 6, 'position': 82.0},
    histogram_dir='data',
    save_dir=None,
    n_steps=5000,
    fSC_mag=False,
    field_map_file=None,
    NI_from_B=True,
    use_diluted=False,
    add_cavern=True,
    field_mode='uniform',
    field_spectrometer=None,
    SND=False,
    cores_field=8,
    return_all=False,
    SmearBeamRadius=0.0,
    seed=0,
    device='cuda',
):
    """Run muon propagation from magnet parameters (detector-based geometry).

    Args:
        params: Array of shape (N_magnets, 15) with magnet parameters.
        muons: Input muon array [px, py, pz, x, y, z, pdg_id, weight].
        sensitive_plane: Dict with 'dz','dx','dy','position', or list of such dicts.
        histogram_dir: Directory containing alias histogram files.
        save_dir: If provided, save output to this path.
        n_steps: Number of propagation steps.
        fSC_mag: Whether superconducting magnets are used.
        field_map_file: Path to field map file. Loaded if field_mode='read_file',
                        saved to (if given) if field_mode='simulate'.
        NI_from_B: Whether NI is derived from B (affects SC threshold).
        use_diluted: Whether to use diluted steel in FEM simulation.
        add_cavern: Whether to include cavern geometry.
        field_mode: 'uniform' (uniform field per ARB8 block, fast),
                    'read_file' (load field map from field_map_file),
                    'simulate' (FEM-simulated field map, slow, requires snoopy).
        field_spectrometer: Path to a spectrometer field map file (same format as field_map_file).
                            If given, muons are first propagated (with the magnets and their field)
                            to a plane 20 cm before the start of the spectrometer field, and then
                            through the sensitive planes with only the spectrometer field (no magnets).
                            All sensitive planes must be after that transition plane.
                            A map covering negative x and y is used as a full map, without mirroring.
        SND: Use SND detector geometry.
        cores_field: Number of CPU cores for field simulation.
        return_all: If True, return all muons; if False, filter by sensitive plane.
        seed: Random seed for propagation.
        device: Device to run on ('cuda' or GPU index).

    Returns:
        Dict with 'px','py','pz','x','y','z','pdg_id', and optionally 'weight'.
    """
    t0 = time.time()
    if seed is None:
        seed = np.random.randint(0, 10000)
    if not torch.is_tensor(muons):
        muons = torch.from_numpy(muons).float()

    use_symmetry = True
    assert SmearBeamRadius == 0.0, "Smearing not implemented in this version. Please set SmearBeamRadius=0.0"

    detector = get_design_from_params(
        params=params,
        fSC_mag=fSC_mag,
        field_mode=field_mode,
        sensitive_film_params=None,
        field_map_file=field_map_file,
        add_cavern=add_cavern,
        add_target=False,
        sensitive_decay_vessel=False,
        NI_from_B=NI_from_B,
        use_diluted=use_diluted,
        SND=SND,
        cores_field=cores_field,
    )
    corners = get_corners_from_detector(detector, use_symmetry=use_symmetry)
    cavern = get_cavern_from_detector(detector)
    mag_field = get_magnetic_field_from_detector(detector, use_symmetry=use_symmetry)
    print(f"Detector + field setup took {time.time() - t0:.2f} seconds.")


    # Load material histograms
    iron_hists, step_length = load_histogram(os.path.join(histogram_dir, 'alias_histograms_G4_Fe.pkl'))
    material_histograms = {'iron': iron_hists}
    if add_cavern:
        concrete_hists, concrete_step = load_histogram(os.path.join(histogram_dir, 'alias_histograms_G4_CONCRETE.pkl'))
        assert step_length == concrete_step, "Step lengths in the two histogram files are different"
        material_histograms['concrete'] = concrete_hists
    else:
        material_histograms['concrete'] = [torch.zeros_like(h) for h in iron_hists]

    # Pre-compute and transfer static data to GPU (done once)
    environment = set_environment(
        corners, cavern, material_histograms, mag_field, device=device,
    )

    # === Prepare muons ===
    muons_momenta = muons[:, :3]
    muons_positions = muons[:, 3:6]
    muons_charge = muons[:, 6]
    weights = muons[:, 7] if muons.shape[1] > 7 else None
    if muons_charge.abs().eq(13).all():
        muons_charge = muons_charge.div(-13)
    assert muons_charge.abs().eq(1).all(), \
        f"PDG IDs / charges must be +/-13 or +/-1. Got: {muons_charge.unique(return_counts=True)}"

    # === PROPAGATION (per sensitive plane) ===
    planes = sensitive_plane if isinstance(sensitive_plane, list) else [sensitive_plane]

    # Spectrometer field: stop at a transition plane 20 cm before the spectrometer field starts,
    # then continue with only the spectrometer field (no magnets, muons already went through them).
    environment_spectrometer = None
    if field_spectrometer is not None:
        spectrometer_field = get_field('read_file', file_name=field_spectrometer, only_grid_params=True)
        with h5py.File(field_spectrometer, 'r') as f:
            spectrometer_field['B'] = f['B'][:]
        z_transition = spectrometer_field['range_z'][0] / 100 - 0.2  # cm -> m
        planes_before = [plane['position'] for plane in planes if plane is not None and plane['position'] <= z_transition]
        if planes_before:
            raise ValueError(f"Sensitive plane(s) at z = {planes_before} m are before the spectrometer transition plane "
                             f"(z = {z_transition:.2f} m, 20 cm before the spectrometer field in {field_spectrometer}). "
                             f"All sensitive planes must be after it.")
        # A map starting at x = y = 0 is a quadrant map (mirrored, like the magnet field maps). A map covering
        # negative x and y is a full map: used without mirroring. The spectrometer stage has no magnets, so
        # the geometry does not need the symmetry either.
        full_x, full_y = spectrometer_field['range_x'][0] < 0, spectrometer_field['range_y'][0] < 0
        if full_x != full_y:
            raise ValueError(f"Spectrometer field {field_spectrometer} covers negative values in only one of x and y "
                             f"(range_x={spectrometer_field['range_x']}, range_y={spectrometer_field['range_y']}): "
                             f"it must be either a quadrant map (x, y >= 0) or a full map.")
        use_symmetry_spectrometer = not full_x
        if not use_symmetry_spectrometer:
            print(f"WARNING: the spectrometer field {field_spectrometer} covers negative x and y: it is used as a full "
                  f"map, without mirroring (use_symmetry=False after the transition plane).")
        environment_spectrometer = set_environment(
            torch.empty((0, 8, 3)), cavern, material_histograms, spectrometer_field, device=device,
        )
        # Huge plane (|x|, |y| < 10 m, where the kernel kills muons anyway) so that no muon is cut here
        planes = [{'dz': 0.0001, 'dx': 20.0, 'dy': 20.0, 'position': z_transition}] + planes

    # The muons stay on the GPU between the planes, where they are selected: only the selected ones are copied back.
    # The weights are not used by the kernel, so they stay on the CPU (selected with the mask copied to the host).
    muons_charge = muons_charge.to(device)

    use_symmetry_stage = use_symmetry
    for i, plane in enumerate(planes):
        is_transition = environment_spectrometer is not None and i == 0
        if muons_positions.shape[0] == 0:
            print("No muons left to propagate.")
            break

        sens_z = n_steps * step_length if plane is None else plane['position'] - plane['dz'] / 2
        print(f"Using CUDA for propagation... (plane {i}, z={sens_z:.2f})")

        out_position, out_momenta = propagate_muons_with_cuda(
            muons_positions,
            muons_momenta,
            muons_charge,
            environment,
            sens_z,
            n_steps,
            step_length,
            use_symmetry_stage,
            seed + i,  # different random numbers for each plane
            device,
            to_cpu=False,
        )

        if plane is not None:
            # Built in place and without abs(), to avoid float temporaries as large as the muon sample on the GPU
            in_sens_plane = out_position[:, 2] >= (plane['position'] - plane['dz'] / 2)
            in_sens_plane &= out_position[:, 0] < plane['dx'] / 2
            in_sens_plane &= out_position[:, 0] > -plane['dx'] / 2
            in_sens_plane &= out_position[:, 1] < plane['dy'] / 2
            in_sens_plane &= out_position[:, 1] > -plane['dy'] / 2
            # Indices of the selected muons: counts them without in_sens_plane.sum(), which makes an int64 copy of the mask
            selected = in_sens_plane.nonzero().squeeze(1)
            print(f"Plane {i} (Z={plane['position']}): {selected.numel()} muons remaining.")
            if return_all or is_transition:
                out_momenta.masked_fill_(~in_sens_plane.unsqueeze(1), 0.0)  # no int64 index of the muons, unlike out_momenta[~mask] = 0
            else:
                out_momenta = out_momenta[selected]
                out_position = out_position[selected]
                muons_charge = muons_charge[selected]
                if weights is not None:
                    weights = weights[selected.cpu()]
            del in_sens_plane, selected

        # Feed outputs as inputs for the next plane
        muons_positions = out_position
        muons_momenta = out_momenta
        if is_transition:
            print(f"Switching to the spectrometer field from {field_spectrometer}.")
            environment = environment_spectrometer
            use_symmetry_stage = use_symmetry_spectrometer
    

    # === Build output dict ===
    out_position = out_position.cpu()
    out_momenta = out_momenta.cpu()
    output = {
        'px': out_momenta[:, 0],
        'py': out_momenta[:, 1],
        'pz': out_momenta[:, 2],
        'x': out_position[:, 0],
        'y': out_position[:, 1],
        'z': out_position[:, 2],
        'pdg_id': muons_charge.cpu() * (-13),
    }
    if weights is not None:
        output['weight'] = weights.cpu()
        print("Number of HITS (weighted)", weights.sum().item())

    if save_dir is not None:
        t1 = time.time()
        with h5py.File(save_dir, 'w') as f:
            for key, value in output.items():
                f.create_dataset(key, data=value.numpy())
        print(f"Data saved to {save_dir}, took {time.time() - t1:.2f} seconds.")
    return output



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--h', dest='histogram_dir', type=str, default='cuda_muons/data/',
                        help='Path to the histogram file')
    parser.add_argument('-muons', '--f', dest='input_file', type=str,
                        default='data/muons/full_sample_after_target.h5',
                        help='Path to input muon file (.npy, .pkl, .h5).')
    parser.add_argument('-n_muons', '--n', dest='n_muons', type=int, default=0,
                        help='Maximum number of muons to load (0 = all)')
    parser.add_argument('--n_steps', type=int, default=5000,
                        help='Number of steps for simulation')
    parser.add_argument("-sens_plane", type=float, nargs='+', default=[82, 91], help="Position(s) of the sensitive plane in z (m). Can specify multiple values separated by space.")
    parser.add_argument('-field_mode', type=str, default='simulate', choices=['uniform', 'read_file', 'simulate'],
                        help="Magnetic field: 'uniform' (uniform field per ARB8 block), 'read_file' (load field map "
                             "from -field_file), 'simulate' (FEM field map with snoopy, slow; saved to -field_file if given)")
    parser.add_argument('-field_file', type=str, default=None,
                        help="Field map h5 file (datasets 'B' and 'd_space'). Read with -field_mode read_file, "
                             "written with -field_mode simulate.")
    parser.add_argument('-field_spectrometer', type=str, default=None,
                        help="Spectrometer field map h5 file (datasets 'B' and 'd_space'), same format as -field_file.")
    parser.add_argument('-remove_cavern', dest='add_cavern', action='store_false',
                        help='Remove the cavern from simulation')
    parser.add_argument('-expanded_sens_plane', action='store_true',
                        help='Use extended sensitive plane dimensions')
    parser.add_argument('-plot_data', action='store_true', help='Plot histograms')
    parser.add_argument('-SND', action='store_true', help='Use SND detector geometry')
    parser.add_argument('-diluted_iron', action='store_true', help='Use diluted field map')
    parser.add_argument('-params', type=str, default='TRY6',
                        help='Magnet parameters: name or file path. '
                        f"Available: {', '.join(params_lib.params.keys())}. 'test' = manual input.")
    parser.add_argument('-seed', type=int, default=0,
                        help='Random seed for the propagation (plane i uses seed + i). -1 = random seed.')
    parser.add_argument('--gpu', dest='gpu', type=int, default=0,
                        help='GPU index to use')
    parser.add_argument('-NI_from_B', action='store_true', help='Derive NI from B')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='If provided, save output to this path (HDF5 file, one dataset per variable), '
                             'e.g. data/outputs/outputs_cuda.h5.')
    args = parser.parse_args()
    if args.field_mode == 'read_file' and args.field_file is None:
        parser.error("-field_mode read_file requires -field_file")

    # Load params
    if args.params == 'test':
        params = eval(input("Enter the params as a Python list (e.g., [1.0, 2.0, 3.0]): "))
    elif args.params in params_lib.params:
        params = params_lib.params[args.params]
    elif os.path.isfile(args.params):
        with open(args.params, 'r') as f:
            params = [float(line.strip()) for line in f]
    else:
        raise ValueError(f"Invalid params: {args.params}. Must be a name or file path. "
                         f"Available: {', '.join(params_lib.params.keys())}.")
    params = np.asarray(params).reshape(-1, 15)

    # Load muons
    time0 = time.time()
    input_file = args.input_file
    print(f"Loading muons from {input_file}")
    if input_file.endswith('.npy') or input_file.endswith('.pkl'):
        muons_iter = np.load(input_file, allow_pickle=True, mmap_mode='r')
        muons = muons_iter[:args.n_muons].copy() if args.n_muons > 0 else muons_iter[:].copy()
    elif input_file.endswith('.h5'):
        with h5py.File(input_file, 'r') as f:
            n = args.n_muons if args.n_muons > 0 else None
            muons = np.stack([f[k][:n] for k in ('px', 'py', 'pz', 'x', 'y', 'z', 'pdg', 'weight')],
                             axis=1).astype(np.float64)
    print(f"Loaded {muons.shape[0]} muons. Took {time.time() - time0:.2f} seconds.")

    # Sensitive plane
    dx, dy = (9.0, 6.0) if args.expanded_sens_plane else (4.0, 6.0)
    sensitive_film_params = [{'dz': 0.0001, 'dx': dx, 'dy': dy, 'position':pos} for pos in args.sens_plane] if args.sens_plane is not None else None

    # Run
    t_run_start = time.time()
    output = run_from_params(
        params, muons, sensitive_film_params,
        histogram_dir=args.histogram_dir,
        n_steps=args.n_steps,
        fSC_mag=False,
        field_mode=args.field_mode,
        NI_from_B=args.NI_from_B,
        use_diluted=args.diluted_iron,
        add_cavern=args.add_cavern,
        field_map_file=args.field_file,
        field_spectrometer=args.field_spectrometer,
        SND=args.SND,
        save_dir=args.save_dir,
        seed=None if args.seed == -1 else args.seed,
        device=args.gpu,
    )
    print(f"Run completed in {time.time() - t_run_start:.2f} seconds.")

    if args.plot_data:
        import matplotlib.pyplot as plt
        out_dir = 'plots/outputs'
        os.makedirs(out_dir, exist_ok=True)
        input_data = {k: muons[:, i] for i, k in enumerate(
            ['px', 'py', 'pz', 'x', 'y', 'z', 'pdg_id', 'weight'])}
        print(f"Number of INPUTS: {muons.shape[0]}  (weighted: {muons[:,7].sum().item():.1f})")
        print(f"Number of OUTPUTS: {output['x'].shape[0]}  (weighted: {output['weight'].sum().item():.1f})")
        for key, values in output.items():
            plt.figure()
            plt.hist(input_data[key], bins='auto', histtype='step', label='Input', linewidth=1.5, log=True)
            plt.hist(values, bins='auto', histtype='step', label='Output', linewidth=1.5, log=True)
            plt.title(f"Histogram of {key} (CUDA_MUONS)")
            plt.xlabel(key)
            plt.ylabel('Counts')
            plt.legend()
            plt.tight_layout()
            plt.savefig(f'{out_dir}/{key}_hist.png')
            plt.close()
        print(f"Histograms saved in {out_dir}")
