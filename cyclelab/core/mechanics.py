from copy import copy
from itertools import product
from math import pi, sqrt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from cyclelab.core.thermal import interpolate, slip_weights
SQ2 = sqrt(2)
DEVIATOR = np.array([[1 / SQ2, 1 / sqrt(6), 0, 0, 0],
                     [-1 / SQ2, 1 / sqrt(6), 0, 0, 0],
                     [0, -2 / sqrt(6), 0, 0, 0],
                     [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]])
VOLUME = np.array([1., 1., 1., 0., 0., 0.])
SIGN = np.array(list(product((-1., 1.), repeat=3)))


def constitutive(E, nu):
    G = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    return 2 * G * np.eye(6) + lam * np.outer(VOLUME, VOLUME)


def strain_matrix(point, length):
    shape = 1 + SIGN * point
    derivatives = np.stack([SIGN[:, i] * np.prod(np.delete(shape, i, axis=1), axis=1)
                            for i in range(3)], axis=0) / 4 / np.asarray(length)[:, None]
    a, b, c = derivatives
    matrix = np.zeros((6, 24))
    matrix[0, 0::3], matrix[1, 1::3], matrix[2, 2::3] = a, b, c
    matrix[3, 0::3], matrix[3, 1::3] = b / SQ2, a / SQ2
    matrix[4, 0::3], matrix[4, 2::3] = c / SQ2, a / SQ2
    matrix[5, 1::3], matrix[5, 2::3] = c / SQ2, b / SQ2
    return matrix


def coordinates(cuts, subdivisions):
    return np.concatenate([np.linspace(a, b, n, endpoint=False)
                           for a, b, n in zip(cuts[:-1], cuts[1:], subdivisions, strict=True)] + [[cuts[-1]]])


def build_patch(section, material, cells, refinement, *, restraint=0.0, thermal_endpoint_pair=False, face_maps=False):
    if not 0 <= restraint <= 1:
        raise ValueError("Normal restraint must be between zero and one")
    pitch = section["section_pitch_um"]
    # A square of equal area represents the circular pillar. Its edges are exactly mesh-aligned.
    radius = section["post_diameter_um"] / 4 * sqrt(pi)
    cuts = [-1.5 * pitch] + [k * pitch + s for k in range(cells)
                             for s in (-pitch / 2, -radius, radius)] + [(cells - .5) * pitch]
    zcuts = [-float(section.get("probe_um",48)), 0., 5., 8.5, 9.5, 14.5, 15.5, 19., 24., 74.]
    xy = coordinates(cuts, [refinement] * (len(cuts) - 1))
    z = coordinates(zcuts, [3 * refinement, refinement, refinement, 1, 2 * refinement,
                           1, refinement, refinement, 3 * refinement])
    dimensions = (len(xy), len(xy), len(z))
    positions = np.stack(np.meshgrid(xy, xy, z, indexing="ij"), axis=-1).reshape(-1, 3)
    base = np.arange(len(positions)).reshape(dimensions)
    ix, iy, iz = np.meshgrid(*(np.arange(n - 1) for n in dimensions), indexing="ij")
    ec = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)
    nodes = np.stack([base[tuple((ec + offset).T)] for offset in ((SIGN + 1) / 2).astype(int)], axis=1)
    dof = (3 * nodes[:, :, None] + np.arange(3)).reshape(-1, 24)
    centers = positions[nodes].mean(axis=1)
    length = positions[nodes[:, -1]] - positions[nodes[:, 0]]
    x, y, depth = centers.T
    near_x = np.rint(x / pitch)
    near_y = np.rint(y / pitch)
    in_post = ((near_x >= 0) & (near_y >= 0) & (abs(x - near_x * pitch) < radius)
               & (abs(y - near_y * pitch) < radius))
    film = (depth > 0) & (depth < 24)
    tags = np.full(len(dof), "si", dtype="U7")
    tags[film] = "wluf"
    for a, b, tag in zip(zcuts[1:8], zcuts[2:9], ("cu", "ni", "imc", "snag", "imc", "ni", "cu")):
        tags[(depth > a) & (depth < b) & in_post] = tag
    corner = (near_x == 0) & (near_y == 0) & (tags == "snag")
    interior = (near_x == cells - 1) & (near_y == cells - 1) & (tags == "snag")
    # Top, middle and carrier temperature increments are independent thermal load columns.
    temp_region = np.where(depth < 0, 0, np.where(depth < 24, 1, 2))
    alpha_si = material["si"][2] * 1e-6
    C_solder = constitutive(*material["snag"][:2])
    n = 3 * len(positions)
    right = np.zeros((n, 11))
    volumes = np.prod(length, axis=1)
    moment = {label: np.zeros((6, n)) for label in ("corner", "interior", "interface",
                                                    "mid_solder", "lower_interface")}
    selected = {
        "corner": corner,
        "interior": interior,
        "interface": corner & (depth >= 13.25),
        "mid_solder": corner & (depth < 13.25) & (depth > 10.75),
        "lower_interface": corner & (depth <= 10.75),
    }
    groups = {}
    for element, (geometry, tag) in enumerate(zip(length, tags, strict=True)):
        key = (*np.round(geometry, 9), tag)
        groups.setdefault(key, []).append(element)
    row_blocks, col_blocks, value_blocks = [], [], []
    for key, elements in groups.items():
        ids = np.array(elements)
        geometry = length[ids[0]]
        volume = volumes[ids[0]]
        E, nu, alpha = material[key[-1]]
        C = constitutive(E, nu)
        B0 = strain_matrix((0, 0, 0), geometry)
        stiffness = np.zeros((24, 24))
        for point in product((-1 / sqrt(3), 1 / sqrt(3)), repeat=3):
            B = strain_matrix(point, geometry)
            stiffness += B.T @ C @ B * volume / 8
        dofs = dof[ids]
        row_blocks.append(np.repeat(dofs, 24, axis=1).astype("int32").ravel())
        col_blocks.append(np.tile(dofs, (1, 24)).astype("int32").ravel())
        value_blocks.append(np.tile(stiffness.ravel(), len(ids)))
        thermal = volume * (B0.T @ C @ VOLUME) * (alpha * 1e-6)
        for col in range(3):
            np.add.at(right[:, col], dofs[temp_region[ids] == col].ravel(),
                      np.tile(thermal, np.count_nonzero(temp_region[ids] == col)))
        solder_dofs = dofs[corner[ids]]
        eigen = volume * B0.T @ C @ DEVIATOR
        for col in range(5):
            np.add.at(right[:, 6 + col], solder_dofs.ravel(), np.tile(eigen[:, col], len(solder_dofs)))
        for label, mask in selected.items():
            probes = dofs[mask[ids]].ravel()
            for row in range(6):
                np.add.at(moment[label][row], probes, np.tile(volume * B0[row], len(probes) // 24))
    matrix = coo_matrix((np.concatenate(value_blocks),
                         (np.concatenate(row_blocks), np.concatenate(col_blocks))), shape=(n, n)).tocsc()
    del row_blocks, col_blocks, value_blocks
    top = positions[:, 2] == z[-1]
    bottom = positions[:, 2] == z[0]
    boundary = (3 * np.flatnonzero(top | bottom)[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(n), boundary)
    u = np.zeros_like(right)
    X, Y, Z = positions.T
    # Independently prescribed Si remote thermal dilation, two tangential slips and the top gap.
    u[0::3, 0] = np.where(bottom, alpha_si * X, 0)
    u[1::3, 0] = np.where(bottom, alpha_si * Y, 0)
    u[2::3, 0] = np.where(bottom, alpha_si * Z, 0)
    u[0::3, 2] = np.where(top, alpha_si * X, 0)
    u[1::3, 2] = np.where(top, alpha_si * Y, 0)
    u[2::3, 2] = np.where(top, alpha_si * (Z - 24), 0)
    u[0::3, 3] = top
    u[1::3, 4] = top
    u[2::3, 5] = top
    if thermal_endpoint_pair:
        u, right = u[:, :6].copy(), right[:, :6].copy()
        factor = splu(matrix[free][:, free], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                      options={"SymmetricMode": True})
        u[free] = factor.solve((right-matrix @ u)[free])
        del factor
    else:
        u[free] = splu(matrix[free][:, free]).solve((right - matrix @ u)[free])
    top_z = 3 * np.flatnonzero(top) + 2
    reaction = (matrix @ u - right)[top_z].sum(axis=0)
    assert reaction[5] > 0
    free_gap = -reaction / reaction[5]
    if thermal_endpoint_pair:
        fixed = (moment["corner"][2] @ u)/volumes[corner].sum()
        residual = float(np.max(abs((matrix @ u-right)[free])))/float(abs(reaction[5]))
        if residual > 1e-8:
            raise ArithmeticError(f"The refined patch failed force balance: {residual:g}")
        if face_maps:
            # Condense the corner average against all three boundary components.
            # Eliminate the interior with the actual stiffness, independently of
            # the uniform translations used to construct the six port response.
            m = moment["corner"][2]/volumes[corner].sum()
            h0 = np.zeros(3)
            for tag in np.unique(tags):
                young,nu,alpha = material[tag]
                np.add.at(h0,temp_region[tags==tag],volumes[tags==tag]*(alpha*1.e-6)**2*3*young/(1-2*nu))
            faces = dict(xyz=positions, K=matrix, right=right[:,:3], functional=m, thermal=h0,
                         coefficient=fixed, lift=u)
            faces["planes"] = _dirichlet_map(faces,top|bottom)
            faces["box"] = _dirichlet_map(faces,top|bottom|(X==xy[0])|(X==xy[-1])|(Y==xy[0])|(Y==xy[-1]))
            return faces
        return {"endpoints": (fixed+fixed[5]*free_gap, fixed),
                "mesh": {"cells_per_axis": cells, "refinement": refinement, "elements": len(dof),
                         "free_dof": len(free), "outer_solder_elements": int(corner.sum()), "residual": residual}}
    reference = np.eye(11)
    # The remote normal spring pulls the free gap toward the supplied gap (column 5).
    # restraint = k_remote / (k_remote + k_patch).
    reference[5] = (1 - restraint) * (reference[5] + free_gap) + restraint * reference[5]
    maps = {}
    for label, select in selected.items():
        if not np.any(select):
            continue
        strain = moment[label] @ u / volumes[select].sum()
        elastic = strain.copy()
        elastic[:, 1] -= material["snag"][2] * 1e-6 * VOLUME
        if label != "interior":
            elastic[:, 6:] -= DEVIATOR
        maps[label] = (strain @ reference, C_solder @ elastic @ reference)
    stress = maps["corner"][1]
    H = -DEVIATOR.T @ stress[:, 6:]
    if np.max(abs(H - H.T)) > 1e-5:
        raise ArithmeticError("Condensed solder stiffness failed reciprocity")
    eigenvalues = np.linalg.eigvalsh(H)
    if eigenvalues[0] <= 0:
        raise ArithmeticError("Condensed solder stiffness is not positive")
    return {"maps": maps, "gap": reference[5], "stiffness": H,
            "mesh": {"cells_per_axis": cells, "refinement": refinement, "elements": len(dof),
                     "free_dof": len(free), "outer_solder_elements": int(corner.sum()),
                     "residual": float(np.max(abs((matrix @ u - right)[free]))) / float(abs(reaction[5]) or 1)}}


def four_corners(package, material):
    section = package.experiment["section"]
    config = package.experiment["pilot_assumptions"]
    width, inset = section["die_width_mm"], section["corner_inset_mm"]
    cell_half = package.dx_mm / 2
    lo = package.origin + cell_half
    hi = package.origin + width - cell_half
    n = package.nxy
    interpolation = (package.dx_mm, package.nx, package.ny)
    coord, axis = slip_weights(width, inset, material["si"], section, material,
                               config["effective_post_area_fraction"])

    def select_corner(sx, sy):
        x = package.origin[0] + (0 if sx > 0 else width)
        y = package.origin[1] + (0 if sy > 0 else width)
        cx, cy = x + sx * inset, y + sy * inset
        points_x = np.c_[x + sx * coord, np.full(len(coord), cy)]
        points_y = np.c_[np.full(len(coord), cx), y + sy * coord]
        transfer = np.zeros((4 * n, 6))
        base = interpolate([[cx, cy]], *interpolation).ravel()
        junction = interpolate(np.clip([[cx, cy]], lo, hi), *interpolation).ravel()
        transfer[:n, 0] = transfer[n:2*n, 0] = base / 2
        transfer[2*n:3*n, 1] = transfer[3*n:, 2] = junction
        for col, points in enumerate((points_x, points_y), 3):
            weight = axis @ interpolate(points, *interpolation)
            transfer[:n, col] = transfer[n:2*n, col] = -weight / 2
            transfer[3*n:, col] = axis @ interpolate(np.clip(points, lo, hi), *interpolation)
        return transfer

    return {label: select_corner(*direction) for label, direction in
            zip(("SW", "NW", "SE", "NE"), product((1, -1), repeat=2), strict=True)}


def port_maps(local, macro, control, observed, *, shared_thermal_factor=False):
    material = local["material_MPa_poisson_ppm_K"]
    section = macro["section"]
    if shared_thermal_factor:
        patch = build_patch(section, material, control["patch_cells_per_axis"], control["patch_refinement"],
                            thermal_endpoint_pair=True)
        endpoints, meshes = patch["endpoints"], [patch["mesh"]]*2
    else:
        endpoints, meshes = [], []
        for restraint in (0, 1):
            patch = build_patch(section, material, control["patch_cells_per_axis"],
                                control["patch_refinement"], restraint=restraint)
            endpoints.append(patch["maps"]["corner"][0][2, :6])
            meshes.append(patch["mesh"])
    boundaries = [(r, q) for r, q in product(observed["restraints"], observed["remote_gap_fill_expansion_fraction"])
                  if r or q == 0]
    alpha_height = material["wluf"][2] * 1e-6 * sum(section["post_stack_um"])
    maps = []
    for restraint, gap in boundaries:
        weights = (1 - restraint) * endpoints[0][:5] + restraint * endpoints[1][:5]
        weights[1] += restraint * endpoints[1][5] * alpha_height * gap
        maps.append(weights.tolist())
    return {"boundaries": boundaries, "strain_map_per_port": maps, "patches": meshes}


def reference_patch_identity(physics, nominal):
    from hashlib import sha256
    from json import dumps

    geometry = [physics["wluf-corner"]["material_MPa_poisson_ppm_K"], physics["wluf-two-layouts"]["section"], nominal]
    return sha256(dumps(geometry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def reference_patch_family(physics, nominal):
    """Qualify a common geometry once for all reference schedule cases."""
    local, macro = physics["wluf-corner"], physics["wluf-two-layouts"]
    boundaries = nominal["boundaries"]
    patch = nominal["patches"][0]
    observed = {"restraints": list(dict.fromkeys(row[0] for row in boundaries)),
                "remote_gap_fill_expansion_fraction": sorted({row[1] for row in boundaries})}
    maps = {}
    residuals = {}
    for refinement in (patch["refinement"]-1, patch["refinement"]):
        setup = {"patch_cells_per_axis": patch["cells_per_axis"], "patch_refinement": refinement}
        refined = port_maps(local, macro, setup, observed, shared_thermal_factor=True)
        if [tuple(row) for row in refined["boundaries"]] != [tuple(row) for row in boundaries]:
            raise ArithmeticError("Patch refinement changed the far-field family")
        residuals[str(refinement)] = refined["patches"][0]["residual"]
        maps[str(refinement)] = refined["strain_map_per_port"]
    nominal_weights = np.asarray(nominal["strain_map_per_port"])
    reference_weights = np.asarray(maps[str(patch["refinement"])])
    error = float(np.abs(reference_weights-nominal_weights).max())
    if error > 1e-10:
        raise ArithmeticError(f"The shared patch factor changed the nominal mechanical map: {error:g}")
    return {"geometry_sha256": reference_patch_identity(physics, nominal), "maps": maps,
            "patch_residuals": residuals, "nominal_map_error": error}


def drives_and_ports(package, offsets, material):
    n = package.nxy
    width = package.experiment["section"]["die_width_mm"]
    x, y = np.meshgrid((np.arange(package.nx) + .5) * package.dx_mm,
                       (np.arange(package.ny) + .5) * package.dx_mm)
    indices, transfers, names = [], [], []
    drives = np.zeros((4*n, len(offsets)))
    for index, (ox, oy) in enumerate(offsets):
        mask = ((x >= ox) & (x < ox + width) & (y >= oy) & (y < oy + width)).ravel()
        if abs(mask.sum() * package.dx_mm**2 - width**2) > 1e-8:
            raise ArithmeticError("Power mask area differs from the chip area")
        nodes = np.flatnonzero(mask) + 3*n
        drives[nodes, index] = 1 / len(nodes)
        indices.extend(nodes)
        view = copy(package)
        view.origin = np.array([ox, oy])
        for label, transfer in four_corners(view, material).items():
            names.append(f"{chr(ord('A') + index)}-{label}")
            transfers.append(transfer[:, :5])
    if len(set(indices)) != len(indices) or not np.allclose(drives.sum(axis=0), 1):
        raise ArithmeticError("Overlapping die or nonconservative power sources")
    nominal_watts = package.experiment["trace"]["compute_extra_W"]
    if not np.allclose(drives[:, 1] * nominal_watts, package.power, atol=1e-15, rtol=0):
        raise ArithmeticError("The existing chip B source was not recovered")
    return np.asarray(indices), np.column_stack(transfers), names, drives


def independent_solder_waveforms(thermal, experiment, material, patch_response, *, objective=False, faces=None):
    """Drive a local solder patch with displacements from a full 3D package."""
    section, config = experiment["section"], experiment["pilot_assumptions"]
    carrier = section["carrier_thickness_um"]*1e-3
    gap = sum(section["post_stack_um"])*1e-3
    die_top = carrier+gap+section["die_thickness_um"]*1e-3
    probe_um = float(section.get("probe_um",48))
    carrier_probe = carrier-probe_um*1.e-3
    if not np.isclose(section["die_thickness_um"], 50.) or not np.isclose(gap, .024):
        raise ValueError("The global model and local solder patch require the same layer thicknesses")
    supplements = [carrier-float(h)*.001 for h in section.get("probe_grid",[])]
    z = np.unique(np.r_[thermal.z_faces_mm, carrier_probe, supplements])
    x, y = thermal.x_faces_mm, thermal.y_faces_mm
    shape = (len(x), len(y), len(z))
    nodes = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    elements = np.indices(tuple(n-1 for n in shape)).reshape(3, -1).T
    coords = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
    offsets = ((SIGN+1)/2).astype(int)
    connectivity = nodes[tuple((elements[:, None, :]+offsets).transpose(2, 0, 1))]
    centers = (coords[connectivity[:, 0]]+coords[connectivity[:, -1]])/2
    in_chip = np.zeros(len(centers), dtype=bool)
    for bounds in thermal.chip_bounds_mm:
        in_chip |= np.all((centers[:, :2] >= bounds[:, 0]) & (centers[:, :2] < bounds[:, 1]), axis=1)
    select = (centers[:, 2] < carrier) | in_chip
    centers, connectivity = centers[select], connectivity[select]
    length = coords[connectivity[:, -1]]-coords[connectivity[:, 0]]
    dofs = (3*connectivity[:, :, None]+np.arange(3, dtype=np.int32)).reshape(-1, 24)
    n = 3*len(coords)

    # Pillar layers act in series. The pillar and WLUF act in parallel.
    parts = np.asarray([material[tag] for tag in ("cu", "ni", "imc", "snag")])
    weights = np.asarray(section["post_stack_um"])/(gap*1e3)
    modulus_post = 1/(weights @ (1/parts[:, 0]))
    fill = np.asarray(material["wluf"])
    fraction = config["effective_post_area_fraction"]
    modulus = fraction*modulus_post+(1-fraction)*fill[0]
    joint = (modulus, fraction*(weights @ parts[:, 1])+(1-fraction)*fill[1],
             (fraction*modulus_post*(weights @ parts[:, 2])+(1-fraction)*fill[0]*fill[2])/modulus)
    joint_mask = (centers[:, 2] >= carrier) & (centers[:, 2] < carrier+gap)
    fields = (material["si"], joint)

    groups = {}
    for i, geometry in enumerate(np.round(length, 11)):
        groups.setdefault((*geometry, int(joint_mask[i])), []).append(i)
    rows, columns, values, coupling = [], [], [], np.empty_like(dofs, dtype=float)
    gauss = tuple(product((-1/sqrt(3), 1/sqrt(3)), repeat=3))
    for (*dimensions, group), members in groups.items():
        volume = np.prod(dimensions)
        E, nu, alpha = fields[group]
        C = constitutive(E, nu)
        K = np.zeros((24, 24))
        for point in gauss:
            B = strain_matrix(point, dimensions)
            K += B.T @ C @ B * (volume/8)
        coupling[members] = (strain_matrix((0, 0, 0), dimensions).T @ C @ VOLUME)*(volume*alpha*1e-6)
        active = dofs[members]
        rows.append(np.repeat(active, 24, axis=1).ravel())
        columns.append(np.tile(active, (1, 24)).ravel())
        values.append(np.tile(K.ravel(), len(members)))
    matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(n, n)).tocsc()
    del rows, columns, values
    pinned = (0, 1, 2, 3*nodes[-1, 0, 0]+1, 3*nodes[-1, 0, 0]+2, 3*nodes[0, -1, 0]+2)
    free = np.setdiff1d(np.unique(dofs), pinned)
    matrix = matrix[free][:, free]
    inset = section["corner_inset_mm"]
    names, directions, probes, endpoints = [], [], [], []
    observation = np.zeros((n, 12*len(thermal.chip_bounds_mm)))
    bottom_idx, top_idx = (int(np.argmin(abs(z-h))) for h in (carrier_probe, die_top))
    for chip, bounds in enumerate(thermal.chip_bounds_mm):
        for label, (sx, sy) in zip(("SW", "NW", "SE", "NE"), product((1, -1), repeat=2), strict=True):
            xy = np.array([bounds[0, int(sx < 0)], bounds[1, int(sy < 0)]])+inset*np.array([sx, sy])
            ix, iy = (int(np.searchsorted(axis, pos)-1) for axis, pos in zip((x, y), xy))
            fx, fy = (float((pos-axis[i])/(axis[i+1]-axis[i])) for axis, pos, i in zip((x, y), xy, (ix, iy)))
            column = slice(3*len(names), 3*len(names)+3)
            for i, j in product((0, 1), repeat=2):
                weight = (fx if i else 1-fx)*(fy if j else 1-fy)
                top_node = 3*nodes[ix+i, iy+j, top_idx]
                bottom_node = 3*nodes[ix+i, iy+j, bottom_idx]
                observation[top_node:top_node+3, column] += np.eye(3)*weight
                observation[bottom_node:bottom_node+3, column] -= np.eye(3)*weight
            names.append(f"{chr(65+chip)}-{label}")
            directions.append([sx, sy, 1.])
            probes.extend([[*xy, carrier_probe], [*xy, carrier+gap/2], [*xy, die_top]])
            endpoints.append([*xy, carrier_probe])
    right = observation[free]
    if objective or faces is not None:
        return _objective_history(thermal, experiment, material, patch_response, faces,
            x,y,z,coords,nodes,centers,dofs,coupling,free,matrix,names,probes,
            directions,observation,bottom_idx,top_idx,modulus)
    adjoint = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                   options={"SymmetricMode": True}).solve(right)
    residual = float(np.max(np.abs(matrix @ adjoint-right)))
    if not np.isfinite(residual) or residual > 1e-7:
        raise ArithmeticError(f"The free package elastic solve failed equilibrium: {residual:g}")
    influence = np.zeros_like(observation)
    influence[free] = adjoint
    opening = np.zeros((len(thermal.time_s), observation.shape[1]))
    for begin in range(0, len(centers), 128):
        block = slice(begin, begin+128)
        rows = np.einsum("ec,eco->eo", coupling[block], influence[dofs[block]])
        opening += thermal.temperature_sampler(centers[block]) @ rows

    ports = thermal.temperature_sampler(np.asarray(probes)).reshape(len(opening), len(names), 3)
    local = opening.reshape(len(opening), len(names), 3)*1e3*np.asarray(directions)[None, :, :]
    # Remove the two Si face dilations already imposed by the local patch.
    local[:, :, 2] -= material["si"][2]*1e-6*(probe_um*ports[:, :, 0]+50*ports[:, :, 2])
    strain = (ports @ patch_response[:3] + local @ patch_response[3:])*1e6
    if not np.isfinite(strain).all():
        raise ArithmeticError("The independent global displacement produced nonfinite solder strain")
    return {"corners": names, "strain_ue": strain, "joint_rise_K": ports[:, :, 1], "interface_opening_um": local[:, :, 2],
            "probe_K": ports, "motion_um": local,
            "solid_elements": len(centers), "free_dof": len(free), "elastic_residual": residual,
            "joint_young_MPa": modulus}


def _dirichlet_map(system, skin):
    """Local thermal and prescribed-displacement rows for the solder volume average."""
    K, g = system["K"], system["functional"]
    mask = np.repeat(skin,3)
    b, f = np.flatnonzero(mask), np.flatnonzero(~mask)
    factor = splu(K[f][:,f], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                  options={"SymmetricMode":True})
    interior = factor.solve(g[f],trans="T")
    err = np.max(np.abs(K[f][:,f].T @ interior-g[f]))
    if err>1.e-9:
        raise ArithmeticError("Corner adjoint residual")
    return dict(boundary=b, free=f, weights=g[b]-K[f][:,b].T@interior,
                load=interior@system["right"][f], residual=float(err))


def _integrated_slope(x,y,z,nodes,xy,first,last):
    """Integral of the Q1 vertical-displacement gradient along the probe line.

    Lengths use the same unit. The returned nodal weights multiply u_z.
    Integrate exactly on each slab. At element interfaces average both traces.
    """
    def trace(axis,pt):
        left=int(np.searchsorted(axis,pt,side="left"))-1
        near=[j for j in (left,left+1) if 0<=j<len(axis) and abs(axis[j]-pt)<1.e-11]
        inds=[left] if not near else [near[0]-1,near[0]]
        inds=[j for j in inds if 0<=j<len(axis)-1]
        if not inds:
            raise ValueError("Probe outside solid")
        for j in inds:
            h=axis[j+1]-axis[j]
            v=(pt-axis[j])/h
            for r in (0,1):
                yield j+r,(v if r else 1-v)/len(inds),(2*r-1)/(h*len(inds))
    dz=np.diff(z[first:last+1])*0.5
    w=np.r_[dz,0.]+np.r_[0.,dz]
    out=np.zeros((nodes.size*3,2))
    for i,wi,di in trace(x,xy[0]):
        for j,wj,dj in trace(y,xy[1]):
            out[3*nodes[i,j,first:last+1]+2] += w[:,None]*np.array([di*wj,wi*dj])
    return out


def _face_interpolation(system,which,axes,nodes,base,sign):
    """Map ALL driven local nodes from the global Q1 field, in inward axes."""
    from scipy.sparse import csr_matrix
    b=system[which]["boundary"]
    points=system["xyz"][b[::3]//3]*sign*1.e-3+base
    cells=[]
    for axis,p in zip(axes,points.T,strict=True):
        if min(p)<axis[0]-1.e-11 or max(p)>axis[-1]+1.e-11:
            raise ValueError("The local patch crosses the global boundary")
        j=np.clip(np.searchsorted(axis,p)-1,0,len(axis)-2)
        cells.append((j,(p-axis[j])/(axis[j+1]-axis[j])))
    inds,coeff=[],[]
    for offset in product((0,1),repeat=3):
        c=nodes[tuple(a+h for (a,_),h in zip(cells,offset,strict=True))]
        w=np.prod([f if h else 1-f for (_,f),h in zip(cells,offset,strict=True)],axis=0)
        inds.append((3*c[:,None]+np.arange(3)).ravel())
        coeff.append((w[:,None]*sign*1.e3).ravel())
    # Global displacements are in mm and local displacements in micrometres.
    return csr_matrix((np.concatenate(coeff),(np.tile(np.arange(len(b)),8),np.concatenate(inds))),
                      shape=(len(b),nodes.size*3))


def _patch_state(system,which,boundary_values,theta):
    """Independent primal face solve, integrated elastic energy (pJ) and average strain."""
    K=system["K"]
    info=system[which]
    b,f=info["boundary"],info["free"]
    u=np.zeros(K.shape[0])
    u[b]=boundary_values
    rhs=system["right"]@theta
    u[f]=splu(K[f][:,f],permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,
              options={"SymmetricMode":True}).solve((rhs-K@u)[f])
    scale=max(1.,float(np.max(np.abs(rhs))),float(np.max(np.abs(K@u))))
    mismatch=float(np.max(abs((K@u-rhs)[f])))/scale
    energy=float((u@(K@u-2*rhs)+system["thermal"]@(theta*theta))*.5)
    direct=float(system["functional"]@u)
    adjoint=float(info["weights"]@u[b]+info["load"]@theta)
    if (not np.isfinite([energy,direct,adjoint,mismatch]).all() or energy < -1.e-6
            or mismatch>1.e-7 or abs(direct-adjoint)>1.e-12):
        raise ArithmeticError(("Independent face equilibrium/energy",energy,direct,adjoint,mismatch))
    return dict(ue=direct*1.e6,energy_pJ=max(0.,energy),residual=mismatch,dual_ue=abs(direct-adjoint)*1.e6)


def _objective_history(thermal, experiment, material, patch_response, faces,
                       x,y,z,coords,nodes,centers,dofs,coupling,free,matrix,names,probes,
                       directions,observation,bottom_idx,top_idx,modulus):
    """Small-strain kinematics from an elastic Q1 solid; the legacy rows stay available."""
    depth=float(experiment["section"].get("probe_um",48))
    carrier=experiment["section"]["carrier_thickness_um"]*.001
    H=depth+74.
    if abs((z[top_idx]-z[bottom_idx])*1.e3-H)>1e-10:
        raise ValueError("Local and global depth differ")
    axes=(x,y,z)
    signs=np.asarray(directions)
    corrected=observation.copy()
    for i in range(len(names)):
        corrected[:,3*i:3*i+2]+=_integrated_slope(x,y,z,nodes,probes[3*i][:2],bottom_idx,top_idx)
    rows=[corrected]
    modes=("planes","box")
    def face(i,which):
        return _face_interpolation(faces,which,axes,nodes,
                                    np.r_[probes[3*i][:2],carrier],signs[i])
    if faces is not None:
        rows.append(observation.reshape(len(coords)*3,-1,3)[:,:,:2].reshape(len(coords)*3,-1))
        for which in modes:
            rows.append(np.stack([face(i,which).T@faces[which]["weights"]*.001
                                  for i in range(len(names))],axis=1))
    rhs=np.column_stack(rows)
    factor=splu(matrix,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,options={"SymmetricMode":True})
    if faces is not None:
        # Re-express the same solution in a rotated frame; measure invariance of the
        # actual response operators, including their cornerwise local sign changes.
        rigid=np.stack([np.cross(a,coords).ravel() for a in np.eye(3)*1.e-5])
        rot=rigid@rhs*1.e3
        rotated=float(np.max(np.abs(rot[:,:24])))
        old_rotated=float(np.max(np.abs(rot[:,24:40])))
        face_rotated=float(np.max(np.abs(rot[:,40:]))*1.e6)
        if rotated>1.e-11 or abs(old_rotated-H*1.e-5)>1.e-11 or face_rotated>1.e-6:
            raise ArithmeticError(("Free-frame invariance",rotated,old_rotated,face_rotated))
    response=np.zeros((len(thermal.time_s),rhs.shape[1]))
    residual=0.
    # Working memory is bounded independently of the number of boundary diagnostics.
    for j in range(0,rhs.shape[1],24):
        cols=slice(j,j+24)
        op=rhs[free,cols]
        adjoint=factor.solve(op,trans="T")
        residual=max(residual,float(np.max(abs(matrix.T@adjoint-op))))
        influence=np.zeros_like(rhs[:,cols])
        influence[free]=adjoint
        del adjoint
        for begin in range(0,len(centers),128):
            batch=slice(begin,begin+128)
            r=np.einsum("ec,eco->eo",coupling[batch],influence[dofs[batch]])
            response[:,cols]+=thermal.temperature_sampler(centers[batch])@r
        del influence
    if not np.isfinite(residual) or residual>1.e-7:
        raise ArithmeticError(("Elastic adjoint residual",residual))
    ports=thermal.temperature_sampler(np.asarray(probes)).reshape(len(response),len(names),3)
    local=response[:,:24].reshape(ports.shape)*1.e3*signs
    local[:,:,2]-=material["si"][2]*1.e-6*(depth*ports[:,:,0]+50*ports[:,:,2])
    strain=(ports@patch_response[:3]+local@patch_response[3:])*1.e6
    if not np.isfinite(strain).all():
        raise ArithmeticError("Nonfinite signed strain")
    record=dict(corners=names,strain_ue=strain,joint_rise_K=ports[:,:,1],
                interface_opening_um=local[:,:,2],probe_K=ports,motion_um=local,
                solid_elements=len(centers),free_dof=len(free),elastic_residual=residual,
                joint_young_MPa=modulus)
    if faces is None:
        return record
    legacy=local.copy()
    legacy[:,:,:2]=response[:,24:40].reshape(len(local),8,2)*1.e3*signs[:,:2]
    slope=local[:,:,:2]-legacy[:,:,:2]
    old=(ports@patch_response[:3]+legacy@patch_response[3:])*1.e6
    histories=dict(original=old,objective=strain)
    for i,which in enumerate(modes):
        histories[which]=(response[:,40+i*8:48+i*8]*1.e3+ports@faces[which]["load"])*1.e6
    def extremum(u):
        span=np.ptp(u[1:],axis=0)
        k=int(np.argmax(span))
        return dict(J=float(span[k]),corner=names[k],corners=span.tolist(),
                    peak=int(np.argmax(u[1:,k])),valley=int(np.argmin(u[1:,k])),
                    closure=float(np.max(abs(u[0]-u[-1]))))
    measures={k:extremum(a) for k,a in histories.items()}
    # Primal replay at the revised critical corner's two extremal phases.
    point=measures["objective"]
    i=names.index(point["corner"])
    times=np.array([point["peak"],point["valley"]])+1
    load=np.zeros((len(coords)*3,2))
    for begin in range(0,len(centers),1024):
        batch=slice(begin,begin+1024)
        T=thermal.temperature_sampler(centers[batch],times_s=thermal.time_s[times])
        np.add.at(load,dofs[batch].ravel(),(coupling[batch][:,:,None]*T.T[:,None,:]).reshape(-1,2))
    field=np.zeros_like(load)
    field[free]=factor.solve(load[free])
    del factor
    primal=float(np.max(abs(matrix@field[free]-load[free]))/max(1.,float(np.max(abs(load)))))
    match=float(np.max(abs((field.T@rhs[:,:24]-response[times,:24])*1.e3)))
    energies={k:[] for k in measures}
    for j,it in enumerate(times):
        theta=ports[it,i]
        for which in modes:
            boundary=(face(i,which)@field[:,j]).reshape(-1,3)
            # The volume average and the energy are translation invariant.
            target=(boundary-boundary.mean(axis=0)).ravel()
            item=_patch_state(faces,which,target,theta)
            item["gap_ue"]=abs(item["ue"]-float(histories[which][it,i]))
            energies[which].append(item)
        for key,relative in (("original",legacy),("objective",local)):
            u=faces["lift"]@np.r_[theta,relative[it,i]]
            b=faces["right"]@theta
            e=float(.5*(u@(faces["K"]@u-2*b)+faces["thermal"]@(theta*theta)))
            energies[key].append(dict(energy_pJ=e,ue=float(histories[key][it,i])))
    record["boundary_strain_ue"]={k:histories[k] for k in modes}
    record["comparison"]=dict(extrema=measures,energy_at_objective=energies,
        rigid_um=rotated,old_rigid_um=old_rotated,face_rigid_ue=face_rotated,primal=primal,
        direct_um=match,tilt_peak_urad=float(abs(slope).max()*1.e6/H),
        tilt_span_urad=float(np.ptp(slope[1:],axis=0).max()*1.e6/H),
        false_slip_nm=float(np.ptp(slope[1:],axis=0).max()*1000),
        shear_span_nm=float(np.ptp(local[1:,:,:2],axis=0).max()*1000),
        error_ptp_ue=float(np.ptp(strain[1:]-old[1:],axis=0).max()),
        opening_span_nm=float(np.ptp(local[1:,:,2],axis=0).max()*1000))
    return record
