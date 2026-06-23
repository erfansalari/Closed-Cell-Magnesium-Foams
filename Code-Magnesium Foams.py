# =============================================================================
#
#            ABAQUS SCRIPT FOR RVE GENERATION, GEOMETRY, AND MESHING
#
#   This script combines a pore generation algorithm with Abaqus geometry
#   creation. It calculates sphere data, builds the RVE geometry in Abaqus/CAE,
#   meshes the part once, and creates duplicated models for both 
#   Mechanical and Thermal Micromechanics analyses to ensure identical meshes.
#
# =============================================================================

# --- Python Standard and Scientific Libraries ---
import numpy as np
import time
import itertools
from scipy.spatial import cKDTree

# --- Abaqus CAE Libraries ---
from abaqus import *
from abaqusConstants import *
from part import *
from material import *
from section import *
from assembly import *
from step import *
from interaction import *
from load import *
from mesh import *
from optimization import *
from job import *
from sketch import *
from visualization import *
from connectorBehavior import *

# =============================================================================
# USER CONFIGURATION
# =============================================================================

# --- Master Control Switch ---
# Choose the RVE generation method here. Options: 'HARD_WALL' or 'PERIODIC'
RVE_TYPE = 'PERIODIC'

# --- Abaqus Model Settings ---
# The script will build geometry/mesh in Model-1, then copy it to Model-2
MECH_MODEL_NAME = 'Model-1'
THERMAL_MODEL_NAME = 'Model-2'

# Element types to use (Linear Tet elements used by default)
MECH_ELEM_TYPE = C3D4
THERMAL_ELEM_TYPE = DC3D4

# --- RVE Parameters ---
BOX_SIDE_LENGTH = 10.0
TARGET_PACKING_DENSITY = 0.45

MIN_RADIUS = 0.5
MAX_RADIUS = 1.0
MIN_INTER_PORE_DISTANCE = 0.05

# --- Meshing Parameters ---
TARGET_ELEMENTS = 150000
MAX_ELEMENTS = 500000

# --- Verification Parameters ---
VOXEL_RESOLUTION = 128

# --- Simulation Tuning (Advanced) ---
INITIAL_RADIUS_SCALE = 0.2
INFLATION_RATE = 1.005
MAX_ITERATIONS_TOTAL = 100000
MAX_ITER_PER_STEP = 500
DT_INITIAL = 0.001
DT_MAX = 0.05
CONVERGENCE_FORCE_THRESH = 1e-4
CONVERGENCE_OVERLAP_THRESH = 1e-4
WALL_STIFFNESS = 1000.0

N_MIN=5; F_INC=1.1; F_DEC=0.5; ALPHA_START=0.1; F_ALPHA=0.99
LOG_INTERVAL = 4000

# --- Material Properties ---
Rho = 1.74e-9
modulus = 45e3
possion_ratio = 0.3
SpecificHeat = 1020e6
Conductivity = 160
thermal_ex = 26e-6

# =============================================================================
# PART 1: PORE GENERATION ALGORITHMS
# =============================================================================

def initialize_pores_in_cube(target_density, box_length, min_radius, max_radius, rve_type):
    print("--- PHASE 1 ({} Cube): Initialization ---".format(rve_type)); box_volume = box_length**3; target_sphere_volume = target_density * box_volume
    avg_radius_cubed = (max_radius**4 - min_radius**4) / (4 * (max_radius - min_radius)) if max_radius != min_radius else min_radius**3
    avg_pore_volume = (4.0/3.0) * np.pi * avg_radius_cubed; num_pores = int(target_sphere_volume / avg_pore_volume)
    print("Target Packing Density: {:.2f}, initializing {} pores...".format(target_density, num_pores))
    centers = np.random.rand(num_pores, 3) * box_length; radii = np.random.uniform(min_radius, max_radius, num_pores)
    box_dims = np.array([box_length, box_length, box_length]); print("Initialization complete.\n")
    return centers, radii, box_dims

def run_packing_simulation(centers, final_radii, box_dims, rve_type):
    print("\n--- PHASE 2 ({} Cube): Quasi-static Inflation ---".format(rve_type)); start_time = time.time()
    velocities, alpha, dt, steps_since_negative_p = np.zeros_like(centers), ALPHA_START, DT_INITIAL, 0
    current_scale, total_iter, last_log_iter = INITIAL_RADIUS_SCALE, 0, -1
    print("{:<11} {:<9} {:<12} {:<12} {:<11} SubIter".format('TotalIter', 'Scale%', 'PE', 'Max F', 'Overlap'))
    print("-" * 68)
    converged, max_overlap, max_force = False, np.inf, np.inf
    while total_iter < MAX_ITERATIONS_TOTAL:
        pe_at_start_of_cycle, max_force_at_start_of_cycle, max_overlap_at_start_of_cycle = np.inf, np.inf, np.inf
        if total_iter > 0: current_scale = min(current_scale * INFLATION_RATE, 1.0)
        current_radii = final_radii * current_scale
        for sub_iter in range(MAX_ITER_PER_STEP):
            total_iter += 1
            if rve_type == 'HARD_WALL': forces, pe, max_overlap = _calculate_forces_hard_wall(centers, current_radii, box_dims)
            elif rve_type == 'PERIODIC': forces, pe, max_overlap = _calculate_forces_periodic(centers, current_radii, box_dims)
            else: raise ValueError("Invalid RVE_TYPE '{}' specified.".format(rve_type))
            max_force = np.max(np.sqrt(np.sum(forces**2, axis=1))) if len(centers) > 0 else 0.0
            pe_at_start_of_cycle, max_force_at_start_of_cycle, max_overlap_at_start_of_cycle = pe, max_force, max_overlap
            f_dot_v = np.sum(forces * velocities)
            if f_dot_v > 0:
                steps_since_negative_p += 1
                if steps_since_negative_p > N_MIN: dt = min(dt * F_INC, DT_MAX); alpha *= F_ALPHA
            else: steps_since_negative_p = 0; dt *= F_DEC; alpha = ALPHA_START; velocities[:] = 0.0
            v_mag = np.sqrt(np.sum(velocities**2, axis=1, keepdims=True)); f_mag = np.sqrt(np.sum(forces**2, axis=1, keepdims=True))
            f_hat = np.divide(forces, f_mag, out=np.zeros_like(forces), where=f_mag > 1e-12)
            velocities = (1 - alpha) * velocities + alpha * v_mag * f_hat + forces * dt
            if rve_type == 'HARD_WALL': centers += velocities * dt
            elif rve_type == 'PERIODIC': centers = (centers + velocities * dt) % box_dims
            if max_force < CONVERGENCE_FORCE_THRESH and max_overlap < CONVERGENCE_OVERLAP_THRESH: break
        if total_iter // LOG_INTERVAL > last_log_iter // LOG_INTERVAL:
            scale_str = "{:.1f}%".format(current_scale*100)
            print("{:<11d} {:<9} {:<12.2e} {:<12.2e} {:<11.3f} {}".format(total_iter, scale_str, pe_at_start_of_cycle, max_force_at_start_of_cycle, max_overlap_at_start_of_cycle, sub_iter+1))
            last_log_iter = total_iter
        converged = current_scale >= 1.0 and max_force < CONVERGENCE_FORCE_THRESH and max_overlap < CONVERGENCE_OVERLAP_THRESH
        if converged:
            if last_log_iter != total_iter:
                scale_str = "{:.1f}%".format(current_scale*100)
                print("{:<11d} {:<9} {:<12.2e} {:<12.2e} {:<11.3f} {}".format(total_iter, scale_str, pe_at_start_of_cycle, max_force_at_start_of_cycle, max_overlap_at_start_of_cycle, sub_iter+1))
            break
    print("-" * 68)
    if converged: print("Success: Convergence reached at full scale!")
    else: print("\nWarning: Reached max total iterations.\nFAILED: Did not converge fully. Final overlap: {:.4f}, Max Force: {:.2e}".format(max_overlap, max_force))
    print("Simulation complete in {:.2f}s.\n".format(time.time() - start_time))
    return centers, final_radii

def _calculate_forces_hard_wall(centers, current_radii, box_dims):
    num_pores, forces, potential_energy, max_overlap = len(centers), np.zeros_like(centers), 0.0, 0.0
    if num_pores > 1:
        tree = cKDTree(centers); pairs = tree.query_pairs(r=2*np.max(current_radii) + MIN_INTER_PORE_DISTANCE)
        if pairs:
            p1_indices, p2_indices = np.array(list(pairs)).T; delta_vecs = centers[p1_indices] - centers[p2_indices]
            dist_sq = np.sum(delta_vecs**2, axis=1); min_center_dist = current_radii[p1_indices] + current_radii[p2_indices] + MIN_INTER_PORE_DISTANCE
            overlap_mask = dist_sq < min_center_dist**2
            if np.any(overlap_mask):
                dist_overlap = np.sqrt(dist_sq[overlap_mask]); overlap_amount = min_center_dist[overlap_mask] - dist_overlap
                max_overlap = np.max(overlap_amount); force_mags = overlap_amount; potential_energy = 0.5 * np.sum(overlap_amount**2)
                force_vecs = (delta_vecs[overlap_mask] / (dist_overlap[:, np.newaxis] + 1e-12)) * force_mags[:, np.newaxis]
                np.add.at(forces, p1_indices[overlap_mask], force_vecs); np.add.at(forces, p2_indices[overlap_mask], -force_vecs)
    for i in range(3):
        overlap_min = current_radii - centers[:, i]; overlap_max = (centers[:, i] + current_radii) - box_dims[i]
        if np.any(overlap_min > 0): forces[overlap_min > 0, i] += WALL_STIFFNESS * overlap_min[overlap_min > 0]
        if np.any(overlap_max > 0): forces[overlap_max > 0, i] -= WALL_STIFFNESS * overlap_max[overlap_max > 0]
    return forces, potential_energy, max_overlap

def _get_minimum_image_vector(delta, box_dims): return delta - box_dims * np.rint(delta / box_dims)
def _calculate_forces_periodic(centers, current_radii, box_dims):
    num_pores, forces, potential_energy, max_overlap = len(centers), np.zeros_like(centers), 0.0, 0.0
    if num_pores < 2: return forces, potential_energy, max_overlap
    tree = cKDTree(centers, boxsize=box_dims); max_interaction_dist = 2 * np.max(current_radii) + MIN_INTER_PORE_DISTANCE
    pairs = tree.query_pairs(r=max_interaction_dist)
    if pairs:
        p1_indices, p2_indices = np.array(list(pairs)).T; delta_vecs = _get_minimum_image_vector(centers[p1_indices] - centers[p2_indices], box_dims)
        dist_sq = np.sum(delta_vecs**2, axis=1); min_center_dist = current_radii[p1_indices] + current_radii[p2_indices] + MIN_INTER_PORE_DISTANCE
        overlap_mask = dist_sq < min_center_dist**2
        if np.any(overlap_mask):
            dist_overlap = np.sqrt(dist_sq[overlap_mask]); overlap_amount = min_center_dist[overlap_mask] - dist_overlap
            max_overlap = np.max(overlap_amount); potential_energy = 0.5 * np.sum(overlap_amount**2); force_mags = overlap_amount
            force_vecs = (delta_vecs[overlap_mask] / (dist_overlap[:, np.newaxis] + 1e-12)) * force_mags[:, np.newaxis]
            np.add.at(forces, p1_indices[overlap_mask], force_vecs); np.add.at(forces, p2_indices[overlap_mask], -force_vecs)
    return forces, potential_energy, max_overlap

def voxelize_hard_wall(pore_list, box_dims, resolution):
    print("\n--- Voxelization (Hard Wall Cube) ---"); start_time = time.time(); voxel_size = box_dims[0] / resolution
    grid_dims = np.ceil(box_dims / voxel_size).astype(int); structure_grid = np.ones(grid_dims, dtype=np.int8)
    x, y, z = [(np.arange(d) + 0.5) * voxel_size for d in grid_dims]
    for sphere in pore_list:
        radius, radius_sq = sphere['radius'], sphere['radius']**2; center = sphere['center']
        min_idx, max_idx = np.floor((center - radius) / voxel_size).astype(int), np.ceil((center + radius) / voxel_size).astype(int)
        min_idx, max_idx = np.maximum(0, min_idx), np.minimum(grid_dims, max_idx)
        if np.any(min_idx >= max_idx): continue
        sub_X, sub_Y, sub_Z = np.meshgrid(x[min_idx[0]:max_idx[0]], y[min_idx[1]:max_idx[1]], z[min_idx[2]:max_idx[2]], indexing='ij')
        grid_slice = (slice(min_idx[0], max_idx[0]), slice(min_idx[1], max_idx[1]), slice(min_idx[2], max_idx[2]))
        structure_grid[grid_slice][(sub_X - center[0])**2 + (sub_Y - center[1])**2 + (sub_Z - center[2])**2 < radius_sq] = 0
    print("Voxelization complete in {:.2f}s".format(time.time() - start_time)); return structure_grid, voxel_size

def voxelize_periodic(pore_list, box_dims, resolution):
    print("\n--- Voxelization (Periodic Cube) ---"); start_time = time.time(); voxel_size = box_dims[0] / resolution
    grid_dims = np.ceil(box_dims / voxel_size).astype(int); structure_grid = np.ones(grid_dims, dtype=np.int8)
    x, y, z = [(np.arange(d) + 0.5) * voxel_size for d in grid_dims]
    for sphere in pore_list:
        radius, radius_sq = sphere['radius'], sphere['radius']**2
        for offset in itertools.product([-1, 0, 1], repeat=3):
            center = sphere['center'] + np.array(offset) * box_dims
            min_idx, max_idx = np.floor((center - radius) / voxel_size).astype(int), np.ceil((center + radius) / voxel_size).astype(int)
            min_idx, max_idx = np.maximum(0, min_idx), np.minimum(grid_dims, max_idx)
            if np.any(min_idx >= max_idx): continue
            sub_X, sub_Y, sub_Z = np.meshgrid(x[min_idx[0]:max_idx[0]], y[min_idx[1]:max_idx[1]], z[min_idx[2]:max_idx[2]], indexing='ij')
            grid_slice = (slice(min_idx[0], max_idx[0]), slice(min_idx[1], max_idx[1]), slice(min_idx[2], max_idx[2]))
            structure_grid[grid_slice][(sub_X - center[0])**2 + (sub_Y - center[1])**2 + (sub_Z - center[2])**2 < radius_sq] = 0
    print("Voxelization complete in {:.2f}s".format(time.time() - start_time)); return structure_grid, voxel_size

# =============================================================================
# PART 2: ABAQUS GEOMETRY & MESHING
# =============================================================================

def create_rve_with_spherical_holes(model, box_size, sphere_data, rve_type):
    print("\n--- PHASE 3: Abaqus Geometry Creation ({}) ---".format(rve_type))
    start_time = time.time()
    
    if not sphere_data:
        print("Warning: No sphere data provided. Abaqus RVE creation skipped.")
        return
        
    assembly = model.rootAssembly
    assembly.DatumCsysByDefault(CARTESIAN)
    
    box_length, box_width, box_height = box_size
    sketch = model.ConstrainedSketch(name='__box_profile__', sheetSize=max(box_size)*2)
    sketch.rectangle(point1=(0.0, 0.0), point2=(box_length, box_width))
    box_part = model.Part(dimensionality=THREE_D, name='Box-Matrix', type=DEFORMABLE_BODY)
    box_part.BaseSolidExtrude(depth=box_height, sketch=sketch)
    del model.sketches['__box_profile__']
    
    all_sphere_instances_to_merge = []

    if rve_type == 'HARD_WALL':
        for i, (x, y, z, radius) in enumerate(sphere_data, start=1):
            part = _create_sphere_part(model, radius, part_index=i)
            instance = assembly.Instance(dependent=ON, name='Sphere-Instance-{}'.format(i), part=part)
            assembly.translate(instanceList=(instance.name,), vector=(x, y, z))
            all_sphere_instances_to_merge.append(instance)

    elif rve_type == 'PERIODIC':
        L = box_size[0] 
        instance_counter = 1
        for i, (cx, cy, cz, radius) in enumerate(sphere_data, start=1):
            sphere_part = _create_sphere_part(model, radius, part_index=i)
            
            x_offsets = {0.0}; y_offsets = {0.0}; z_offsets = {0.0}
            if cx - radius < 0: x_offsets.add(L)
            if cx + radius > L: x_offsets.add(-L)
            if cy - radius < 0: y_offsets.add(L)
            if cy + radius > L: y_offsets.add(-L)
            if cz - radius < 0: z_offsets.add(L)
            if cz + radius > L: z_offsets.add(-L)
            
            for offset in itertools.product(x_offsets, y_offsets, z_offsets):
                instance_name = 'Sphere-Instance-{}'.format(instance_counter)
                instance = assembly.Instance(dependent=ON, name=instance_name, part=sphere_part)
                translation_vector = (cx + offset[0], cy + offset[1], cz + offset[2])
                assembly.translate(instanceList=(instance_name,), vector=translation_vector)
                
                all_sphere_instances_to_merge.append(instance)
                instance_counter += 1
    
    # cutting_tool_instance = None
    # if len(all_sphere_instances_to_merge) > 1:
    #     assembly.InstanceFromBooleanMerge(domain=GEOMETRY, instances=tuple(all_sphere_instances_to_merge), 
    #                                       name='Sphere-Cluster', originalInstances=DELETE)
    #     cutting_tool_instance = assembly.instances['Sphere-Cluster-1']
    # elif len(all_sphere_instances_to_merge) == 1:
    #     cutting_tool_instance = all_sphere_instances_to_merge[0]
    
    # if cutting_tool_instance:
    #     box_instance = assembly.Instance(dependent=ON, name='Box-Matrix-Instance-1', part=box_part)
    #     assembly.InstanceFromBooleanCut(cuttingInstances=(cutting_tool_instance,), 
    #                                    instanceToBeCut=box_instance, name='RVE-Final', originalInstances=DELETE)
    #     print("Abaqus RVE created with {} base spheres in {:.2f}s.".format(len(sphere_data), time.time() - start_time))
    # else:
    #     assembly.Instance(dependent=ON, name='Box-Matrix-Instance-1', part=box_part)
    #     print("Abaqus RVE created (solid box, no holes) in {:.2f}s.".format(time.time() - start_time))
    
    if all_sphere_instances_to_merge:
        box_instance = assembly.Instance(dependent=ON, name='Box-Matrix-Instance-1', part=box_part)
        # Pass the tuple of all instances directly as the cutting tools
        assembly.InstanceFromBooleanCut(cuttingInstances=tuple(all_sphere_instances_to_merge), 
                                       instanceToBeCut=box_instance, name='RVE-Final', originalInstances=DELETE)
        print("Abaqus RVE created with {} base spheres in {:.2f}s.".format(len(sphere_data), time.time() - start_time))
    else:
        assembly.Instance(dependent=ON, name='Box-Matrix-Instance-1', part=box_part)
        print("Abaqus RVE created (solid box, no holes) in {:.2f}s.".format(time.time() - start_time))

def _create_sphere_part(model, radius, part_index):
    part_name = 'Sphere-Part-{}'.format(part_index)
    sketch_name = '__sphere_profile_{}__'.format(part_index)
    sketch = model.ConstrainedSketch(name=sketch_name, sheetSize=radius*4)
    sketch.ConstructionLine(point1=(0.0, -radius*2), point2=(0.0, radius*2))
    sketch.Line(point1=(0.0, -radius), point2=(0.0, radius))
    sketch.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, radius), point2=(0.0, -radius), direction=CLOCKWISE)
    part = model.Part(dimensionality=THREE_D, name=part_name, type=DEFORMABLE_BODY)
    part.BaseSolidRevolve(angle=360.0, sketch=sketch)
    del model.sketches[sketch_name]
    return part

def smart_mesh_rve(model_name, part_name, box_side_length, target_elements, max_elements, elem_code):
    print("\n--- PHASE 4: Smart Iterative Meshing ({}) ---".format(model_name))
    try:
        p = mdb.models[model_name].parts[part_name]
    except KeyError:
        print("ERROR: Model '{}' or Part '{}' not found.".format(model_name, part_name))
        return False

    all_cells = p.cells[:]
    p.setMeshControls(regions=all_cells, elemShape=TET, technique=FREE)
    
    elem_type_obj = ElemType(elemCode=elem_code, elemLibrary=STANDARD)
    p.setElementType(regions=(all_cells,), elemTypes=(elem_type_obj,))

    reference_constant = 5.0 * (box_side_length ** 3)
    current_seed = (reference_constant / target_elements) ** (1.0/3.0)
    
    max_attempts = 20  # Increased slightly to allow for tighter convergence
    attempt = 1
    success = False

    while attempt <= max_attempts:
        print("--- Attempt {}/{} ---".format(attempt, max_attempts))
        print("Trying global seed size: {:.4f}".format(current_seed))
        
        p.deleteMesh()
        p.seedPart(size=current_seed, deviationFactor=0.1, minSizeFactor=0.1)
        
        try:
            p.generateMesh()
            num_elements = len(p.elements)
            print("Generated {} elements.".format(num_elements))
            
            if num_elements == 0:
                raise Exception("Meshing failed (0 elements generated).")
            
            # Tolerance bounds: ±10% of target
            lower_bound = target_elements * 0.90
            upper_bound = target_elements * 1.10
            
            if num_elements > max_elements:
                print("Element count exceeds HARD maximum ({} > {}). Unmeshing...".format(num_elements, max_elements))
                current_seed = current_seed * (float(num_elements) / target_elements) ** (1.0/3.0)
                attempt += 1
                continue
                
            if num_elements < lower_bound or num_elements > upper_bound:
                print("Element count ({}) is outside the 10% target tolerance ({} - {}). Unmeshing...".format(
                    num_elements, int(lower_bound), int(upper_bound)))
                current_seed = current_seed * (float(num_elements) / target_elements) ** (1.0/3.0)
                attempt += 1
                continue
                
            success = True
            break
            
        except Exception as e:
            print("Meshing failed with seed {}: {}".format(current_seed, str(e)))
            predicted_elements = reference_constant / ((current_seed * 0.85)**3)
            if predicted_elements > max_elements:
                print("WARNING: Decreasing seed further will likely exceed max elements. Stopping.")
                break
            
            current_seed *= 0.85
            attempt += 1

    if success:
        actual_elem_type = str(p.elements[0].type) if len(p.elements) > 0 else "Unknown"
        print("\n*** SUCCESS: Meshing Completed! ***")
        print("Final Seed Size : {:.4f}".format(current_seed))
        print("Total Elements  : {}".format(len(p.elements)))
        print("Element Type    : {}".format(actual_elem_type))
        return True
    else:
        print("\n*** FAILED to find a suitable mesh within limits after {} attempts. ***".format(max_attempts))
        return False

def assign_material_and_create_job(model_name, part_name, job_name):
    print("\n--- PHASE 5: Material Assignment & Job Creation ({}) ---".format(model_name))
    model = mdb.models[model_name]
    
    if part_name not in model.parts:
        print("Error: Target part '{}' for material assignment not found.".format(part_name))
        return

    part = model.parts[part_name]

    mat = model.Material(name='Material-1')
    mat.Density(table=((Rho, ), ))
    mat.Expansion(table=((thermal_ex, ), ))
    mat.SpecificHeat(table=((SpecificHeat, ), ))
    mat.Conductivity(table=((Conductivity, ), ))
    mat.Elastic(table=((modulus, possion_ratio), ))
    
    model.HomogeneousSolidSection(material='Material-1', name='Section-1', thickness=None)
    
    cells = part.cells
    region = part.Set(cells=cells, name='Set-All-Cells')
    part.SectionAssignment(offset=0.0, offsetField='', offsetType=MIDDLE_SURFACE, 
                           region=region, sectionName='Section-1', thicknessAssignment=FROM_SECTION)

    mdb.Job(name=job_name, model=model_name, description='Job for RVE Model', 
            type=ANALYSIS, echoPrint=OFF, modelPrint=OFF, contactPrint=OFF, historyPrint=OFF, 
            userSubroutine='', scratch='', resultsFormat=ODB, multiprocessingMode=DEFAULT, 
            numCpus=1, numGPUs=0)
    
    print("Material assigned to '{}' and Job '{}' created successfully.".format(part_name, job_name))

def duplicate_for_thermal(base_model_name, new_model_name, part_name, thermal_elem_code):
    print("\n--- PHASE 6: Duplicating for Thermal Analysis ---")
    if new_model_name in mdb.models:
        del mdb.models[new_model_name]
        
    # Copy the fully meshed and material-assigned model
    mdb.Model(name=new_model_name, objectToCopy=mdb.models[base_model_name])
    
    # Access the part in the new model and change ONLY the element type
    part = mdb.models[new_model_name].parts[part_name]
    all_cells = part.cells[:]
    
    elem_type_obj = ElemType(elemCode=thermal_elem_code, elemLibrary=STANDARD)
    part.setElementType(regions=(all_cells,), elemTypes=(elem_type_obj,))
    
    actual_elem_type = str(part.elements[0].type) if len(part.elements) > 0 else "Unknown"
    
    job_name = 'Thermal_Job'
    mdb.Job(name=job_name, model=new_model_name, description='Thermal Job for RVE', 
            type=ANALYSIS, echoPrint=OFF, modelPrint=OFF, contactPrint=OFF, historyPrint=OFF)
            
    print("Model '{}' perfectly mirrored into '{}'.".format(base_model_name, new_model_name))
    print("Elements in new model swapped successfully to: {}".format(actual_elem_type))
    print("Job '{}' created.".format(job_name))


# =============================================================================
# PART 3: MAIN EXECUTION SCRIPT
# =============================================================================
if __name__ == '__main__':
    
    # Setup Models
    if MECH_MODEL_NAME not in mdb.models:
        mdb.Model(name=MECH_MODEL_NAME, modelType=STANDARD_EXPLICIT)
        
    # Step 1: Run the pore generation algorithm
    centers, radii, box_dims = initialize_pores_in_cube(
        TARGET_PACKING_DENSITY, BOX_SIDE_LENGTH, MIN_RADIUS, MAX_RADIUS, RVE_TYPE
    )
    final_centers, final_radii = run_packing_simulation(
        centers, radii, box_dims, rve_type=RVE_TYPE
    )
    
    # Step 2: Perform Voxelization for Verification
    final_pores_for_voxelization = [{'center': c, 'radius': r} for c, r in zip(final_centers, final_radii)]
    if RVE_TYPE == 'HARD_WALL':
        final_grid, voxel_size = voxelize_hard_wall(final_pores_for_voxelization, box_dims, VOXEL_RESOLUTION)
    elif RVE_TYPE == 'PERIODIC':
        final_grid, voxel_size = voxelize_periodic(final_pores_for_voxelization, box_dims, VOXEL_RESOLUTION)

    box_volume = box_dims[0]**3
    final_sphere_volume = np.sum(4.0/3.0 * np.pi * final_radii**3)
    analytic_packing_density = final_sphere_volume / box_volume
    pore_voxels = np.sum(final_grid == 0); total_voxels = final_grid.size
    voxel_porosity = pore_voxels / float(total_voxels) if total_voxels > 0 else 0.0
    
    sphere_data_for_abaqus = [(c[0], c[1], c[2], r) for c, r in zip(final_centers, final_radii)]
    
    # Step 3: Create the RVE geometry in Mechanical Model
    model_to_use = mdb.models[MECH_MODEL_NAME]
    box_dimensions = (BOX_SIDE_LENGTH, BOX_SIDE_LENGTH, BOX_SIDE_LENGTH)
    
    create_rve_with_spherical_holes(
        model=model_to_use,
        box_size=box_dimensions,
        sphere_data=sphere_data_for_abaqus,
        rve_type=RVE_TYPE
    )
    
    final_part_name = 'RVE-Final' if 'RVE-Final' in model_to_use.parts else 'Box-Matrix'
    
    # Step 4: Intelligently Mesh the Geometry (Mechanical)
    smart_mesh_rve(
        model_name=MECH_MODEL_NAME, 
        part_name=final_part_name, 
        box_side_length=BOX_SIDE_LENGTH, 
        target_elements=TARGET_ELEMENTS, 
        max_elements=MAX_ELEMENTS,
        elem_code=MECH_ELEM_TYPE
    )
    
    # Step 5: Assign Material and Create Mechanical Job
    assign_material_and_create_job(MECH_MODEL_NAME, final_part_name, job_name='Mechanical_Job')
    
    # Step 6: Duplicate for Thermal Analysis and Change Elements
    duplicate_for_thermal(
        base_model_name=MECH_MODEL_NAME, 
        new_model_name=THERMAL_MODEL_NAME, 
        part_name=final_part_name, 
        thermal_elem_code=THERMAL_ELEM_TYPE
    )

    # Step 7: Print the Final Summary Report
    print("\n" + "="*60 + "\nFINAL RESULTS ({} Cube RVE Model)\n".format(RVE_TYPE) + "="*60)
    print("Target Packing Density:   {:.4f}".format(TARGET_PACKING_DENSITY))
    print("Analytic Packing Density: {:.4f}".format(analytic_packing_density))
    print("Voxel Porosity:           {:.4f}".format(voxel_porosity))
    print("Number of Pores:          {}".format(len(final_radii)))
    print("\n" + "="*60 + "\nSCRIPT FINISHED SUCCESSFULLY\n" + "="*60)
