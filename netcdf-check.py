import netCDF4 as nc
import glob
import numpy as np

# Path to your NetCDF files
file_pattern = "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_GAGE_ID_1064801/fuse_local/simulations/run_1/FUSE/GAGE_ID_1064801_c1551_runs_def.nc"  # Adjust this path
files = glob.glob(file_pattern)

# Check variables in each file
for file_path in files:
    print(f"\n{'='*60}")
    print(f"File: {file_path}")
    print('='*60)
    
    dataset = nc.Dataset(file_path, 'r')
    
    # Print global attributes
    print("\nGLOBAL ATTRIBUTES:")
    print('-'*60)
    for attr_name in dataset.ncattrs():
        print(f"  {attr_name}: {dataset.getncattr(attr_name)}")
    
    # Print dimensions
    print("\nDIMENSIONS:")
    print('-'*60)
    for dim_name, dim in dataset.dimensions.items():
        print(f"  {dim_name}: {len(dim)} {'(unlimited)' if dim.isunlimited() else ''}")
    
    # Print detailed variable information
    print("\nVARIABLES:")
    print('='*60)
    for var_name, var in dataset.variables.items():
        print(f"\n  Variable: {var_name}")
        print(f"    Shape: {var.shape}")
        print(f"    Dimensions: {var.dimensions}")
        print(f"    Data type: {var.dtype}")
        
        # Print variable attributes
        if var.ncattrs():
            print(f"    Attributes:")
            for attr_name in var.ncattrs():
                print(f"      {attr_name}: {var.getncattr(attr_name)}")
        
        # Print sample values (first few elements)
        try:
            data = var[:]
            print(f"    Data summary:")
            if data.size > 0:
                if data.size <= 10:
                    print(f"      Values: {data}")
                else:
                    print(f"      Shape: {data.shape}")
                    print(f"      Min: {np.min(data)}")
                    print(f"      Max: {np.max(data)}")
                    print(f"      Mean: {np.mean(data)}")
                    print(f"      First 5 values: {data.flatten()[:5]}")
            else:
                print(f"      Empty array")
        except Exception as e:
            print(f"      Could not read data: {e}")
    
    dataset.close()