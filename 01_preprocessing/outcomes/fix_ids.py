import pandas as pd
from pathlib import Path
idname='INDI_DSCM_NO'

def fix_ids(id):
    ## int should be converted to 8 figure string 7234567 --> "07234567"
    id = f'{id:08}'
    return id

if __name__ == '__main__':
    # List all csv files in the current directory
    csv_files = Path('.').glob('*.csv')
    for f in csv_files:    
        # Read in the data
        data = pd.read_csv(f)
        # Apply the function to the column
        data[idname] = data[idname].apply(fix_ids)
        # Save the data
        data.to_feather(f.stem+'.feather')
