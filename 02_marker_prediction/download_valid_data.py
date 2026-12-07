import os

# # Install gdown if not already installed
os.system('pip install gdown')

import gdown

# Google Drive file ID of the data archive (not public)
file_id = '<GOOGLE_DRIVE_FILE_ID>'
# Construct the URL for gdown
url = f'https://drive.google.com/uc?id={file_id}'

# Output file path
output = './valid.zip'

# Download the file
gdown.download(url, output, quiet=False)

