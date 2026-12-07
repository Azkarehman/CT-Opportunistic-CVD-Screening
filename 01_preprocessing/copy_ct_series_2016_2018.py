import os
import shutil
import pydicom

src_path = "<RAW_DICOM_ROOT>"
dst_path = "<PROJECT_ROOT>/CT/test_data"
# years = ["2004-2006", "2007-2009", "2010-2012"]
years = ["2016-2018"]
i=0
for year in years:
    for root, dirs, files in os.walk(os.path.join(src_path, year, "ABD")):
        relative_path = os.path.relpath(root, src_path)  # get the relative path like "2004-2006/ABD/12345678/20200101"
        new_dst_path = os.path.join(dst_path, relative_path)
        if not os.path.exists(new_dst_path):
            if not files:
                continue  # skip if no files in the directory

            series_dict = {}
            for file in files:
                try:
                    dicom_data = pydicom.dcmread(os.path.join(root, file))
                    uid = dicom_data.SeriesInstanceUID
                    series_dict.setdefault(uid, []).append(file)
                except:
                    continue  # if not a DICOM file or some error, just continue

            max_series = max(series_dict, key=lambda k: len(series_dict[k]), default=None)
            if max_series and len(series_dict[max_series]) > 15:

                relative_path = os.path.relpath(root, src_path)  # get the relative path like "2004-2006/ABD/12345678/20200101"
                new_dst_path = os.path.join(dst_path, relative_path)
                os.makedirs(new_dst_path, exist_ok=True)


                for file in series_dict[max_series]:
                    shutil.copy2(os.path.join(root, file), new_dst_path)
                print(f'done copying to {new_dst_path}')
        else:
            print("Already Exist")

