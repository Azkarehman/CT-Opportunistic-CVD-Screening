import subprocess
import os
import glob

os.environ["CUDA_VISIBLE_DEVICES"] = "9"
env = os.environ.copy()
env["PYTHONPATH"] = "/opt/conda/lib/python3.9/site-packages:" + env.get("PYTHONPATH", "")

base_path = "<PROJECT_ROOT>/CT/test_data"
# output_paths = glob.glob("<PROJECT_ROOT>/CT/Comp2Comp/outputs/*/*/*")

dir1_files = set(os.path.basename(file) for file in glob.glob("<PROJECT_ROOT>/CT/Comp2Comp/adipose_annotated_val/*"))
dir2_files = set(os.path.basename(file) for file in glob.glob("<PROJECT_ROOT>/CT/test_data/*"))
missing_files = list(dir2_files - dir1_files)
for folder in missing_files[1000:]:

    current_path = os.path.join(base_path, folder)
    cmd = [
        "/opt/conda/envs/comp2comp/bin/python",
        "<PROJECT_ROOT>/CT/Comp2Comp/bin/C2C",
        "spine_muscle_adipose_tissue",
        "-i",
        current_path,
        "--save_segmentations"
    ]
    print(f"Running command on: {current_path}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print("Command executed successfully!")
        print(result.stdout)
    else:
        print("Command failed!")
        print(result.stderr)