import os
import sys

def check_structure(root_dir):
    print(f"Checking datasets in {root_dir}...")
    
    # 1. FER2013
    fer_path = os.path.join(root_dir, "fer2013.csv")
    if os.path.exists(fer_path):
        print(f"[OK] FER2013 found: {fer_path}")
    else:
        print(f"[MISSING] FER2013 not found at {fer_path}")
        print(" -> Action: Download 'fer2013.csv' from Kaggle and place it in 'data/'.")

    # 2. UCF101
    ucf_videos = os.path.join(root_dir, "UCF101")
    ucf_splits = os.path.join(root_dir, "ucfTrainTestlist")
    
    if os.path.exists(ucf_videos) and os.path.isdir(ucf_videos):
        count = len(os.listdir(ucf_videos))
        print(f"[OK] UCF101 Video Metrics found: {count} subfolders (classes).")
    else:
        print(f"[MISSING] UCF101 Videos not found at {ucf_videos}")
        print(" -> Action: Download UCF101 dataset, extract, and ensure folder structure 'data/UCF101/<Class_Name>/<Video.avi>'.")
        
    if os.path.exists(ucf_splits):
         print(f"[OK] UCF101 Splits found.")
    else:
         print(f"[MISSING] UCF101 Train/Test Splits not found at {ucf_splits}")
         print(" -> Action: Download 'UCF101TrainTestSplits-RecognitionTask.zip' and extract to 'data/ucfTrainTestlist'.")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='data')
    args = parser.parse_args()
    
    if not os.path.exists(args.data_root):
        print(f"Creating missing data root: {args.data_root}")
        os.makedirs(args.data_root)
        
    check_structure(args.data_root)
    
    print("\nStructure should be:")
    print(f"{args.data_root}/")
    print("  ├── fer2013.csv")
    print("  ├── UCF101/")
    print("  │     ├── ApplyEyeMakeup/")
    print("  │     └── ...")
    print("  └── ucfTrainTestlist/")
    print("        ├── trainlist01.txt")
    print("        └── testlist01.txt")

if __name__ == "__main__":
    main()
