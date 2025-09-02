import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

def filter_missing_videos(metadata_file, dataset_root, output_file):
    """
    Filter out videos that are missing from the dataset directory.
    
    Args:
        metadata_file: Path to the original metadata .npz file
        dataset_root: Root directory containing the video dataset
        output_file: Path to save the filtered metadata
    """
    print(f"Loading metadata from {metadata_file}")
    
    # Load the metadata
    with np.load(metadata_file, allow_pickle=True) as data:
        metadata = data['arr_0']
    
    print(f"Original metadata contains {len(metadata)} entries")
    
    # Check which videos exist
    existing_videos = []
    missing_videos = []
    
    print("Checking video files...")
    for i, entry in enumerate(tqdm(metadata)):
        video_path = entry['video_path']
        full_video_path = os.path.join(dataset_root, video_path)
        
        if os.path.exists(full_video_path):
            existing_videos.append(entry)
        else:
            missing_videos.append(video_path)
    
    print(f"\nFound {len(existing_videos)} existing videos")
    print(f"Found {len(missing_videos)} missing videos")
    
    # Save filtered metadata
    print(f"Saving filtered metadata to {output_file}")
    np.savez_compressed(output_file, arr_0=np.array(existing_videos))
    
    # Save list of missing videos for reference
    missing_file = output_file.replace('.npz', '_missing_videos.txt')
    with open(missing_file, 'w') as f:
        for video in missing_videos:
            f.write(f"{video}\n")
    
    print(f"Missing videos list saved to {missing_file}")
    
    return existing_videos, missing_videos

def main():
    # Configuration
    metadata_file = "/mnt/whuscs/ljz/RealCam-Vid/RealCam-Vid_train.npz"
    dataset_root = "/mnt/whuscs/ljz/RealCam-Vid"
    output_file = "/mnt/whuscs/ljz/RealCam-Vid/RealCam-Vid_train_filtered.npz"
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Filter the metadata
    existing_videos, missing_videos = filter_missing_videos(
        metadata_file, dataset_root, output_file
    )
    
    print(f"\nSummary:")
    print(f"Original entries: {len(existing_videos) + len(missing_videos)}")
    print(f"Filtered entries: {len(existing_videos)}")
    print(f"Missing entries: {len(missing_videos)}")
    print(f"Filtered metadata saved to: {output_file}")

if __name__ == "__main__":
    main()
