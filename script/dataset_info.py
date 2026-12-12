
import os

dataset_path = "dataset/raw"

if os.path.exists(dataset_path):
    print("Dataset folder found!")
    
    classes = os.listdir(dataset_path)
    print("Number of folders:", len(classes))

    print("\nPlant disease classes:")
    for name in classes:
        print(name)
else:
    print("Dataset folder is empty or not found.")
    print("Please download and extract PlantVillage dataset.")
