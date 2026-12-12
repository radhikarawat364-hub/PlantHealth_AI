
import os

dataset_path = r"C:\Users\HP\.vscode\PlantHealth_AI\dataset\Plantvillage dataset"

if os.path.exists(dataset_path):

    print("Dataset found successfully!")

    classes = os.listdir(dataset_path)

    print("Total classes:", len(classes))

    print("\nPlant disease categories:")

    for folder in classes:
        print(folder)

else:
    print("Dataset not found. Please check the path.")
